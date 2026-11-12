"""
tests/test_train_serve_parity.py
---------------------------------
Eğitim/tahmin tutarlılığı (train/serve parity): src/predict.py'nin modele verdiği feature'lar,
pipeline.py'nin AYNI maç için features_engineered.parquet'e yazdığı değerlerle aynı mı?

Yöntem (replay): geçmişten seçilen maçlar için Predictor SADECE o maçtan önceki veriyle
(datetime < T) kurulur, maçın feature satırı üretilir ve parquet'teki satırla kolon kolon
karşılaştırılır. Maçta oynayan kadro maç öncesi bilinen bilgidir (eğitim de onu kullanıyor);
replay'de Predictor'a o verilir. Canlı tahminde kadro verilmezse takımın son maçındaki kadro
varsayılır -- o varsayımın tuttuğu/tutmadığı satırlar raporda ayrıca sayılır.

İki mod:
    cut   -> her kesim anı T için veri gerçekten kesilir ve Predictor yeniden kurulur (asıl şart)
    asof  -> tüm veriyle tek Predictor kurulur, her maç kendi T anı itibarıyla sorgulanır (hızlı).
             Predictor'ın T'den sonraki veriyi görmediğini cut moduyla karşılaştırarak da test ediyoruz.

Bilinen iki fark (ikisi de pipeline.py'nin aynı anda başlayan maçları sıralamasından; düzeltmek
feature değerlerini değiştirir, yeniden eğitim ister):
    - Elo (cut modunda): pipeline.add_elo_ratings maçları datetime'a göre kararsız (unstable)
      sıralıyor; aynı anda başlayan maçların işlenme sırası kesilmiş veride değişebiliyor ve Elo
      birkaç onda bir puan oynuyor. Tüm veriyle (canlı tahmin ve asof modu) sıralama eğitimle
      aynı, fark sıfır. (Doğrulandı: add_elo_ratings'te sort_values(kind="stable") ile kesik ve
      tam veride T öncesi maçların Elo'su birebir aynı; fark tümüyle pipeline'ın sıralamasından.)
    - Aynı takımın aynı datetime'da iki maçı varsa (veride 9 çift) eğitim, ikinci maçın formuna
      birincinin sonucunu katabiliyor; tahmin sadece T'den öncesini görür. Bu satırlar ayrı
      tutulur (bkz. simultaneous_mask).
Ayrıca, testlerin dışında bırakılmayan ama bilinen iki durum:
    - Oyuncu verisi olmayan kadronun doldurma değeri canlıda iki taraf için aynı (eğitimin team1 /
      team2 medyanlarının ortalaması; sıradan bağımsızlık için, bkz. predict.firepower_fill_values).
      Parite testleri eğitimin taraf başına değerleriyle kurulan Predictor'ı kullanır (pr);
      canlı ayarlar ayrıca test edilir (pr_live).
    - Aynı oyuncu ID'si aynı maçta iki takımda listelenmişse (veride 2 maç, 5 harita satırı)
      eğitimde ikinci takımın formu o oyuncunun aynı maçtaki ADR'ını içeriyor (veri hatası,
      eğitim tarafında sızıntı); tahmin bunu üretmez. Rastgele örneklemlere nadiren düşer.

Çalıştırma:
    python tests/test_train_serve_parity.py                  # testler (pytest gerekmez)
    python -m pytest tests/test_train_serve_parity.py -q     # pytest kuruluysa
    python tests/test_train_serve_parity.py --report --mode cut --workers 4   # tam replay raporu
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

PROCESSED = ROOT / "data" / "processed"
MODELS = ROOT / "models"

ATOL = 1e-9                   # "aynı" sayılan fark (float yuvarlaması)
ELO_COLS = ("team1_elo", "team2_elo", "diff_elo")
ELO_TIE_TOL = 1.0             # cut modunda Elo'nun sıralama kaynaklı en büyük farkı (gözlenen ~0.4)
PERF_COLS = tuple(f"{s}_team_{x}_form" for s in ("team1", "team2") for x in ("adr", "kast", "kddiff"))


# --------------------------------------------------------------------------- #
# Veri ve örneklem
# --------------------------------------------------------------------------- #
def load_metadata(models_dir: Path = MODELS) -> dict:
    with open(models_dir / "model_metadata.json", encoding="utf-8") as f:
        return json.load(f)


def load_data(processed_dir: Path = PROCESSED) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    maps = pd.read_parquet(processed_dir / "maps_clean.parquet")
    matches = pd.read_parquet(processed_dir / "matches_summary.parquet")
    feats = pd.read_parquet(processed_dir / "features_engineered.parquet")
    feats["bestOf"] = feats["bestOf"].fillna(-1).astype(int).astype(str)  # train.py ile aynı
    feats["tier"] = feats["tier"].astype(str)
    return maps, matches, feats


def training_firepower_fill(feats: pd.DataFrame) -> dict:
    """Eğitim tablosunun oyuncu performansı doldurma değerleri (kolon medyanı). Medyanla doldurmak
    medyanı değiştirmediği için doldurulmuş kolondan okunabilir. Modelin bir parçası sayılır:
    cut modunda kesilmiş verinin medyanı değil, modelin eğitildiği değer kullanılır."""
    return {c: float(feats[c].median()) for c in PERF_COLS}


def match_lineups(maps: pd.DataFrame) -> dict:
    """(match_id, takım) -> maçta oynayan oyuncu id'leri. Kadro bir maçın haritaları arasında
    değişmiyor (veride doğrulandı), ilk harita satırı yeterli."""
    out = {}
    first = maps.drop_duplicates("match_id")
    for side in ("team1", "team2"):
        cols = [f"{side}_player{p}_id" for p in range(1, 6)]
        for mid, team, ids in zip(first["match_id"], first[side], first[cols].to_numpy()):
            out[(mid, team)] = tuple(sorted(int(x) for x in ids if pd.notna(x)))
    return out


def _team_match_history(maps: pd.DataFrame, matches: pd.DataFrame) -> tuple[dict, dict]:
    """takım -> (maç zamanları dizisi) ve takım -> [(harita satırı olan maç zamanı, kadro)]."""
    long = pd.concat([matches[["datetime", "team1"]].rename(columns={"team1": "team"}),
                      matches[["datetime", "team2"]].rename(columns={"team2": "team"})])
    times = {t: np.sort(g["datetime"].to_numpy()) for t, g in long.groupby("team")}
    lu = match_lineups(maps)
    first = maps.drop_duplicates("match_id")
    rost: dict[str, list] = {}
    for side in ("team1", "team2"):
        for mid, team, dt in zip(first["match_id"], first[side], first["datetime"]):
            rost.setdefault(team, []).append((dt, lu[(mid, team)]))
    for team in rost:
        rost[team].sort(key=lambda x: x[0])
    return times, rost


def select_cutoffs(feats: pd.DataFrame, maps: pd.DataFrame, matches: pd.DataFrame, *, days: int = 365,
                   n_random: int = 84, n_targeted: int = 12, n_busy: int = 3, seed: int = 0) -> list[pd.Timestamp]:
    """Son `days` gün içinden kesim anları (her biri, o anda başlayan bütün maçlar = bütün harita
    satırları). Etiket (sonuç) kullanılmaz.
        - her aydan eşit sayıda rastgele an
        - hedefli: kadro değişikliği (overlap < 5), uzun ara (rest_days >= 30), az maç (< 5 önceki
          maç), geçmişi olmayan oyuncu (roster_avg_experience < 5)
        - aynı anda en çok maçın başladığı birkaç an (tek kurulumla çok satır)"""
    rng = np.random.default_rng(seed)
    end = feats["datetime"].max()
    win = feats[feats["datetime"] > end - pd.Timedelta(days=days)]
    chosen: set = set()

    ts = pd.Series(np.sort(win["datetime"].unique()))
    months = ts.dt.to_period("M")
    per_month = int(np.ceil(n_random / months.nunique()))
    for _, g in ts.groupby(months):
        chosen |= set(rng.choice(g.to_numpy(), size=min(per_month, len(g)), replace=False).tolist())

    times, _ = _team_match_history(maps, matches)

    def prior(team_col):
        return np.array([np.searchsorted(times.get(t, np.array([], dtype="datetime64[ns]")), np.datetime64(T), "left")
                         for t, T in zip(win[team_col], win["datetime"])])

    few = np.minimum(prior("team1"), prior("team2")) < 5
    masks = {
        "roster_change": (win["team1_roster_overlap_prev"] < 5) | (win["team2_roster_overlap_prev"] < 5),
        "long_break": (win["team1_rest_days"] >= 30) | (win["team2_rest_days"] >= 30),
        "few_matches": pd.Series(few, index=win.index),
        "new_players": (win["team1_roster_avg_experience"] < 5) | (win["team2_roster_avg_experience"] < 5),
    }
    for m in masks.values():
        cand = np.setdiff1d(win.loc[m, "datetime"].unique(), np.array(sorted(chosen), dtype="datetime64[ns]"))
        if len(cand):
            chosen |= set(rng.choice(cand, size=min(n_targeted, len(cand)), replace=False).tolist())

    busy = win.groupby("datetime")["match_id"].nunique().sort_values(ascending=False, kind="stable")
    chosen |= set(busy.index[:n_busy].to_numpy().tolist())
    return sorted(pd.Timestamp(t) for t in chosen)


def simultaneous_mask(rows: pd.DataFrame, matches: pd.DataFrame) -> pd.Series:
    """Takımlardan birinin AYNI datetime'da başka bir maçı da var mı? (veride 9 çift; ör. FaZe Clan,
    2026-04-05 11:00, iki farklı rakip). pipeline bu maçları sırayla işliyor: ikinci maçın formu,
    serisi, H2H'si birincinin sonucunu içerebiliyor. Tahmin yalnızca datetime < T'yi gördüğü için
    bunu üretemez (üretmemeli de) -- bu satırlar karşılaştırmadan ayrı tutulur."""
    long = pd.concat([matches[["match_id", "datetime", "team1"]].rename(columns={"team1": "team"}),
                      matches[["match_id", "datetime", "team2"]].rename(columns={"team2": "team"})])
    n = long.groupby(["team", "datetime"])["match_id"].nunique()
    clash = set(n[n > 1].index)
    return pd.Series([(t1, T) in clash or (t2, T) in clash
                      for t1, t2, T in zip(rows["team1"], rows["team2"], rows["datetime"])], index=rows.index)


def row_flags(rows: pd.DataFrame, maps: pd.DataFrame, matches: pd.DataFrame) -> pd.DataFrame:
    """Satır başına bilgi: takımın kaç önceki maçı var, kadrosu son maçındakiyle aynı mı (önceki
    kadrosu hiç bilinmeyen takımın kadrosu boş küme sayılır)."""
    times, rost = _team_match_history(maps, matches)
    lu = match_lineups(maps)
    out = pd.DataFrame(index=rows.index)
    for side in ("team1", "team2"):
        n_prior, changed = [], []
        for mid, team, T in zip(rows["match_id"], rows[side], rows["datetime"]):
            n_prior.append(int(np.searchsorted(times.get(team, np.array([], dtype="datetime64[ns]")),
                                               np.datetime64(T), "left")))
            prev = [r for dt, r in rost.get(team, []) if dt < T]
            changed.append(set(prev[-1] if prev else ()) != set(lu.get((mid, team), ())))
        out[f"{side}_prior_matches"] = n_prior
        out[f"{side}_lineup_changed"] = changed
    return out


# --------------------------------------------------------------------------- #
# Replay
# --------------------------------------------------------------------------- #
def _records(pr, rows: pd.DataFrame, T: pd.Timestamp, lineups: dict, feature_row) -> list[dict]:
    recs = []
    for r in rows.itertuples(index=False):
        L = {r.team1: lineups.get((r.match_id, r.team1)), r.team2: lineups.get((r.match_id, r.team2))}
        X = feature_row(pr, r, T, L)
        rec = {"match_id": r.match_id, "game_id": r.game_id, "datetime": T,
               "team1": r.team1, "team2": r.team2, "map_name": r.map_name}
        for c in X.columns:
            v = X[c].iloc[0]
            rec[f"serve_{c}"] = str(v) if isinstance(X[c].dtype, pd.CategoricalDtype) else float(v)
        recs.append(rec)
    return recs


def _replay_cut_chunk(cutoffs, processed_dir, models_dir, make_predictor, feature_row) -> list[dict]:
    logging.disable(logging.WARNING)
    maps, matches, feats = load_data(processed_dir)
    lineups = match_lineups(maps)
    recs = []
    for T in cutoffs:
        pr = make_predictor(maps[maps["datetime"] < T].reset_index(drop=True),
                            matches[matches["datetime"] < T].reset_index(drop=True), models_dir)
        recs += _records(pr, feats[feats["datetime"] == T], T, lineups, feature_row)
    return recs


def replay_cut(cutoffs, make_predictor, feature_row, *, workers: int = 1,
               processed_dir: Path = PROCESSED, models_dir: Path = MODELS) -> pd.DataFrame:
    """Her kesim anı için Predictor'ı yalnızca T'den önceki veriyle kurar."""
    if workers <= 1:
        recs = _replay_cut_chunk(cutoffs, processed_dir, models_dir, make_predictor, feature_row)
    else:
        chunks = [cutoffs[i::workers] for i in range(workers)]
        with ProcessPoolExecutor(max_workers=workers) as ex:
            parts = ex.map(_replay_cut_chunk, chunks, [processed_dir] * workers, [models_dir] * workers,
                           [make_predictor] * workers, [feature_row] * workers)
            recs = [r for p in parts for r in p]
    return pd.DataFrame(recs)


def replay_asof(pr, rows: pd.DataFrame, maps: pd.DataFrame, feature_row) -> pd.DataFrame:
    """Tek (tüm veriyle kurulmuş) Predictor, her satır kendi T anı itibarıyla."""
    lineups = match_lineups(maps)
    recs = []
    for T, g in rows.groupby("datetime", sort=True):
        recs += _records(pr, g, T, lineups, feature_row)
    return pd.DataFrame(recs)


def parity_table(rep: pd.DataFrame, feats: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    m = rep.merge(feats[["match_id", "game_id"] + cols], on=["match_id", "game_id"], how="left")
    out = []
    for c in cols:
        s, t = m[f"serve_{c}"].to_numpy(float), m[c].to_numpy(float)
        d = np.abs(s - t)
        out.append({"feature": c, "n": len(m), "mismatch_rate": float((d > ATOL).mean()),
                    "mean_abs": float(np.nanmean(d)), "max_abs": float(np.nanmax(d))})
    return pd.DataFrame(out).set_index("feature")


# --------------------------------------------------------------------------- #
# Düzeltilmiş Predictor için adaptörler
# --------------------------------------------------------------------------- #
def make_predictor(maps_cut, matches_cut, models_dir, firepower_fill=None):
    from src.predict import PredictConfig, Predictor
    return Predictor(PredictConfig(models_dir=models_dir, firepower_fill=firepower_fill),
                     maps=maps_cut, matches=matches_cut)


def feature_row(pr, r, T, lineups):
    """Maçın gerçek kadrosuyla (eğitimle aynı bilgi)."""
    return pr._build_feature_rows(r.team1, r.team2, [r.map_name], r.tier, r.bestOf,
                                  match_datetime=T, rosters=lineups)


def feature_row_default_roster(pr, r, T, lineups):
    """Canlı tahmin gibi: kadro verilmez, takımın son maçındaki kadro varsayılır."""
    return pr._build_feature_rows(r.team1, r.team2, [r.map_name], r.tier, r.bestOf, match_datetime=T)


# --------------------------------------------------------------------------- #
# Testler
# --------------------------------------------------------------------------- #
_CACHE: dict = {}


def _setup():
    if not _CACHE:
        logging.disable(logging.WARNING)
        maps, matches, feats = load_data()
        md = load_metadata()
        numeric = md["numeric_features"]
        cutoffs = select_cutoffs(feats, maps, matches, n_random=24, n_targeted=6, n_busy=1, seed=1)
        rows = feats[feats["datetime"].isin(cutoffs)]
        # pr: parite testleri -- eğitim tablosunun taraf başına doldurma değerleriyle
        # pr_live: canlıdaki gibi varsayılan ayarlar (doldurma iki tarafa aynı, bkz. firepower_fill_values)
        pr = make_predictor(maps, matches, MODELS, firepower_fill=training_firepower_fill(feats))
        pr_live = make_predictor(maps, matches, MODELS)
        _CACHE.update(maps=maps, matches=matches, feats=feats, numeric=numeric, cutoffs=cutoffs, rows=rows, pr=pr,
                      pr_live=pr_live)
    return _CACHE


def _assert_parity(tab: pd.DataFrame, allow_elo: float = 0.0) -> None:
    bad = tab[tab["max_abs"] > ATOL]
    if allow_elo:
        elo = bad.index.isin(ELO_COLS)
        assert (bad.loc[elo, "max_abs"] <= allow_elo).all(), bad.loc[elo]
        bad = bad[~elo]
    assert bad.empty, "eğitim/tahmin farkı:\n" + bad.to_string()


def _without_simultaneous(rep: pd.DataFrame, matches: pd.DataFrame) -> pd.DataFrame:
    return rep[~simultaneous_mask(rep, matches)]


def test_asof_parity():
    """Tüm veriyle kurulan Predictor, her maçı kendi anı itibarıyla: bütün feature'lar eğitimle aynı
    (Elo dahil -- sıralama eğitimle aynı)."""
    c = _setup()
    rep = replay_asof(c["pr"], c["rows"], c["maps"], feature_row)
    rep_ex = _without_simultaneous(rep, c["matches"])
    assert len(rep) == len(c["rows"]) and len(rep_ex) >= 100
    _assert_parity(parity_table(rep_ex, c["feats"], c["numeric"]))
    m = rep.merge(c["feats"][["game_id", "map_name", "tier", "bestOf"]], on="game_id", suffixes=("", "_t"))
    for col, train_col in (("serve_map_name", "map_name_t"), ("serve_tier", "tier"), ("serve_bestOf", "bestOf")):
        assert (m[col] == m[train_col].astype(str)).all(), col


def test_cut_parity():
    """Asıl şart: Predictor sadece T'den önceki veriyle kurulur. Elo dışındaki her şey eğitimle aynı;
    ayrıca tüm veriyle kurulmuş Predictor'ın T anı sorgusuyla da aynı (T'den sonrası sızmıyor)."""
    c = _setup()
    fill = training_firepower_fill(c["feats"])
    cutoffs = c["cutoffs"][::6][:5]
    rep = replay_cut(cutoffs, partial(make_predictor, firepower_fill=fill), feature_row)
    assert len(rep) > 0
    _assert_parity(parity_table(_without_simultaneous(rep, c["matches"]), c["feats"], c["numeric"]),
                   allow_elo=ELO_TIE_TOL)
    asof = replay_asof(c["pr"], c["rows"][c["rows"]["datetime"].isin(cutoffs)], c["maps"], feature_row)
    a, b = rep.set_index("game_id").sort_index(), asof.set_index("game_id").sort_index()
    for col in (f"serve_{x}" for x in c["numeric"] if x not in ELO_COLS):
        assert np.allclose(a[col], b[col], rtol=0, atol=ATOL), col


def test_series_context_cut_equals_asof():
    """Seri tahmininin veto/harita bağlamı (src/map_context.py): T'den önceki veriyle kurulan
    MapContext ile tüm veriyle kurulup T anında sorgulanan aynı sonucu veriyor (veto modeli de
    eğitimde böyle, maç anında sorgulanarak eğitildi)."""
    from src.map_context import MapContext
    c = _setup()
    full = c["pr"].map_context
    pool = c["pr"].veto_pool
    for T in c["cutoffs"][::12][:3]:
        rows = c["rows"][c["rows"]["datetime"] == T].drop_duplicates("match_id")
        q = pd.DataFrame({"query_id": np.arange(len(rows)), "datetime": T, "team1": rows["team1"].to_numpy(),
                          "team2": rows["team2"].to_numpy(), "map_pool": [pool] * len(rows)})
        cut = MapContext(c["maps"][c["maps"]["datetime"] < T]).build(q)
        pd.testing.assert_frame_equal(cut, full.build(q), check_exact=False, rtol=0, atol=ATOL)


def test_elo_after_simultaneous_matches():
    """Aynı anda iki maç oynayan takımın (veride 9 (takım, an)) bir SONRAKİ maçı: Elo iki maçın
    güncellemesini de içermeli. compute_current_team_state son satırı yalnız datetime'a göre
    seçseydi aynı andaki iki maçtan birini atlayabilirdi (elo_seq'ten önce 3 maçta 11-13 puan)."""
    c = _setup()
    long = pd.concat([c["matches"][["match_id", "datetime", "team1"]].rename(columns={"team1": "team"}),
                      c["matches"][["match_id", "datetime", "team2"]].rename(columns={"team2": "team"})])
    n = long.groupby(["team", "datetime"])["match_id"].nunique()
    feats = c["feats"]
    nxt = []
    for team, T0 in n[n > 1].index:
        later = feats[((feats["team1"] == team) | (feats["team2"] == team)) & (feats["datetime"] > T0)]
        if len(later):
            nxt.append(later[later["datetime"] == later["datetime"].min()])
    rows = pd.concat(nxt).drop_duplicates("game_id")
    rows = rows[~simultaneous_mask(rows, c["matches"])]
    assert len(rows) >= 5
    _assert_parity(parity_table(replay_asof(c["pr"], rows, c["maps"], feature_row), feats, c["numeric"]))


def test_firepower_fill_matches_training():
    """Doldurma değerleri: predict.training_firepower_medians eğitim tablosunun taraf başına
    medyanlarıyla birebir aynı; canlı Predictor'ın değeri iki tarafa da bunların ortalaması."""
    from src.pipeline import build_player_match_agg
    from src.predict import PredictConfig, training_firepower_medians
    c = _setup()
    expected = training_firepower_fill(c["feats"])
    got = training_firepower_medians(c["maps"], build_player_match_agg(c["maps"]), PredictConfig().player_form_window)
    for k, v in expected.items():
        assert abs(got[k] - v) <= ATOL, (k, got[k], v)
    live = c["pr_live"].firepower_fill
    for stat in ("adr", "kast", "kddiff"):
        a, b = f"team1_team_{stat}_form", f"team2_team_{stat}_form"
        assert live[a] == live[b] and abs(live[a] - (expected[a] + expected[b]) / 2) <= ATOL, stat


def test_order_invariance():
    """Takım sırası sonucu değiştirmez (API sözü): X(B,A) = ayna(X(A,B)) ve P(A,B) + P(B,A) = 1 --
    harita/oyuncu verisi olmayan takımlar dahil (onlar doldurma değerini alır)."""
    from src.symmetry import mirror_features
    c = _setup()
    pr = c["pr_live"]
    no_roster = sorted(t for t in pr.active_teams if t not in pr._roster_rows)[:2]
    with_roster = ["Team Vitality", "Natus Vincere"]
    assert len(no_roster) == 2 and all(t in pr._roster_rows for t in with_roster)
    pairs = [tuple(with_roster), (no_roster[0], with_roster[0]), tuple(no_roster)]
    for a, b in pairs:
        X = pr._build_feature_rows(a, b, ["Mirage", "Nuke"], "tier1", 3)
        Y = pr._build_feature_rows(b, a, ["Mirage", "Nuke"], "tier1", 3)
        M = mirror_features(X)
        for col in pr.feature_cols:
            if col not in pr.categorical_features:
                assert np.allclose(M[col].to_numpy(float), Y[col].to_numpy(float), rtol=0, atol=ATOL), (a, b, col)
        p_ab = pr.predict(a, b, "Mirage")["team1_win_probability"]
        p_ba = pr.predict(b, a, "Mirage")["team1_win_probability"]
        assert abs(p_ab + p_ba - 1) <= 1e-4, (a, b, p_ab, p_ba)  # 4 haneye yuvarlı
        s_ab = pr.predict_series(a, b, 3)["series_overall"]["team1_win_probability"]
        s_ba = pr.predict_series(b, a, 3)["series_overall"]["team1_win_probability"]
        assert abs(s_ab + s_ba - 1) <= 1e-4, (a, b, s_ab, s_ba)


def test_live_defaults():
    """Canlı tahmin (kadro ve tarih verilmeden): bilinen kadroyla overlap = kadro büyüklüğü, maç anı
    verideki son maçtan hemen sonrası; iki sıra birbirinin aynası."""
    c = _setup()
    pr = c["pr_live"]
    team1, team2 = "Team Vitality", "Natus Vincere"
    X = pr._build_feature_rows(team1, team2, ["Mirage"], "tier1", 3)
    for side, team in (("team1", team1), ("team2", team2)):
        assert X[f"{side}_roster_overlap_prev"].iloc[0] == len(pr.latest_roster[team])
        assert X[f"{side}_roster_avg_experience"].iloc[0] == len(pr.latest_roster[team])
    Y = pr._build_feature_rows(team2, team1, ["Mirage"], "tier1", 3)
    for col in X.columns:
        if col.startswith("team1_") and "team2_" + col[6:] in X.columns:
            assert np.isclose(float(X[col].iloc[0]), float(Y["team2_" + col[6:]].iloc[0]), atol=ATOL), col
    p1 = pr.predict(team1, team2, "Mirage")["team1_win_probability"]
    p2 = pr.predict(team2, team1, "Mirage")["team2_win_probability"]
    assert abs(p1 - p2) < 1e-3


TESTS = (test_firepower_fill_matches_training, test_live_defaults, test_order_invariance, test_asof_parity,
         test_cut_parity, test_series_context_cut_equals_asof, test_elo_after_simultaneous_matches)


# --------------------------------------------------------------------------- #
# CLI: tam rapor
# --------------------------------------------------------------------------- #
def report(mode: str, workers: int, save: Path | None, n_random: int, n_targeted: int, n_busy: int) -> None:
    logging.disable(logging.WARNING)
    maps, matches, feats = load_data()
    numeric = load_metadata()["numeric_features"]
    cutoffs = select_cutoffs(feats, maps, matches, n_random=n_random, n_targeted=n_targeted, n_busy=n_busy)
    rows = feats[feats["datetime"].isin(cutoffs)]
    print(f"{len(cutoffs)} kesim anı, {len(rows)} harita satırı, {rows['match_id'].nunique()} maç "
          f"({rows['datetime'].min()} .. {rows['datetime'].max()})")
    pd.set_option("display.width", 200)
    out = {}
    for label, fn in (("gerçek kadro", feature_row), ("varsayılan kadro (canlı)", feature_row_default_roster)):
        t0 = time.time()
        if mode == "cut":
            fill = training_firepower_fill(feats)
            rep = replay_cut(cutoffs, partial(make_predictor, firepower_fill=fill), fn, workers=workers)
        else:
            rep = replay_asof(make_predictor(maps, matches, MODELS, firepower_fill=training_firepower_fill(feats)),
                              rows, maps, fn)
        out[label] = rep
        sim = simultaneous_mask(rep, matches)
        tab = parity_table(rep, feats, numeric)
        tab_ex = parity_table(rep[~sim], feats, numeric)
        print(f"\n=== {label}: replay {time.time() - t0:.0f} sn | {len(rep)} satır, aynı anda iki maçı olan takım: "
              f"{int(sim.sum())} satır")
        both = tab.join(tab_ex, rsuffix="_excl_simultaneous")
        print(both[both[["max_abs", "max_abs_excl_simultaneous"]].max(axis=1) > ATOL].round(6).to_string()
              or "bütün feature'lar aynı")
        print("farksız feature sayısı:", int((tab_ex["max_abs"] <= ATOL).sum()), "/", len(tab_ex))
        if fn is feature_row_default_roster:
            flags = row_flags(rep, maps, matches)
            changed = (flags["team1_lineup_changed"] | flags["team2_lineup_changed"]).to_numpy()
            ok = ~changed & ~sim.to_numpy()
            print(f"kadrosu son maçındakiyle aynı satırlar ({int(ok.sum())}): fark >ATOL olan feature'lar:",
                  list(parity_table(rep[ok], feats, numeric).query("max_abs > @ATOL").index) or "yok")
            print(f"kadrosu değişmiş satırlar ({int(changed.sum())}): bu fark bilgi eksikliği, sapma değil "
                  "(canlı tahminde maçın kadrosu bilinmiyor)")
    if save:
        out["gerçek kadro"].to_parquet(save, index=False)
        out["varsayılan kadro (canlı)"].to_parquet(save.with_name(save.stem + "_default_roster.parquet"), index=False)
        print("Kaydedildi ->", save)


def main() -> None:
    ap = argparse.ArgumentParser(description="Eğitim/tahmin feature tutarlılığı testi ve raporu.")
    ap.add_argument("--report", action="store_true", help="Testler yerine tam replay raporu.")
    ap.add_argument("--mode", choices=("cut", "asof"), default="cut")
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--save", type=Path, default=None)
    ap.add_argument("--n-random", type=int, default=84)
    ap.add_argument("--n-targeted", type=int, default=12)
    ap.add_argument("--n-busy", type=int, default=3)
    a = ap.parse_args()
    if a.report:
        report(a.mode, a.workers, a.save, a.n_random, a.n_targeted, a.n_busy)
        return
    failed = 0
    for t in TESTS:
        t0 = time.time()
        try:
            t()
            print(f"OK    {t.__name__} ({time.time() - t0:.0f} sn)")
        except AssertionError as exc:
            failed += 1
            print(f"FAIL  {t.__name__}: {exc}")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
