"""
tests/test_train_serve_parity.py
---------------------------------
Eğitim/tahmin tutarlılığı (train/serve parity): src/predict.py'nin modele verdiği feature'lar,
pipeline.py'nin AYNI maç için features_engineered.parquet'e yazdığı değerlerle aynı mı?

Yöntem (replay): geçmişten seçilen maçlar için Predictor SADECE o maçtan önceki veriyle
(datetime < T) kurulur, maçın feature satırı üretilir ve parquet'teki satırla kolon kolon
karşılaştırılır. Maçta oynayan kadro maç öncesi bilinen bilgidir (eğitim de onu kullanıyor);
replay'de Predictor'a o verilir (data/processed/match_lineups.parquet; harita satırı olan her maçta
harita satırlarındaki oyuncularla birebir aynı, bkz. test_lineup_table_matches_map_rows). Canlı
tahminde kadro verilmezse takımın en az 4 oyuncusu bilinen son kadrosu varsayılır -- o varsayımın
tuttuğu/tutmadığı satırlar raporda ayrıca sayılır.

İki mod:
    cut   -> her kesim anı T için veri gerçekten kesilir ve Predictor yeniden kurulur (asıl şart)
    asof  -> tüm veriyle tek Predictor kurulur, her maç kendi T anı itibarıyla sorgulanır (hızlı).
             Predictor'ın T'den sonraki veriyi görmediğini cut moduyla karşılaştırarak da test ediyoruz.

Oyuncu puanı (diff_pg, src/player_rating.py): pipeline ve Predictor aynı motoru kullanır; motor
aynı datetime'daki maçları tek grup olarak işler, yani T anındaki bir maç T'den önceki durumu görür
-- aynı anda iki maçı olan takımda da. Bu yüzden puan için hiçbir satır dışarıda bırakılmaz.

Bilinen fark (testlerin dışında tutulur):
    - Aynı takımın aynı datetime'da iki maçı varsa (veride 9 çift) eğitim, ikinci maçın formuna /
      serisine / H2H'sine birincinin sonucunu katabiliyor; tahmin sadece T'den öncesini görür. Bu
      satırların form kolonları karşılaştırmadan ayrı tutulur (bkz. simultaneous_mask); puan
      kolonları onlarda da birebir aynı olmalı.
Ayrıca, testlerin dışında bırakılmayan ama bilinen iki durum:
    - Oyuncu verisi olmayan kadronun doldurma değeri canlıda iki taraf için aynı (eğitimin team1 /
      team2 medyanlarının ortalaması, model metadata'sında `firepower_fill`; sıradan bağımsızlık
      için, bkz. predict.firepower_fill_values). Parite testleri eğitimin taraf başına değerleriyle
      kurulan Predictor'ı kullanır (pr); canlı ayarlar ayrıca test edilir (pr_live).
    - Aynı oyuncu ID'si aynı maçta iki takımda listelenmişse (veride 2 maç, 5 harita satırı)
      eğitimde ikinci takımın formu o oyuncunun aynı maçtaki ADR'ını içeriyor (veri hatası,
      eğitim tarafında sızıntı); tahmin bunu üretmez. Rastgele örneklemlere nadiren düşer.

Testler etiket (maç sonucu) kullanmaz, metrik hesaplamaz; test dönemindeki satırlara yalnız
feature değerleri için bakar.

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

from src.pipeline import PERF_STATS  # noqa: E402

PROCESSED = ROOT / "data" / "processed"
MODELS = ROOT / "models"

ATOL = 1e-9                   # "aynı" sayılan fark (float yuvarlaması)
PG_COLS = ("diff_pg",)        # oyuncu puanı motorundan gelen model kolonları
PERF_COLS = tuple(f"{s}_team_{x}_form" for s in ("team1", "team2") for x in PERF_STATS)
DEFAULT_LINEUP_MIN = 4        # src/player_rating.PlayerRatingConfig.default_lineup_min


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


def load_lineup_table(processed_dir: Path = PROCESSED) -> pd.DataFrame:
    return pd.read_parquet(processed_dir / "match_lineups.parquet")


def match_lineups(lineup_df: pd.DataFrame) -> dict:
    """(match_id, takım) -> maçta oynayan oyuncu id'leri (eğitimin kullandığı kadro tablosu)."""
    return {(int(m), t): tuple(int(p) for p in ps)
            for m, t, ps in zip(lineup_df["match_id"], lineup_df["team"], lineup_df["players"])}


def map_row_lineups(maps: pd.DataFrame) -> dict:
    """(match_id, takım) -> maçın TÜM harita satırlarındaki oyuncu id'leri (firepower ve
    roster_overlap'in pipeline'da okuduğu kaynak)."""
    out: dict = {}
    for side in ("team1", "team2"):
        cols = [f"{side}_player{p}_id" for p in range(1, 6)]
        for mid, team, ids in zip(maps["match_id"], maps[side], maps[cols].to_numpy()):
            out.setdefault((int(mid), team), set()).update(int(x) for x in ids if pd.notna(x))
    return {k: tuple(sorted(v)) for k, v in out.items()}


def default_lineup_index(lineup_df: pd.DataFrame, matches: pd.DataFrame, min_ids: int = DEFAULT_LINEUP_MIN) -> dict:
    """takım -> (zamanlar, kadrolar): en az min_ids id'li kadrolar, (datetime, match_id) sırasıyla.
    Predictor.default_lineup'ın motordan bağımsız hesabı."""
    d = lineup_df[lineup_df["n_known"] >= min_ids].merge(matches[["match_id", "datetime"]], on="match_id",
                                                         validate="many_to_one")
    d = d.sort_values(["datetime", "match_id"], kind="mergesort")
    return {team: (g["datetime"].to_numpy(), [tuple(int(p) for p in ps) for ps in g["players"]])
            for team, g in d.groupby("team", sort=False)}


def default_lineup_before(idx: dict, team: str, T) -> tuple | None:
    if team not in idx:
        return None
    times, lus = idx[team]
    k = int(np.searchsorted(times, np.datetime64(pd.Timestamp(T)), "left")) - 1
    return lus[k] if k >= 0 else None


def _team_match_times(matches: pd.DataFrame) -> dict:
    long = pd.concat([matches[["datetime", "team1"]].rename(columns={"team1": "team"}),
                      matches[["datetime", "team2"]].rename(columns={"team2": "team"})])
    return {t: np.sort(g["datetime"].to_numpy()) for t, g in long.groupby("team")}


def select_cutoffs(feats: pd.DataFrame, matches: pd.DataFrame, lineups: dict, *, days: int = 365,
                   n_random: int = 84, n_targeted: int = 12, n_busy: int = 3, seed: int = 0) -> list[pd.Timestamp]:
    """Son `days` gün içinden kesim anları (her biri, o anda başlayan bütün maçlar = bütün harita
    satırları). Etiket (sonuç) kullanılmaz.
        - her aydan eşit sayıda rastgele an
        - hedefli: kadro değişikliği (overlap < 5), uzun ara (rest_days >= 30), az maç (< 5 önceki
          maç), geçmişi olmayan oyuncu (roster_avg_experience < 5), kadrosunda hiç id olmayan taraf
          (puan takım adı Elo'suna düşer)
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

    times = _team_match_times(matches)

    def prior(team_col):
        return np.array([np.searchsorted(times.get(t, np.array([], dtype="datetime64[ns]")), np.datetime64(T), "left")
                         for t, T in zip(win[team_col], win["datetime"])])

    def no_ids(team_col):
        return pd.Series([len(lineups.get((int(m), t), ())) == 0 for m, t in zip(win["match_id"], win[team_col])],
                         index=win.index)

    few = np.minimum(prior("team1"), prior("team2")) < 5
    masks = {
        "roster_change": (win["team1_roster_overlap_prev"] < 5) | (win["team2_roster_overlap_prev"] < 5),
        "long_break": (win["team1_rest_days"] >= 30) | (win["team2_rest_days"] >= 30),
        "few_matches": pd.Series(few, index=win.index),
        "new_players": (win["team1_roster_avg_experience"] < 5) | (win["team2_roster_avg_experience"] < 5),
        "no_lineup_ids": no_ids("team1") | no_ids("team2"),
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
    2026-04-05 11:00, iki farklı rakip). pipeline bu maçların formunu sırayla işliyor: ikinci maçın
    formu, serisi, H2H'si birincinin sonucunu içerebiliyor. Tahmin yalnızca datetime < T'yi gördüğü
    için bunu üretemez (üretmemeli de) -- bu satırların form kolonları karşılaştırmadan ayrı tutulur."""
    long = pd.concat([matches[["match_id", "datetime", "team1"]].rename(columns={"team1": "team"}),
                      matches[["match_id", "datetime", "team2"]].rename(columns={"team2": "team"})])
    n = long.groupby(["team", "datetime"])["match_id"].nunique()
    clash = set(n[n > 1].index)
    return pd.Series([(t1, T) in clash or (t2, T) in clash
                      for t1, t2, T in zip(rows["team1"], rows["team2"], rows["datetime"])], index=rows.index)


def row_flags(rows: pd.DataFrame, matches: pd.DataFrame, lineup_df: pd.DataFrame) -> pd.DataFrame:
    """Satır başına bilgi: takımın kaç önceki maçı var, maçta oynayan kadro canlıdaki varsayılan
    kadroyla (en az 4 id'li son kadro) aynı mı."""
    times = _team_match_times(matches)
    idx = default_lineup_index(lineup_df, matches)
    lu = match_lineups(lineup_df)
    out = pd.DataFrame(index=rows.index)
    for side in ("team1", "team2"):
        n_prior, changed = [], []
        for mid, team, T in zip(rows["match_id"], rows[side], rows["datetime"]):
            n_prior.append(int(np.searchsorted(times.get(team, np.array([], dtype="datetime64[ns]")),
                                               np.datetime64(T), "left")))
            changed.append(default_lineup_before(idx, team, T) != lu.get((int(mid), team), ()))
        out[f"{side}_prior_matches"] = n_prior
        out[f"{side}_lineup_changed"] = changed
    return out


# --------------------------------------------------------------------------- #
# Replay
# --------------------------------------------------------------------------- #
def _records(pr, rows: pd.DataFrame, T: pd.Timestamp, lineups: dict, feature_row) -> list[dict]:
    recs = []
    for r in rows.itertuples(index=False):
        L = {r.team1: lineups.get((int(r.match_id), r.team1)), r.team2: lineups.get((int(r.match_id), r.team2))}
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
    lineups = match_lineups(load_lineup_table(processed_dir))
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


def replay_asof(pr, rows: pd.DataFrame, lineups: dict, feature_row) -> pd.DataFrame:
    """Tek (tüm veriyle kurulmuş) Predictor, her satır kendi T anı itibarıyla."""
    recs = []
    for T, g in rows.groupby("datetime", sort=True):
        recs += _records(pr, g, T, lineups, feature_row)
    return pd.DataFrame(recs)


def parity_table(rep: pd.DataFrame, feats: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    m = rep.merge(feats[["match_id", "game_id"] + list(cols)], on=["match_id", "game_id"], how="left")
    out = []
    for c in cols:
        s, t = m[f"serve_{c}"].to_numpy(float), m[c].to_numpy(float)
        d = np.abs(s - t)
        out.append({"feature": c, "n": len(m), "mismatch_rate": float((d > ATOL).mean()),
                    "mean_abs": float(np.nanmean(d)), "max_abs": float(np.nanmax(d))})
    return pd.DataFrame(out).set_index("feature")


# --------------------------------------------------------------------------- #
# Predictor adaptörleri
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
    """Canlı tahmin gibi: kadro verilmez, takımın en az 4 id'li son kadrosu varsayılır."""
    return pr._build_feature_rows(r.team1, r.team2, [r.map_name], r.tier, r.bestOf, match_datetime=T)


def training_firepower_fill(feats: pd.DataFrame) -> dict:
    """Eğitim tablosunun oyuncu performansı doldurma değerleri (kolon medyanı). Medyanla doldurmak
    medyanı değiştirmediği için doldurulmuş kolondan okunabilir. Modelin bir parçası sayılır:
    cut modunda kesilmiş verinin medyanı değil, modelin eğitildiği değer kullanılır."""
    return {c: float(feats[c].median()) for c in PERF_COLS}


# --------------------------------------------------------------------------- #
# Testler
# --------------------------------------------------------------------------- #
_CACHE: dict = {}


def _setup():
    if not _CACHE:
        logging.disable(logging.WARNING)
        maps, matches, feats = load_data()
        lineup_df = load_lineup_table()
        lineups = match_lineups(lineup_df)
        md = load_metadata()
        numeric = md["numeric_features"]
        cutoffs = select_cutoffs(feats, matches, lineups, n_random=24, n_targeted=6, n_busy=1, seed=1)
        rows = feats[feats["datetime"].isin(cutoffs)]
        # pr: parite testleri -- eğitim tablosunun taraf başına doldurma değerleriyle
        # pr_live: canlıdaki gibi varsayılan ayarlar (doldurma metadata'dan, iki tarafa aynı)
        pr = make_predictor(maps, matches, MODELS, firepower_fill=training_firepower_fill(feats))
        pr_live = make_predictor(maps, matches, MODELS)
        _CACHE.update(maps=maps, matches=matches, feats=feats, lineup_df=lineup_df, lineups=lineups, md=md,
                      numeric=numeric, cutoffs=cutoffs, rows=rows, pr=pr, pr_live=pr_live)
    return _CACHE


def _assert_parity(tab: pd.DataFrame) -> None:
    bad = tab[tab["max_abs"] > ATOL]
    assert bad.empty, "eğitim/tahmin farkı:\n" + bad.to_string()


def _without_simultaneous(rep: pd.DataFrame, matches: pd.DataFrame) -> pd.DataFrame:
    return rep[~simultaneous_mask(rep, matches)]


def test_feature_set():
    """Model 28 sayısal kolonla eğitildi (Faz 3, `ph2_4a_dropL1`): oyuncu puanı farkı var, takım adı
    Elo'su ve atılan üçlüler yok; Predictor'ın kolonları metadata'yla aynı."""
    c = _setup()
    num = c["numeric"]
    assert len(num) == 28 and len(set(num)) == 28, len(num)
    assert "diff_pg" in num
    dropped = ("elo", "form_last10", "form_career", "map_win_rate", "team_kddiff_form")
    for base in dropped:
        for col in (f"team1_{base}", f"team2_{base}", f"diff_{base}"):
            assert col not in num, col
    assert "team1_h2h_matches_played" not in num
    assert c["md"].get("model_version") == "pg-28"
    assert c["pr_live"].feature_cols == c["md"]["feature_cols"]


def test_lineup_table_matches_map_rows():
    """Replay'in verdiği tek kadro (match_lineups.parquet), harita satırı olan her maçta harita
    satırlarındaki oyuncularla aynı: puan (kadro tablosu) ile firepower / roster_overlap (harita
    satırları) eğitimde aynı kadroyu görüyor."""
    c = _setup()
    from_maps = map_row_lineups(c["maps"])
    diff = [k for k, v in from_maps.items() if c["lineups"].get(k) != v]
    assert not diff, f"{len(diff)} (maç, takım) farklı, ör. {diff[:3]}"


def test_pg_engine_asof_equals_run():
    """Motorun T anı sorgusu (servis), geçmişi oynatırken her maça yazdığı değerle (pipeline) aynı:
    22 bin (maç, takım) satırının hepsinde pg, pg_rd ve pg_known. Pipeline'ın parquet'e yazdığı
    team1_pg / team2_pg de motorla aynı."""
    from src.player_rating import add_player_ratings
    c = _setup()
    out, eng = add_player_ratings(c["matches"], c["maps"], c["lineups"])
    when = dict(zip(c["matches"]["match_id"].astype(int), c["matches"]["datetime"]))
    worst = {"pg": 0.0, "pg_rd": 0.0, "pg_known": 0.0}
    for mid, team, pg, rd, known in out.itertuples(index=False):
        v = eng.team_value(team, c["lineups"].get((int(mid), team), ()), when[int(mid)])
        worst["pg"] = max(worst["pg"], abs(v["pg"] - pg))
        worst["pg_rd"] = max(worst["pg_rd"], abs(v["pg_rd"] - rd))
        worst["pg_known"] = max(worst["pg_known"], abs(v["pg_known"] - known))
    assert all(w <= ATOL for w in worst.values()), worst
    f = c["feats"]
    pg = out.set_index(["match_id", "team_name"])["pg"]
    for side in ("team1", "team2"):
        exp = pg.reindex(pd.MultiIndex.from_arrays([f["match_id"], f[side]])).to_numpy()
        assert np.allclose(f[f"{side}_pg"].to_numpy(), exp, rtol=0, atol=ATOL), side
    assert np.allclose(f["diff_pg"], f["team1_pg"] - f["team2_pg"], rtol=0, atol=ATOL)


def test_asof_parity():
    """Tüm veriyle kurulan Predictor, her maçı kendi anı itibarıyla: bütün feature'lar eğitimle aynı.
    Aynı anda iki maçı olan takımların satırlarında da puan kolonları aynı."""
    c = _setup()
    rep = replay_asof(c["pr"], c["rows"], c["lineups"], feature_row)
    sim = simultaneous_mask(rep, c["matches"])
    assert len(rep) == len(c["rows"]) and int((~sim).sum()) >= 100
    _assert_parity(parity_table(rep[~sim], c["feats"], c["numeric"]))
    _assert_parity(parity_table(rep, c["feats"], list(PG_COLS)))
    m = rep.merge(c["feats"][["game_id", "map_name", "tier", "bestOf"]], on="game_id", suffixes=("", "_t"))
    for col, train_col in (("serve_map_name", "map_name_t"), ("serve_tier", "tier"), ("serve_bestOf", "bestOf")):
        assert (m[col] == m[train_col].astype(str)).all(), col


def test_cut_parity():
    """Asıl şart: Predictor sadece T'den önceki veriyle kurulur. Bütün feature'lar eğitimle aynı;
    ayrıca tüm veriyle kurulmuş Predictor'ın T anı sorgusuyla da aynı (T'den sonrası sızmıyor)."""
    c = _setup()
    fill = training_firepower_fill(c["feats"])
    cutoffs = c["cutoffs"][::6][:5]
    rep = replay_cut(cutoffs, partial(make_predictor, firepower_fill=fill), feature_row)
    assert len(rep) > 0
    _assert_parity(parity_table(_without_simultaneous(rep, c["matches"]), c["feats"], c["numeric"]))
    _assert_parity(parity_table(rep, c["feats"], list(PG_COLS)))
    asof = replay_asof(c["pr"], c["rows"][c["rows"]["datetime"].isin(cutoffs)], c["lineups"], feature_row)
    a, b = rep.set_index("game_id").sort_index(), asof.set_index("game_id").sort_index()
    for col in (f"serve_{x}" for x in c["numeric"]):
        assert np.allclose(a[col], b[col], rtol=0, atol=ATOL), col


def test_pg_fallback_parity():
    """Kadrosunda hiç oyuncu id'si olmayan taraf (puan = takım adı Elo'su, motorun kendi defteri):
    bu satırların hepsinde (veride ~200 harita satırı) Predictor eğitimle aynı feature'ları üretir."""
    c = _setup()
    f = c["feats"]
    empty = [len(c["lineups"].get((int(m), t), ())) == 0 or len(c["lineups"].get((int(m), u), ())) == 0
             for m, t, u in zip(f["match_id"], f["team1"], f["team2"])]
    rows = f[np.array(empty)]
    assert len(rows) >= 100, len(rows)
    rep = replay_asof(c["pr"], rows, c["lineups"], feature_row)
    _assert_parity(parity_table(rep, f, list(PG_COLS)))
    _assert_parity(parity_table(_without_simultaneous(rep, c["matches"]), f, c["numeric"]))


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


def test_map_context_matches_training():
    """Kazanma modelinin harita kolonları (map_elo, map_experience) MapContext'ten (servis) ve
    pipeline'dan (eğitim) aynı geliyor."""
    from src.map_context import check_consistency
    c = _setup()
    assert check_consistency(c["pr"].map_context, c["feats"], n=2000) <= ATOL


def test_pg_after_simultaneous_matches():
    """Aynı anda iki maç oynayan takımın (veride 9 (takım, an)) bir SONRAKİ maçı: puan iki maçın
    güncellemesini de içermeli (motor aynı andaki maçları tek grup olarak işler)."""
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
    _assert_parity(parity_table(replay_asof(c["pr"], rows, c["lineups"], feature_row), feats, c["numeric"]))


def test_firepower_fill_matches_training():
    """Doldurma değerleri: predict.training_firepower_medians eğitim tablosunun taraf başına
    medyanlarıyla birebir aynı; model metadata'sındaki `firepower_fill` (train.py yazar) iki tarafa
    da bunların ortalaması ve canlı Predictor onu kullanıyor."""
    from src.pipeline import build_player_match_agg
    from src.predict import PredictConfig, training_firepower_medians
    c = _setup()
    expected = training_firepower_fill(c["feats"])
    got = training_firepower_medians(c["maps"], build_player_match_agg(c["maps"]), PredictConfig().player_form_window)
    for k, v in expected.items():
        assert abs(got[k] - v) <= ATOL, (k, got[k], v)
    meta = c["md"]["firepower_fill"]
    assert set(meta) == set(PERF_COLS), sorted(meta)
    live = c["pr_live"].firepower_fill
    assert live == meta
    for stat in PERF_STATS:
        a, b = f"team1_team_{stat}_form", f"team2_team_{stat}_form"
        assert meta[a] == meta[b] and abs(meta[a] - (expected[a] + expected[b]) / 2) <= ATOL, stat


def _players_with_form(maps: pd.DataFrame, T) -> set:
    """T'den önce en az bir haritada ADR'ı kayıtlı oyuncular (roster_avg_experience'ın saydığı)."""
    m = maps[maps["datetime"] < T]
    out = set()
    for side in ("team1", "team2"):
        for p in range(1, 6):
            ok = m[f"{side}_player{p}_id"].notna() & m[f"{side}_player{p}_adr"].notna()
            out |= {int(x) for x in m.loc[ok, f"{side}_player{p}_id"]}
    return out


def test_live_defaults():
    """Canlı tahmin (kadro ve tarih verilmeden): varsayılan kadro her takım için en az 4 id'li son
    kadro (motordan bağımsız hesapla aynı); kadro özellikleri o kadroyla; iki sıra birbirinin aynası."""
    c = _setup()
    pr = c["pr_live"]
    T = pr.default_match_datetime
    idx = default_lineup_index(c["lineup_df"], c["matches"])
    for team in pr.known_teams:
        exp = default_lineup_before(idx, team, T)
        got = pr.latest_roster.get(team)
        assert (tuple(got) if got is not None else None) == exp, team

    team1, team2 = "Team Vitality", "Natus Vincere"
    X = pr._build_feature_rows(team1, team2, ["Mirage"], "tier1", 3)
    rost = {}
    for side in ("team1", "team2"):
        for mid, team, dt in zip(c["maps"]["match_id"], c["maps"][side], c["maps"]["datetime"]):
            rost.setdefault(team, []).append((dt, int(mid)))
    from_maps = map_row_lineups(c["maps"])
    with_form = _players_with_form(c["maps"], T)
    for side, team in (("team1", team1), ("team2", team2)):
        lu = set(pr.latest_roster[team])
        last_map_match = max(rost[team])[1]
        assert X[f"{side}_roster_overlap_prev"].iloc[0] == len(lu & set(from_maps[(last_map_match, team)]))
        assert X[f"{side}_roster_avg_experience"].iloc[0] == len(lu & with_form)
    Y = pr._build_feature_rows(team2, team1, ["Mirage"], "tier1", 3)
    for col in X.columns:
        if col.startswith("team1_") and "team2_" + col[6:] in X.columns:
            assert np.isclose(float(X[col].iloc[0]), float(Y["team2_" + col[6:]].iloc[0]), atol=ATOL), col
    p1 = pr.predict(team1, team2, "Mirage")["team1_win_probability"]
    p2 = pr.predict(team2, team1, "Mirage")["team2_win_probability"]
    assert abs(p1 - p2) < 1e-3


def test_order_invariance_and_fallbacks():
    """Takım sırası sonucu değiştirmez (API sözü): X(B,A) = ayna(X(A,B)) ve P(A,B) + P(B,A) = 1 --
    harita satırı olmayan (kadrosu ham is_total satırından bilinen) takım, en az 4 id'li kadrosu hiç
    olmayan takım (puan = takım adı Elo'su) ve veride hiç olmayan takım dahil."""
    from src.symmetry import mirror_features
    c = _setup()
    pr = c["pr_live"]
    T = pr.default_match_datetime
    T_ns = int(pd.Timestamp(T).as_unit("ns").value)
    with_roster = ["Team Vitality", "Natus Vincere"]
    assert all(t in pr._roster_rows and t in pr.latest_roster for t in with_roster)
    # harita satırı yok ama is_total kadrosu var: puan oyunculardan
    raw_only = sorted(t for t in pr.active_teams if t not in pr._roster_rows and t in pr.latest_roster)[:2]
    assert len(raw_only) == 2
    for t in raw_only:
        v = pr.ratings.team_value(t, pr.latest_roster[t], T)
        assert v["pg_known"] >= DEFAULT_LINEUP_MIN and pr._team_side(t, with_roster[0], T, None)["pg"] == v["pg"]
    # en az 4 id'li kadrosu yok: puan takım adı Elo'su
    no_lineup = sorted(t for t in pr.active_teams if t not in pr.latest_roster) or \
        sorted(t for t in pr.known_teams if t not in pr.latest_roster)
    assert no_lineup
    nl = no_lineup[0]
    assert pr._team_side(nl, with_roster[0], T, None)["pg"] == pr.ratings.team_elo(nl, T_ns)
    # veride olmayan takım: puan = başlangıç Elo'su (pipeline'da id'siz yeni takımın aldığı değer)
    unknown = "Bilinmeyen Takım (test)"
    assert unknown not in pr.known_teams
    assert pr._team_side(unknown, with_roster[0], T, None)["pg"] == pr.ratings.cfg.team_initial

    pairs = [tuple(with_roster), (raw_only[0], with_roster[0]), tuple(raw_only), (nl, with_roster[0]),
             (nl, raw_only[0]), (unknown, with_roster[0])]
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


# --------------------------------------------------------------------------- #
# Seri etkisi (src/series.py, re_mp)
# --------------------------------------------------------------------------- #
def _independent_series_reference(q: np.ndarray, P: np.ndarray, best_of: int) -> dict:
    """src/series.series_from_maps'in seri etkisinden önceki hâli (db9f281), değiştirilmeden:
    haritalar bağımsız. σ = 0'da yeni kod bununla BİREBİR aynı olmalı."""
    from src.series import PLAY_POSITIONS, WINS_NEEDED, _series_dp
    from src.veto import ALL_PERMS, POOL_SIZE
    need = WINS_NEEDED[best_of]
    order = ALL_PERMS[:, PLAY_POSITIONS[best_of]]
    finished, reach = _series_dp(q[:, order], need)
    scores = {s: (P * v).sum(1) for s, v in sorted(finished.items())}
    onehot = np.eye(POOL_SIZE)[order]
    return {"team1_win": sum(v for (w, _), v in scores.items() if w == need), "scores": scores,
            "map_played": np.einsum("np,npk,pkm->nm", P, reach, onehot), "map_in_veto": P @ onehot.sum(1)}


def test_series_dependence_math():
    """Seri etkisinin matematiği (veri gerekmez, rastgele q ve veto dağılımı):
    σ = 0 eski bağımsız hesapla birebir aynı; σ > 0'da her haritanın marjinal olasılığı korunur, Bo1
    değişmez, skor olasılıkları 1'e toplanır, takım sırası (q -> 1 - q) skorları aynalar; Bo3/Bo5'te
    3 haritalık (uzun) seriler azalır; decider'ın 1-1 sonrası olasılığı σ = 0'da q'nun kendisi."""
    from scipy.special import expit
    from src.series import (PLAY_POSITIONS, _GH_W, _GH_X, decider_win_if_reached, marginal_preserving_logit,
                            series_for_lineup, series_from_maps)
    rng = np.random.default_rng(3)
    sigma, n = 0.657, 40
    for bo in (1, 3, 5):
        q = rng.uniform(0.03, 0.97, (n, 7))
        P = rng.dirichlet(np.full(5040, 0.3), n)
        k = len(PLAY_POSITIONS[bo])
        ref = _independent_series_reference(q, P, bo)
        new0 = series_from_maps(q, P, bo)
        assert list(new0["scores"]) == list(ref["scores"])
        for key in ("team1_win", "map_played", "map_in_veto"):
            assert np.array_equal(new0[key], ref[key]), (bo, key)
        assert all(np.array_equal(new0["scores"][s], ref["scores"][s]) for s in ref["scores"]), bo
        assert all(np.array_equal(series_from_maps(q, P, bo, 0.0)["scores"][s], ref["scores"][s]) for s in ref["scores"])

        re = series_from_maps(q, P, bo, sigma)
        assert np.allclose(sum(re["scores"].values()), 1, rtol=0, atol=1e-12)
        sw = series_from_maps(1 - q, P, bo, sigma)
        for (w, l), v in re["scores"].items():
            assert np.allclose(v, sw["scores"][(l, w)], rtol=0, atol=1e-12), (bo, w, l)
        assert np.allclose(re["map_in_veto"], ref["map_in_veto"], rtol=0, atol=0)
        lin0, lin = series_for_lineup(q[:, :k], bo), series_for_lineup(q[:, :k], bo, sigma)
        if bo == 1:
            assert np.allclose(re["team1_win"], ref["team1_win"], rtol=0, atol=1e-12)
            assert np.allclose(lin["team1_win"], q[:, 0], rtol=0, atol=1e-12)
        else:
            longest = [s for s in re["scores"] if sum(s) == 2 * (k // 2 + 1) - 1]
            assert sum(re["scores"][s] for s in longest).mean() < sum(ref["scores"][s] for s in longest).mean()
            assert np.allclose(decider_win_if_reached(q[:, :k], bo, 0.0), q[:, k - 1], rtol=0, atol=1e-15)
        assert all(np.array_equal(lin0["scores"][s], v) for s, v in
                   series_for_lineup(q[:, :k], bo, 0.0)["scores"].items())
    lc = marginal_preserving_logit(q, sigma)
    marg = np.tensordot(expit(lc[..., None] + sigma * _GH_X), _GH_W, axes=([-1], [0]))
    assert np.allclose(marg, q, rtol=0, atol=1e-9)


def test_series_dependence_serving():
    """σ model metadata'sından okunuyor (yoksa / başka model sürümü için uydurulmuşsa 0); canlı seri
    tahmini o σ'yla: Bo1'de seri olasılığı haritanın olasılığına eşit, Bo3 skor dağılımı takım
    sırasıyla aynalanıyor, σ = 0'a göre seri olasılığı değişiyor ama harita olasılıkları değişmiyor."""
    from src.series import series_sigma
    c = _setup()
    md, pr = c["md"], c["pr_live"]
    dep = md.get("series_dependence")
    assert dep and dep["kind"] == "re_mp" and dep["map_model_version"] == md["model_version"], dep
    assert pr.series_sigma == series_sigma(md) == float(dep["sigma"]) > 0
    assert series_sigma({k: v for k, v in md.items() if k != "series_dependence"}) == 0.0
    assert series_sigma(md | {"model_version": "başka-sürüm"}) == 0.0

    a, b = "Team Vitality", "Natus Vincere"
    r1 = pr.predict_series(a, b, 1)
    assert r1["series"]["team1_win_probability"] == r1["lineup"][0]["team1_win_probability"]
    r_ab, r_ba = pr.predict_series(a, b, 3), pr.predict_series(b, a, 3)
    assert f"σ={pr.series_sigma:g}" in r_ab["model"]
    for key in ("series", "series_overall"):
        sa = {x["score"]: x["probability"] for x in r_ab[key]["score_probabilities"]}
        sb = {x["score"]: x["probability"] for x in r_ba[key]["score_probabilities"]}
        for sc, p in sa.items():
            w, l = sc.split("-")
            assert abs(p - sb[f"{l}-{w}"]) <= 1e-4, (key, sc, p, sb)
        assert abs(r_ab[key]["team1_win_probability"] + r_ba[key]["team1_win_probability"] - 1) <= 1e-4
    saved = pr.series_sigma
    try:
        pr.series_sigma = 0.0
        r0 = pr.predict_series(a, b, 3)
    finally:
        pr.series_sigma = saved
    assert [m["team1_win_probability"] for m in r0["maps"]] == [m["team1_win_probability"] for m in r_ab["maps"]]
    assert [m["team1_win_probability"] for m in r0["lineup"]] == [m["team1_win_probability"] for m in r_ab["lineup"]]
    p3 = {r: sum(x["probability"] for x in rr["series"]["score_probabilities"] if x["score"] in ("2-1", "1-2"))
          for r, rr in (("0", r0), ("re", r_ab))}
    assert p3["re"] < p3["0"], p3


TESTS = (test_feature_set, test_lineup_table_matches_map_rows, test_firepower_fill_matches_training,
         test_pg_engine_asof_equals_run, test_live_defaults, test_order_invariance_and_fallbacks,
         test_asof_parity, test_cut_parity, test_pg_fallback_parity, test_pg_after_simultaneous_matches,
         test_series_context_cut_equals_asof, test_map_context_matches_training,
         test_series_dependence_math, test_series_dependence_serving)


# --------------------------------------------------------------------------- #
# CLI: tam rapor
# --------------------------------------------------------------------------- #
def report(mode: str, workers: int, save: Path | None, n_random: int, n_targeted: int, n_busy: int) -> None:
    logging.disable(logging.WARNING)
    maps, matches, feats = load_data()
    lineup_df = load_lineup_table()
    lineups = match_lineups(lineup_df)
    numeric = load_metadata()["numeric_features"]
    cutoffs = select_cutoffs(feats, matches, lineups, n_random=n_random, n_targeted=n_targeted, n_busy=n_busy)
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
                              rows, lineups, fn)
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
            flags = row_flags(rep, matches, lineup_df)
            changed = (flags["team1_lineup_changed"] | flags["team2_lineup_changed"]).to_numpy()
            ok = ~changed & ~sim.to_numpy()
            print(f"kadrosu varsayılan kadroyla aynı satırlar ({int(ok.sum())}): fark >ATOL olan feature'lar:",
                  list(parity_table(rep[ok], feats, numeric).query("max_abs > @ATOL").index) or "yok")
            print(f"kadrosu farklı satırlar ({int(changed.sum())}): bu fark bilgi eksikliği, sapma değil "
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
