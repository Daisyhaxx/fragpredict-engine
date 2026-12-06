"""
tests/test_team_history.py
---------------------------
Takım geçmişi anahtarı (src/team_history.py): ad devri, kadro kopması, nedensellik, servis.

    python tests/test_team_history.py          # pytest gerekmez
    python -m pytest tests/test_team_history.py -q
"""
from __future__ import annotations

import logging
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)
os.environ["SUPABASE_URL"] = ""
os.environ["SUPABASE_KEY"] = ""

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from src.team_history import SEP, HistoryConfig, TeamHistory  # noqa: E402

T0 = pd.Timestamp("2026-01-01")
A5 = (1, 2, 3, 4, 5)
B5 = (11, 12, 13, 14, 15)
PROCESSED = ROOT / "data" / "processed"


# --------------------------------------------------------------------------- #
# Yapay veri
# --------------------------------------------------------------------------- #
def _build(rows, **cfg):
    """rows: (gün, takım, kadro) -- rakip kadrosuz 'X<n>'. Döner: (history, satır sırasıyla anahtarlar)."""
    m, lu = [], {}
    for i, (day, team, players) in enumerate(rows, start=1):
        m.append({"match_id": i, "datetime": T0 + pd.Timedelta(days=day), "team1": team, "team2": f"X{i}"})
        lu[(i, team)] = tuple(players)
    h = TeamHistory(HistoryConfig(**cfg)).run(pd.DataFrame(m), lu)
    return h, [h.keys[(i, team)] for i, (_, team, _) in enumerate(rows, start=1)]


def _keys(*rows, **cfg):
    return _build(rows, **cfg)[1]


def test_plain_team_keeps_its_name():
    assert _keys((0, "A", A5), (5, "A", A5), (300, "A", (1, 2, 3, 8, 9)), (900, "A", (8, 9, 1, 20, 21))) == ["A"] * 4


def test_rename_and_chain():
    assert _keys((0, "A", A5), (9, "B", A5), (40, "C", (1, 2, 3, 4, 9))) == ["A", "A", "A"]
    assert _keys((0, "A", A5), (9, "B", A5), cross_names=False) == ["A", "B"]


def test_partial_move_and_gap():
    assert _keys((0, "A", A5), (9, "B", (1, 2, 3, 8, 9)))[1] == "B"       # 3 oyuncu yetmez
    assert _keys((0, "A", A5), (9, "B", (1, 2, 3, 4)))[1] == "A"          # 4 bilinen oyuncu yeter
    assert _keys((0, "A", A5), (180, "B", A5))[1] == "A"
    assert _keys((0, "A", A5), (181, "B", A5))[1] == "B"                  # 180 günden uzun ara


def test_old_name_continues_with_new_roster():
    """Çekirdek B'ye geçti, A adı başka kadroyla yaşıyor: geçmiş paylaşılmaz."""
    k = _keys((0, "A", A5), (9, "B", A5), (12, "A", B5), (30, "B", A5), (31, "A", B5), (40, "A", (5, 12, 13, 14, 15)))
    a2 = f"A{SEP}2"
    assert k == ["A", "A", a2, "A", a2, a2]
    # geride kalan tek oyuncuyla dönen eski ad da geçmişi geri almaz
    assert _keys((0, "A", A5), (9, "B", (1, 2, 3, 4, 9)), (12, "A", (5, 12, 13, 14, 15)))[2] == a2


def test_same_name_unrelated_roster():
    assert _keys((0, "A", A5), (30, "A", B5), (35, "A", B5)) == ["A", f"A{SEP}2", f"A{SEP}2"]
    assert _keys((0, "A", A5), (30, "A", B5), split_empty=False) == ["A", "A"]
    assert _keys((0, "A", A5), (30, "A", (5, 12, 13, 14, 15))) == ["A", "A"]  # 1 ortak: aynı geçmiş


def test_one_off_lineups_return():
    """Tek maçlık bambaşka kadro / akademide oynayan ana kadro: asıl kadrolar dönünce geçmişleri de döner."""
    assert _keys((0, "A", A5), (1, "A", B5), (2, "A", A5)) == ["A", f"A{SEP}2", "A"]
    k = _keys((0, "M", A5), (0, "M Academy", B5), (5, "M Academy", (1, 2, 3, 4, 11)), (9, "M", A5), (9.5, "M Academy", B5))
    assert k == ["M", "M Academy", "M", "M", "M Academy"]


def test_temporary_mix_is_returned():
    """Milli takım: 4 oyuncu 3 gün oynar; kulüp yalnız 2 ortak oyuncuyla dönse de geçmişini geri alır,
    milli takım sonra geçmişi yeniden sahiplenmez. 14 günden uzun süren devir kalıcıdır."""
    club = [(0, "Club", A5), (9, "Nation", (1, 2, 3, 4, 9)), (11, "Nation", (1, 2, 3, 4, 9))]
    assert _keys(*club, (60, "Club", (1, 5, 31, 32, 33))) == ["Club"] * 4
    assert _keys(*club, (60, "Club", ()))[-1] == "Club"
    k = _keys(*club, (40, "Nation", (1, 2, 3, 4, 9)), (60, "Club", (1, 5, 31, 32, 33)))
    assert k[-1] != "Club"
    k = _keys(*club, (20, "Club", A5), (30, "Club", A5), (45, "Nation", (1, 2, 41, 42, 43)), (46, "Club", A5))
    assert k[-1] == "Club" and k[-2] != "Club"


def test_stand_in_and_unknown_lineups():
    assert _keys((0, "A", A5), (3, "A", (1, 2, 3, 4, 77)), (6, "B", A5))[2] == "A"
    # kadrosu bilinmeyen maç adın elindeki anahtarda kalır; devri tetiklemez
    assert _keys((0, "A", A5), (3, "A", ()), (4, "B", (1, 2)), (5, "A", A5)) == ["A", "A", "B", "A"]
    # devirden (14 gün) sonra eski adın kadrosuz maçı geçmişi geri almaz
    assert _keys((0, "A", A5), (5, "B", A5), (25, "B", A5), (26, "A", ()))[3] == f"A{SEP}2"
    # hiç kadrosu bilinmeyen geçmiş, ilk bilinen kadroyla sürer
    assert _keys((0, "A", ()), (5, "A", A5)) == ["A", "A"]


def test_swap_cycle():
    """İki ad kadrolarını takas eder, sonra geri döner: geçmiş kadroyu izler."""
    k = _keys((0, "A", A5), (0, "B", B5), (20, "A", B5), (20, "B", A5), (60, "A", A5), (60, "B", B5))
    assert k == ["A", "B", "B", "A", "A", "B"]


def test_two_sides_never_share():
    """Aynı maçın iki tarafı (veri hatası: aynı oyuncular iki tarafta) ve aynı anda iki maç."""
    m = pd.DataFrame({"match_id": [1, 2], "datetime": [T0, T0 + pd.Timedelta(days=5)],
                      "team1": ["A", "B"], "team2": ["X", "C"]})
    lu = {(1, "A"): A5, (2, "B"): A5, (2, "C"): (1, 2, 3, 4, 9)}
    h = TeamHistory().run(m, lu)
    assert (h.keys[(2, "B")], h.keys[(2, "C")]) == ("A", "C")
    sw = m.assign(team1=m["team2"], team2=m["team1"])
    assert TeamHistory().run(sw, lu).keys == h.keys                        # taraf sırasından bağımsız


# --------------------------------------------------------------------------- #
# Gerçek veri
# --------------------------------------------------------------------------- #
_CACHE: dict = {}


def _data():
    if not _CACHE:
        from src.player_rating import load_match_lineups
        m = pd.read_parquet(PROCESSED / "matches_summary.parquet")
        lu = load_match_lineups(PROCESSED / "match_lineups.parquet")
        _CACHE.update(m=m, lu=lu, h=TeamHistory().run(m, lu))
    return _CACHE


def _predictor():
    if "pr" not in _CACHE:
        logging.disable(logging.WARNING)
        from src.predict import Predictor
        _CACHE["pr"] = Predictor()
    return _CACHE["pr"]


def test_real_data_invariants():
    c = _data()
    m, h = c["m"], c["h"]
    k1 = [h.keys[(int(i), t)] for i, t in zip(m["match_id"], m["team1"])]
    k2 = [h.keys[(int(i), t)] for i, t in zip(m["match_id"], m["team2"])]
    assert all(a != b for a, b in zip(k1, k2))
    assert not any(SEP in t for t in set(m["team1"]) | set(m["team2"]))
    maps = pd.read_parquet(PROCESSED / "maps_clean.parquet", columns=["match_id", "team1", "team2"])
    assert all((int(i), t) in h.keys for s in ("team1", "team2") for i, t in zip(maps["match_id"], maps[s]))


def test_causal():
    """T'den sonraki maçların takımları, sonuçları ve kadroları bozulunca (ya da hiç olmayınca) T'ye kadarki
    anahtarlar değişmez; tüm veriyle kurulan geçmişin T sorgusu, kesilmiş geçmişinkiyle aynı."""
    c = _data()
    m, lu = c["m"], c["lu"]
    rng = np.random.default_rng(0)
    for T in m["datetime"].quantile([0.3, 0.6, 0.9, 0.98]):
        after = m["datetime"] > T
        bad = m.copy()
        bad.loc[after, "team1"] = rng.permutation(bad.loc[after, "team1"].to_numpy())
        ids = set(m.loc[after, "match_id"].astype(int))
        vals = [v for (i, _), v in lu.items() if i in ids]
        rng.shuffle(vals)
        lu2 = {k: (vals.pop() if k[0] in ids else v) for k, v in lu.items()}
        lu2 |= {(int(i), t): A5 for i, t in zip(bad.loc[after, "match_id"], bad.loc[after, "team1"])}
        h2 = TeamHistory().run(bad, lu2)
        cut = TeamHistory().run(m[~after], lu)
        past = m[~after]
        for s in ("team1", "team2"):
            for i, t in zip(past["match_id"].astype(int), past[s]):
                assert h2.keys[(i, t)] == c["h"].keys[(i, t)] == cut.keys[(i, t)], (T, i, t)
        nxt = m[after].sort_values(["datetime", "match_id"])
        nxt = nxt[nxt["datetime"] == nxt["datetime"].iloc[0]]
        for i, t1, t2, when in nxt[["match_id", "team1", "team2", "datetime"]].itertuples(index=False):
            got = cut.pair(t1, lu.get((int(i), t1)), t2, lu.get((int(i), t2)), when)
            assert got == (c["h"].keys[(int(i), t1)], c["h"].keys[(int(i), t2)])


def test_served_history_follows_roster():
    """1w Team'in beşlisi 7 Ağustos 2026'ya kadar TDK adıyla oynadı (devir), 1w Team adının önceki 16 maçı
    ortak oyuncusuz başka bir kadronun (ayrım). Tahminin gördüğü geçmiş: TDK + yeni 1w, eski 1w değil."""
    pr = _predictor()
    maps = pd.read_parquet(PROCESSED / "maps_clean.parquet")
    move = pd.Timestamp("2026-08-07")
    for name in ("Mirage", "Nuke", "Dust2"):
        d = maps[maps["map_name"] == name]
        is_tdk = (d["team1"] == "TDK") | (d["team2"] == "TDK")
        is_1w = ((d["team1"] == "1w Team") | (d["team2"] == "1w Team")) & (d["datetime"] >= move)
        want = d[is_tdk | is_1w]["match_id"].nunique()
        X = pr._build_feature_rows("1w Team", "Team Vitality", [name], "tier1", 3)
        assert X["team1_map_experience"].iloc[0] == want, (name, X["team1_map_experience"].iloc[0], want)


def test_public_names_unchanged():
    """İç anahtar dışarı sızmaz: bilinen/aktif takımlar ve parquet'teki adlar veri tablosundaki adlar."""
    pr = _predictor()
    m = _data()["m"]
    assert pr.known_teams == set(m["team1"]) | set(m["team2"])
    assert pr.active_teams <= pr.known_teams
    f = pd.read_parquet(PROCESSED / "features_engineered.parquet", columns=["game_id", "team1", "team2"])
    mp = pd.read_parquet(PROCESSED / "maps_clean.parquet")
    mp = mp[mp["game_id"].isin(f["game_id"])][["game_id", "team1", "team2"]]
    assert (f.sort_values("game_id").to_numpy() == mp.sort_values("game_id").to_numpy()).all()
    r = pr.predict_series("1w Team", "Team Vitality", 3)
    assert (r["team1"], r["team2"]) == ("1w Team", "Team Vitality")


def test_feature_rows_aligned():
    """features_engineered'ın her satırı kendi haritasının: adsız/galipsiz satırlar (labeled_maps süzgeci)
    görünen adları, etiketi ya da takım özelliklerini kaydırmaz. Harita deneyimi ve form, anahtarlardan
    bağımsız yeniden sayılır."""
    c = _data()
    m, h = c["m"].set_index("match_id"), c["h"]
    maps = pd.read_parquet(PROCESSED / "maps_clean.parquet")
    f = pd.read_parquet(PROCESSED / "features_engineered.parquet")
    unlabeled = maps["map_name"].isna() | maps["team1_map_win"].isna()
    assert 50 < unlabeled.sum() and len(f) == (~unlabeled).sum() and f["game_id"].is_unique
    j = f.merge(maps[~unlabeled], on="game_id", suffixes=("", "_m"), validate="one_to_one")
    for col in ("match_id", "datetime", "team1", "team2", "map_name", "team1_map_win"):
        assert (j[col] == j[f"{col}_m"]).all(), col
    played = {}
    for mid, when, name, t1, t2 in maps.loc[~unlabeled, ["match_id", "datetime", "map_name", "team1", "team2"]].itertuples(index=False):
        for t in (t1, t2):
            played.setdefault((h.keys[(int(mid), t)], name), {})[mid] = when
    results = {}
    for mid, r in m.iterrows():
        for t, won in ((r["team1"], r["team1_match_win"]), (r["team2"], 1 - r["team1_match_win"])):
            if pd.notna(won):
                results.setdefault(h.keys[(int(mid), t)], []).append((r["datetime"], mid, won))
    for r in f.sample(1500, random_state=0).to_dict("records"):
        for s in ("team1", "team2"):
            key = h.keys[(int(r["match_id"]), r[s])]
            assert r[f"{s}_map_experience"] == sum(d < r["datetime"] for d in played[(key, r["map_name"])].values())
            past = [w for d, _, w in sorted(results.get(key, [])) if d < r["datetime"]][-5:]
            assert abs(r[f"{s}_form_last5"] - (np.mean(past) if past else 0.5)) < 1e-9, (r["game_id"], s)


def test_statless_maps_and_unknown_results_by_key():
    """Adsız/galipsiz haritalar anahtarla da kadro geçmişinde, harita durumunda değil."""
    pr = _predictor()
    maps = pd.read_parquet(PROCESSED / "maps_clean.parquet")
    h = _data()["h"]
    rows = maps[maps["map_name"].isna() | maps["team1_map_win"].isna()]
    for mid, t in zip(rows["match_id"], rows["team1"]):
        assert (pr._key_roster_rows[h.keys[(int(mid), t)]]["match_id"] == mid).sum() == 1
    assert pr.map_context.team_map_long["map_name"].notna().all()
    assert len(pr.map_context.team_map_long) == sum(
        g["map_name"].nunique() * 2 for _, g in maps[maps["map_name"].notna() & maps["team1_map_win"].notna()].groupby("match_id"))


TESTS = [v for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]

if __name__ == "__main__":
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
