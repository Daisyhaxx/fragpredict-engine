"""
tests/test_data_fixes.py
-------------------------
Ham verideki hataların temizlikte (src/eda_cleaning.py) ve özelliklerde (src/pipeline.py) düzeltilmesi.

    python tests/test_data_fixes.py            # pytest gerekmez

Yapay veriyle kurallar; gerçek veriyle (data/processed) sonuç.
"""
from __future__ import annotations

import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src import eda_cleaning as eda  # noqa: E402
from src import pipeline as pl  # noqa: E402

STATS = ("kills", "deaths", "assists", "adr", "kast", "kddiff")
CFG = eda.CleaningConfig(Path("."), Path("."))
A, B = [1, 2, 3, 4, 5], [11, 12, 13, 14, 15]


def _row(mid, gid, name, s1, s2, m1=2, m2=1, total=False, best_of=3, day=0, p1=A, p2=B, t1="A", t2="B", stat=None):
    r = {"match_id": mid, "game_id": gid, "tournament": "T", "team1_id": 1, "team2_id": 2, "team1": t1, "team2": t2,
         "team1_raw": t1, "team2_raw": t2, "score1_match": float(m1), "score2_match": float(m2), "is_total": total,
         "bestOf": best_of, "score1_game": s1, "score2_game": s2, "map_name": name, "tier": "tier1", "team1_win": 0,
         "datetime": str(pd.Timestamp("2026-01-01") + pd.Timedelta(days=day))}
    for s, ps in (("team1", p1), ("team2", p2)):
        for i in range(5):
            r[f"{s}_player{i + 1}"] = f"p{ps[i]}"
            r[f"{s}_player{i + 1}_id"] = float(ps[i])
            for c in STATS:
                r[f"{s}_player{i + 1}_{c}"] = 50.0 + (gid if stat is None else stat) + i
    return r


def _maps(rows):
    return eda.build_map_level_table(pd.DataFrame(rows), CFG)


def _played(m):
    return pl.labeled_maps(m)


# 1
def test_recover_total_row_map():
    own = [_row(1, 10, "Nuke", 13, 5), _row(1, 11, "Mirage", 5, 13)]
    m = _maps(own + [_row(1, -10, "Ancient", 13, 9, total=True, p1=[1, 2, 3, 4, 9])])
    r = m[m["recovered"]]
    assert len(m) == 3 and list(r["map_name"]) == ["Ancient"] and r["team1_map_win"].iloc[0] == 1
    assert r[[c for c in m if c.endswith(STATS)]].isna().all(axis=None)            # seri toplamı istatistiği sızmaz
    assert [r[f"team1_player{i}_id"].iloc[0] for i in range(1, 6)] == A            # maçın kadrosu
    for bad in (_row(1, -10, "Nuke", 13, 9, total=True),                           # harita zaten var
                _row(1, -10, "Ancient", 9, 13, total=True),                        # seri skoruna sığmıyor
                _row(1, -10, "Ancient", 1, 0, total=True),                         # geçersiz skor
                _row(1, -10, "Ancient", 0, 0, total=True)):                        # oynanmamış
        assert not _maps(own + [bad])["recovered"].any(), bad


def test_recovered_map_not_in_veto_order():
    g = pd.DataFrame([_row(1, 10, "Nuke", 13, 5), _row(1, 11, "Mirage", 5, 13),
                      _row(1, -10, "Ancient", 13, 9, total=True)])
    m, ms = eda.build_map_level_table(g, CFG), eda.build_match_summary_table(g)
    v = eda.build_match_veto_table(g, m, ms, CFG).iloc[0]
    assert v["map_order"] == ["Nuke", "Mirage"] and v["veto_status"] == "missing_maps"


def test_recovered_map_not_counted_twice_in_rating():
    from src.player_rating import PlayerRatingConfig, map_results, match_games
    m = _maps([_row(1, 10, "Nuke", 13, 5), _row(1, -10, "Ancient", 13, 9, total=True)])
    games = match_games(1, 1.0, 2.0, 1.0, 1500, 1500, map_results(m), PlayerRatingConfig())
    assert len(games) == 3 and sum(s for s, _ in games) == 2


def test_statless_maps_do_not_use_the_form_window():
    pm = pd.DataFrame({"match_id": range(8), "datetime": pd.date_range("2026-01-01", periods=8), "team_id": 1,
                       "player_id": 1, "adr": [10, 20, 30, 40, 50, np.nan, np.nan, np.nan], "kast": 1.0})
    assert pl.add_player_rolling_form(pm, 5)["adr_roll"].iloc[-1] == 30


# 2
def test_unnamed_map_feeds_form_and_rating_only():
    m = _maps([_row(1, 10, None, 13, 5, 2, 0), _row(1, 11, "Nuke", 13, 5, 2, 0)])
    assert len(m) == 2 and m["map_name"].isna().sum() == 1
    assert list(_played(m)["map_name"]) == ["Nuke"]
    assert len(pl.build_player_match_agg(m)) == 10
    from src.player_rating import map_results
    assert len(map_results(m)[1][0]) == 2


def test_scoreless_map_feeds_form_only():
    m = _maps([_row(1, 10, None, np.nan, np.nan, 1, 0, best_of=1)])
    from src.player_rating import map_results
    assert len(m) == 1 and m["team1_map_win"].isna().all() and map_results(m) == {} and not len(_played(m))
    assert len(pl.build_player_match_agg(m)) == 10


# 3
def test_drawn_series():
    def summary(rows):
        return eda.build_match_summary_table(eda.fix_series(pd.DataFrame(rows))).iloc[0]
    s = summary([_row(1, 10, "Nuke", 13, 5, 1, 1), _row(1, 11, "Mirage", 13, 5, 1, 1)])
    assert (s["score1_match"], s["score2_match"], s["team1_match_win"]) == (2, 0, 1)
    s = summary([_row(1, 10, "Nuke", 13, 5, 1, 1), _row(1, 11, "Mirage", 6, 13, 1, 1)])
    assert pd.isna(s["team1_match_win"])


def test_unknown_series_result_is_skipped():
    """Sonucu bilinmeyen maç form penceresinde yer kaplamaz, seriyi/Elo'yu değiştirmez."""
    n = 7
    ms = pd.DataFrame({"match_id": range(n), "datetime": pd.date_range("2026-01-01", periods=n), "tier": "t",
                       "team1_id": 1, "team2_id": 2, "team1": "A", "team2": "B",
                       "team1_match_win": [0, 1, 1, 1, 1, np.nan, 1]})
    full = pl.add_streak(pl.add_h2h(pl.add_team_form(pl.add_elo_ratings(pl.build_team_match_long(ms)), (5,))))
    a = full[full["team_name"] == "A"].sort_values("datetime").iloc[-1]
    assert a["form_last5"] == 0.8 and a["streak"] == 4 and a["h2h_win_rate"] == 0.8 and np.isfinite(a["elo"])


# 4
def test_scoreless_match_without_maps_is_not_rated():
    from src.player_rating import PlayerRatingConfig, match_games
    assert match_games(1, float("nan"), 0.0, 0.0, 1500, 1500, {}, PlayerRatingConfig()) == []


def test_copied_stat_block_is_dropped():
    m = _maps([_row(1, 10, "Nuke", 13, 5, stat=7), _row(1, 11, "Mirage", 13, 9, stat=7), _row(2, 12, "Nuke", 13, 5, stat=7)])
    adr = m.set_index("game_id")["team1_player1_adr"]
    assert adr[[10, 11]].isna().all() and pd.notna(adr[12]) and m["score1_game"].notna().all()


# 5
def test_duplicate_player_ids():
    g = eda.fix_player_ids(pd.DataFrame([_row(1, 10, "Nuke", 13, 5, p1=[1, 2, 3, 4, 2])]))
    assert pd.isna(g["team1_player5_id"][0]) and pd.isna(g["team1_player5_adr"][0]) and g["team1_player2_id"][0] == 2
    both = dict(p1=[1, 2, 3, 4, 5], p2=[5, 12, 13, 14, 15])
    g = eda.fix_player_ids(pd.DataFrame([_row(1, 10, "Nuke", 13, 5, day=0), _row(2, 11, "Nuke", 13, 5, day=3, **both),
                                         _row(3, 12, "Nuke", 13, 5, day=6)]))
    assert g["team1_player5_id"][1] == 5 and pd.isna(g["team2_player1_id"][1])     # önce ve sonra A'da
    g = eda.fix_player_ids(pd.DataFrame([_row(2, 11, "Nuke", 13, 5, **both)]))
    assert pd.isna(g["team1_player5_id"][0]) and pd.isna(g["team2_player1_id"][0])  # kanıt yok


# 6
def test_invalid_map_score():
    m = _maps([_row(1, 10, "Nuke", 0, 1, 0, 1), _row(2, 11, "Nuke", 1, 0, 2, 1)]).set_index("match_id")
    assert m.loc[1, "team1_map_win"] == 0 and pd.isna(m.loc[1, "score1_game"])      # seri skoru galibi doğruluyor
    assert pd.isna(m.loc[2, "team1_map_win"])                                      # kanıt yok -> etiketsiz


# 7
def test_best_of_from_series_score():
    f = lambda **k: eda.fix_series(pd.DataFrame([_row(1, 10, "Nuke", 13, 5, **k)]))["bestOf"][0]  # noqa: E731
    assert f(best_of=1) == 3 and f(best_of=np.nan) == 3 and f(best_of=5, m1=2, m2=3) == 5
    assert pd.isna(f(best_of=np.nan, m1=1, m2=0)) and f(best_of=1, m1=1, m2=0) == 1


# 8
def test_simultaneous_matches_do_not_see_each_other():
    d = pd.to_datetime(["2026-01-01", "2026-01-05", "2026-01-05", "2026-01-09"])
    ms = pd.DataFrame({"match_id": [1, 3, 2, 4], "datetime": d, "tier": "t", "team1_id": 1, "team2_id": 2,
                       "team1": "A", "team2": ["B", "C", "B", "B"], "team1_match_win": [0, 1, 1, 1]})
    def feats(x):
        t = pl.build_team_match_long(x)
        t = pl.add_streak(pl.add_rest_days(pl.add_elo_ratings(pl.add_h2h(pl.add_team_form(t, (5,))))))
        return t[t["team_name"] == "A"].set_index("match_id").sort_index()
    t = feats(ms)
    for c in ("form_last5", "elo", "streak", "rest_days"):
        assert t.loc[2, c] == t.loc[3, c], c
    assert t.loc[4, "form_last5"] == 2 / 3 and t.loc[4, "streak"] == 2
    pd.testing.assert_frame_equal(t, feats(ms.iloc[::-1].reset_index(drop=True)))   # satır sırası önemsiz
    r = pd.DataFrame({"match_id": [1, 2, 3], "datetime": d[:3], "team_name": "A",
                      "roster_set": [frozenset(A), frozenset(B), frozenset(A)]})
    assert list(pl.add_roster_overlap(r)["roster_overlap_prev"])[1:] == [0, 5]
    tm = pd.DataFrame({"match_id": [1, 2, 3], "datetime": d[:3], "map_name": "Nuke", "team_name": "A",
                       "opponent_name": ["B", "B", "C"], "map_win": [1, 1, 0]})
    e = pl.add_map_elo(pl.add_map_advantage(tm)).set_index("match_id")
    assert e.loc[2, "map_experience"] == e.loc[3, "map_experience"] == 1 and e.loc[2, "map_elo"] == e.loc[3, "map_elo"]


# 9
def test_form_fill_uses_only_the_past():
    df = pd.DataFrame({"datetime": pd.date_range("2026-01-01", periods=4), "team1_team_adr_form": [60, 70, np.nan, 99.0],
                       "team2_team_adr_form": [62, np.nan, 80, 99.0]})
    for s in ("team1", "team2"):
        df[f"{s}_team_kast_form"] = df[f"{s}_team_adr_form"]
        df[f"{s}_h2h_win_rate"] = 0.5
    out = pl.fill_missing_features(df, 0.5)
    assert out["team2_team_adr_form"][1] == 61 and out["team1_team_adr_form"][2] == 62


# 11
def test_map_pool_edges_and_stray_plays():
    days = pd.date_range("2026-01-01", "2026-04-30")
    rows = [(m, d) for m in "abcdef" for d in days]
    rows += [("old", d) for d in days[:60]] + [("old", days[75])] + [("new", d) for d in days[60:-1]]  # son gün oynanmadı
    df = pd.DataFrame(rows, columns=["map_name", "datetime"])
    runs = eda.reconstruct_map_pool_runs(df, 60)
    for day, seven in ((days[10], "old"), (days[65], "new"), (days[-1], "new")):
        assert eda.map_pool_on(runs, day) == sorted(list("abcdef") + [seven]), day


# gerçek veri
def test_processed_data():
    p = ROOT / "data" / "processed"
    maps, ms, lu = (pd.read_parquet(p / f"{n}.parquet") for n in ("maps_clean", "matches_summary", "match_lineups"))
    feats = pd.read_parquet(p / "features_engineered.parquet")
    played = _played(maps)
    assert maps["game_id"].is_unique and set(feats["game_id"]) == set(played["game_id"])
    rec = maps[maps["recovered"]]
    assert len(rec) > 400 and rec[[c for c in maps if c.endswith("_adr")]].isna().all(axis=None)
    assert not played.duplicated(["match_id", "map_name"]).loc[rec.index].any()
    assert ms["team1_match_win"].isna().sum() == 1
    assert (ms.loc[ms["score1_match"] == ms["score2_match"], "team1_match_win"].isna()).all()
    both = lu.groupby("match_id")["players"].agg(lambda s: len(set(s.iloc[0]) & set(s.iloc[1])))
    assert (both == 0).all()


TESTS = [v for k, v in list(globals().items()) if k.startswith("test_")]


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    logging.disable(logging.WARNING)
    failed = 0
    for t in TESTS:
        try:
            t()
            print(f"OK    {t.__name__}")
        except Exception as exc:  # noqa: BLE001
            failed += 1
            print(f"FAIL  {t.__name__}: {type(exc).__name__}: {str(exc)[:200]}")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
