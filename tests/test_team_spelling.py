"""
tests/test_team_spelling.py
----------------------------
Takım adı yazım farkları (src/eda_cleaning.unify_team_spellings) ve eski yazımın güncel ada çözülmesi.

    python tests/test_team_spelling.py          # pytest gerekmez
    python -m pytest tests/test_team_spelling.py -q

Kurallar: Supabase'e asla yazılmaz (SUPABASE_URL / SUPABASE_KEY boş; .env okunsa bile boş değerler
öncelikli -- load_dotenv var olan değişkeni ezmez).
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)
os.environ["SUPABASE_URL"] = ""
os.environ["SUPABASE_KEY"] = ""

import pandas as pd  # noqa: E402

from src import eda_cleaning as eda  # noqa: E402
from src.team_identity import find_successions  # noqa: E402

CORE, OTHER = [1, 2, 3, 4, 5], [11, 12, 13, 14, 15]
_CACHE: dict = {}


# --------------------------------------------------------------------------- #
# Yapay ham veri
# --------------------------------------------------------------------------- #
def _games(rows):
    """rows: (gün, takım, oyuncular[, rakip[, rakip oyuncuları]]) -- her satır bir maç."""
    out = []
    for i, (day, team, players, *opp) in enumerate(rows, start=1):
        r = {"match_id": i, "datetime": str(pd.Timestamp("2026-01-01") + pd.Timedelta(days=day)),
             "team1": team, "team2": opp[0] if opp else f"X{i}"}
        for s, ps in (("team1", players), ("team2", opp[1] if len(opp) > 1 else [])):
            for p in range(5):
                r[f"{s}_player{p + 1}_id"] = float(ps[p]) if p < len(ps) else float("nan")
        out.append(r)
    return pd.DataFrame(out)


def _names(rows):
    return list(eda.unify_team_spellings(_games(rows))["team1"])


def test_same_roster_is_unified_to_latest_spelling():
    assert _names([(0, "BetBoom Team", CORE), (5, "BETBOOM TEAM", CORE)]) == ["BETBOOM TEAM"] * 2
    assert _names([(5, "Ab  C", CORE), (0, "AB C", CORE), (2, "abc", CORE)]) == ["Ab  C"] * 3   # satır sırası önemsiz
    # iki oyuncu değişmiş (çekirdek 3), kadrosu bilinmeyen maç arada
    assert _names([(0, "Aa", CORE), (3, "AA", []), (5, "AA", [3, 4, 5, 6, 7])]) == ["AA"] * 3
    # yazımlar dönüşümlü kullanılmış (Magic / magic gibi)
    assert _names([(0, "Aa", CORE), (3, "aa", CORE), (5, "Aa", CORE), (8, "aa", CORE)]) == ["aa"] * 4
    # team2 tarafı da
    g = eda.unify_team_spellings(_games([(0, "Z", OTHER, "Aa", CORE), (5, "AA", CORE)]))
    assert g["team2"][0] == "AA" and g["team2_raw"][0] == "Aa" and g["team1_raw"][0] == "Z"


def test_different_teams_are_not_unified():
    def kept(rows):
        out = eda.unify_team_spellings(_games(rows))
        return list(out["team1"]) == [r[1] for r in rows]
    assert kept([(0, "Aa", CORE), (5, "AA", OTHER)])                     # farklı kadro
    assert kept([(0, "Aa", CORE), (5, "AA", [1, 2, 13, 14, 15])])        # 2 ortak oyuncu
    assert kept([(0, "Aa", CORE), (5, "AA", [])])                        # kanıt yok (kadro bilinmiyor)
    assert kept([(0, "Aa", CORE), (3, "Aa", CORE, "AA", CORE), (5, "AA", CORE)])   # birbirine karşı
    assert kept([(0, "Aa", CORE), (5, "AA", CORE), (5, "Aa", CORE)])     # aynı anda iki ayrı maç
    assert kept([(0, "Aa", CORE), (5, "AA", CORE), (9, "Aa", OTHER)])    # geçişlerden biri çelişiyor
    assert kept([(0, "Aa", CORE), (5, "Ab", CORE)])                      # yazım farkı değil, başka ad


def test_refusal_is_logged():
    import logging
    seen = []
    h = logging.Handler()
    h.emit = lambda r: seen.append((r.levelno, r.getMessage()))
    eda.logger.addHandler(h)
    try:
        eda.unify_team_spellings(_games([(0, "Aa", CORE), (5, "AA", OTHER)]))
    finally:
        eda.logger.removeHandler(h)
    assert any(lv == logging.WARNING and "Aa" in m and "AA" in m for lv, m in seen), seen


def test_old_spelling_resolves():
    g = eda.unify_team_spellings(_games([(0, "Aa", CORE), (5, "AA", CORE), (9, "AA", CORE)]))
    g["datetime"] = pd.to_datetime(g["datetime"])
    r = find_successions(g, {}).resolve("Aa")
    assert r.resolved == "AA" and r.changed and "Aa" in r.reason()
    assert str(r.last_match.date()) == "2026-01-01" and str(r.chain[0].new_first_core_match.date()) == "2026-01-06"


# --------------------------------------------------------------------------- #
# İşlenmiş gerçek veri
# --------------------------------------------------------------------------- #
def test_processed_tables_are_consistent():
    P = ROOT / "data" / "processed"
    m = pd.read_parquet(P / "matches_summary.parquet").set_index("match_id")
    for old in ("BetBoom Team", "Magic"):
        for f, cols in (("matches_summary", ("team1", "team2")), ("maps_clean", ("team1", "team2")),
                        ("match_veto", ("team1", "team2")), ("features_engineered", ("team1", "team2")),
                        ("match_lineups", ("team",))):
            df = pd.read_parquet(P / f"{f}.parquet", columns=list(cols))
            assert not (df == old).any().any(), (f, old)
    maps = pd.read_parquet(P / "maps_clean.parquet", columns=["match_id", "team1", "team2"])
    names = [{a, b} for a, b in zip(m.loc[maps["match_id"], "team1"], m.loc[maps["match_id"], "team2"])]
    assert sum({a, b} != n for a, b, n in zip(maps["team1"], maps["team2"], names)) == 0


# --------------------------------------------------------------------------- #
# API (TestClient; Supabase kapalı)
# --------------------------------------------------------------------------- #
def _client():
    if "client" not in _CACHE:
        from fastapi.testclient import TestClient

        from api import main as api_main
        c = TestClient(api_main.app)
        c.__enter__()                         # lifespan: Predictor bir kez yüklenir
        assert api_main.state["supabase"] is None, "testte Supabase bağlantısı olmamalı"
        _CACHE["client"], _CACHE["api"] = c, api_main
    return _CACHE["client"]


def test_api_old_spelling():
    c = _client()
    def series(t1, t2):
        r = c.post("/api/v1/predict-series", json={"team1": t1, "team2": t2, "best_of": 3})
        assert r.status_code == 200, r.text
        return r.json()
    old, new = series("BetBoom Team", "Team Vitality"), series("BETBOOM TEAM", "Team Vitality")
    assert old["team1"] == new["team1"] == "BETBOOM TEAM"
    for k in ("series", "series_overall", "lineup", "maps"):
        assert old[k] == new[k], k
    assert new["resolved_teams"] == []
    assert old["resolved_teams"] == [{"side": "team1", "requested": "BetBoom Team", "resolved": "BETBOOM TEAM",
                                      "chain": ["BetBoom Team", "BETBOOM TEAM"], "requested_last_match": "2026-02-28",
                                      "resolved_since": "2026-03-25"}]
    r = c.post("/api/v1/predict-series", json={"team1": "BetBoom Team", "team2": "BETBOOM TEAM", "best_of": 3})
    assert r.status_code == 400 and "BETBOOM TEAM" in r.json()["detail"]
    assert c.post("/api/v1/predict-series", json={"team1": "yok", "team2": "BIG", "best_of": 3}).status_code == 400
    j = c.get("/api/v1/teams").json()
    assert "BETBOOM TEAM" in j["teams"] and "BetBoom Team" not in j["teams"]
    assert j["redirects"]["BetBoom Team"] == "BETBOOM TEAM"


def test_panel_contract():
    """Panelin kullandıkları: known_teams (tahmin edilebilen adlar), active_teams, identity.redirects(), team_status."""
    _client()
    p = _CACHE["api"].state["predictor"]
    assert "BETBOOM TEAM" in p.known_teams & p.active_teams and "BetBoom Team" not in p.known_teams
    assert p.identity.redirects()["BetBoom Team"] == "BETBOOM TEAM"
    assert all(p.team_status(t)["known"] for t in p.known_teams)
    assert set(p.identity.redirects().values()) <= p.known_teams


if __name__ == "__main__":
    tests = [v for k, v in dict(globals()).items() if k.startswith("test_")]
    failed = 0
    for t in tests:
        try:
            t()
            print(f"OK    {t.__name__}")
        except (AssertionError, AttributeError, KeyError) as e:
            failed += 1
            print(f"FAIL  {t.__name__}: {type(e).__name__} {e}")
    print(f"{len(tests) - failed}/{len(tests)} geçti")
    if "client" in _CACHE:
        _CACHE["client"].__exit__(None, None, None)
    sys.exit(1 if failed else 0)
