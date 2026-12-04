"""
tests/test_team_identity.py
----------------------------
Takım kimliği devri (src/team_identity.py) ve API'de ad çözümleme.

    python tests/test_team_identity.py          # pytest gerekmez
    python -m pytest tests/test_team_identity.py -q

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

from src.team_identity import SuccessionConfig, find_successions  # noqa: E402

_CACHE: dict = {}


# --------------------------------------------------------------------------- #
# Yapay veri: kuralın her koşulu
# --------------------------------------------------------------------------- #
def _synthetic(rows):
    """rows: (gün, takım, [oyuncular]) -- her satır rakibi 'X<n>' (kadrosuz) olan bir maç."""
    t0 = pd.Timestamp("2026-01-01")
    matches, lineups = [], {}
    for i, (day, team, players) in enumerate(rows, start=1):
        matches.append({"match_id": i, "datetime": t0 + pd.Timedelta(days=day), "team1": team, "team2": f"X{i}"})
        if players:
            lineups[(i, team)] = tuple(players)
    return pd.DataFrame(matches), lineups


def _run(rows, **cfg):
    m, lu = _synthetic(rows)
    return find_successions(m, lu, SuccessionConfig(**cfg))


CORE = [1, 2, 3, 4, 5]


def _tenure(team, players, start, n=6, step=5):
    return [(start + k * step, team, players) for k in range(n)]


def test_simple_rename_and_chain():
    rows = (_tenure("A", CORE, 0) + _tenure("B", CORE, 40) + _tenure("C", [1, 2, 3, 9, 10], 90))
    ti = _run(rows)
    r = ti.resolve("A")
    assert r.resolved == "C" and [s.new for s in r.chain] == ["B", "C"], r
    assert ti.resolve("B").resolved == "C"
    assert not ti.resolve("C").changed and ti.resolve("C").resolved == "C"
    assert not ti.resolve("yok").changed


def test_old_name_still_playing_is_not_ceded():
    # çekirdek bölündü: 3 oyuncu B'ye geçti ama A başka kadroyla oynamaya devam ediyor
    rows = _tenure("A", CORE, 0) + _tenure("B", [1, 2, 3, 7, 8], 40) + _tenure("A", [4, 5, 11, 12, 13], 45)
    assert not _run(rows).successions


def test_return_to_parent_team_is_not_succession():
    # milli takım / ödünç: oyuncular önce B'de, kısa süre A'da, sonra yine B'de
    rows = _tenure("B", CORE, 0) + _tenure("A", CORE, 40, n=6, step=4) + _tenure("B", CORE, 80)
    assert "A" not in _run(rows).successions


def test_temporary_names():
    # eski ad 2 günlük (milli takım elemesi gibi)
    rows = _tenure("A", CORE, 0, n=4, step=0.5) + _tenure("B", CORE, 20)
    assert "A" not in _run(rows).successions
    # halef 2 günlük bir mix
    rows = _tenure("A", CORE, 0) + _tenure("B", CORE, 40, n=4, step=0.5)
    assert "A" not in _run(rows).successions


def test_gap_and_min_matches():
    assert "A" not in _run(_tenure("A", CORE, 0) + _tenure("B", CORE, 25 + 181)).successions   # ara > 180 gün
    assert "A" in _run(_tenure("A", CORE, 0) + _tenure("B", CORE, 25 + 179)).successions
    assert "A" not in _run(_tenure("A", CORE, 0) + _tenure("B", CORE, 40, n=2, step=20)).successions  # 2 maç


def test_successor_must_be_players_main_team():
    # 3 oyuncu B'de de oynuyor ama maçlarının çoğu C'de (B yan proje)
    rows = (_tenure("A", CORE, 0) + _tenure("B", [1, 2, 3, 20, 21], 40, n=3, step=10)
            + [(41 + k, "C", [1, 2, 3, 30, 31]) for k in range(20)])
    ti = _run(rows)
    assert ti.resolve("A").resolved != "B"


# --------------------------------------------------------------------------- #
# Gerçek veri
# --------------------------------------------------------------------------- #
def _identity():
    if "ti" not in _CACHE:
        from src.player_rating import load_match_lineups
        m = pd.read_parquet("data/processed/matches_summary.parquet")
        _CACHE["ti"] = find_successions(m, load_match_lineups("data/processed/match_lineups.parquet"))
    return _CACHE["ti"]


def test_real_data_known_cases():
    ti = _identity()
    assert ti.resolve("1win Team").resolved == "1w Team"
    assert ti.resolve("TDK").resolved == "1w Team"
    for name in ("1w Team", "G2 Esports", "Team Vitality", "Natus Vincere", "BETBOOM TEAM"):
        assert not ti.resolve(name).changed, name
    # milli takımlar (Esports Nations Cup, birkaç günlük) kulübe devredilmez
    for name in ("Финляндия", "Дания", "Польша", "Украина", "Монголия"):
        assert not ti.resolve(name).changed, name


def test_deterministic():
    from src.player_rating import load_match_lineups
    m = pd.read_parquet("data/processed/matches_summary.parquet")
    lu = load_match_lineups("data/processed/match_lineups.parquet")
    a = find_successions(m.sample(frac=1.0, random_state=1), lu).redirects()
    assert a == _identity().redirects()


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


def _series(t1, t2, bo=3, maps=None):
    r = _client().post("/api/v1/predict-series", json={"team1": t1, "team2": t2, "best_of": bo, "maps": maps})
    assert r.status_code == 200, r.text
    return r.json()


def test_api_resolves_ceded_name():
    r = _series("1win Team", "G2 Esports")
    assert r["team1"] == "1w Team" and r["team2"] == "G2 Esports"
    assert r["resolved_teams"] == [{"side": "team1", "requested": "1win Team", "resolved": "1w Team",
                                    "chain": ["1win Team", "1w Team"], "requested_last_match": "2026-03-09",
                                    "resolved_since": "2026-04-02"}]
    assert r["inactive_teams"] == []
    direct = _series("1w Team", "G2 Esports")
    assert direct["resolved_teams"] == []
    for k in ("series", "series_overall", "lineup", "maps"):
        assert r[k] == direct[k], k
    m = _client().post("/api/v1/predict", json={"team1": "G2 Esports", "team2": "1win Team", "map": r["lineup"][0]["map"]})
    assert m.status_code == 200 and m.json()["team2"] == "1w Team" and m.json()["resolved_teams"][0]["side"] == "team2"


def test_api_unchanged_without_successor():
    """Halefi olmayan adlarda API yanıtı, Predictor'ın doğrudan çıktısıyla birebir aynı (ek alanlar boş)."""
    _client()
    pred = _CACHE["api"].state["predictor"]
    for t1, t2, bo in (("Team Vitality", "Natus Vincere", 3), ("G2 Esports", "1w Team", 1), ("MOUZ", "FaZe Clan", 5)):
        r = _series(t1, t2, bo)
        d = pred.predict_series(t1, t2, best_of=bo)
        assert r["resolved_teams"] == [] and r["inactive_teams"] == []
        for k, v in d.items():
            assert r[k] == v, (t1, t2, k)


def test_api_symmetry_with_resolution():
    for t1, t2 in (("1win Team", "G2 Esports"), ("TDK", "Team Falcons"), ("1win Team", "Natus Vincere")):
        a, b = _series(t1, t2), _series(t2, t1)
        for k in ("series", "series_overall"):
            s = a[k]["team1_win_probability"] + b[k]["team1_win_probability"]
            assert abs(s - 1) <= 1e-4, (t1, t2, k, s)
        for ma, mb in zip(sorted(a["maps"], key=lambda x: x["map"]), sorted(b["maps"], key=lambda x: x["map"])):
            assert abs(ma["team1_win_probability"] + mb["team1_win_probability"] - 1) <= 1e-4


def test_api_same_team_after_resolution():
    r = _client().post("/api/v1/predict-series", json={"team1": "TDK", "team2": "1w Team", "best_of": 3})
    assert r.status_code == 400 and "1w Team" in r.json()["detail"]
    r = _client().post("/api/v1/predict-series", json={"team1": "1win Team", "team2": "TDK", "best_of": 3})
    assert r.status_code == 400


def test_api_inactive_warning():
    # halefi olmayan, uzun süredir oynamayan takım: tahmin yapılır, uyarı döner
    _client()
    pred = _CACHE["api"].state["predictor"]
    old = next(t for t in sorted(pred.known_teams - pred.active_teams)
               if not pred.resolve_team(t).changed and pred.latest_roster.get(t))
    r = _series(old, "Team Vitality")
    assert r["inactive_teams"] == [{"side": "team1", "team": old,
                                    "last_match": str(pred.team_last_match[old].date())}]
    assert r["resolved_teams"] == []


def test_api_team_list():
    j = _client().get("/api/v1/teams").json()
    assert "TDK" not in j["teams"] and "1w Team" in j["teams"]
    assert j["redirects"]["TDK"] == "1w Team" and j["redirects"]["1win Team"] == "1w Team"
    assert j["count"] == len(j["teams"])
    assert not set(j["teams"]) & set(j["redirects"])


if __name__ == "__main__":
    tests = [v for k, v in dict(globals()).items() if k.startswith("test_")]
    failed = 0
    for t in tests:
        try:
            t()
            print(f"OK    {t.__name__}")
        except AssertionError as e:
            failed += 1
            print(f"FAIL  {t.__name__}: {e}")
    print(f"{len(tests) - failed}/{len(tests)} geçti")
    if "client" in _CACHE:
        _CACHE["client"].__exit__(None, None, None)
    sys.exit(1 if failed else 0)
