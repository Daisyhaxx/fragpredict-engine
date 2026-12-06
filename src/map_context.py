"""
src/map_context.py
-------------------
Bir maç anında, iki takımın havuzdaki HER haritadaki durumu -- oynanmış olsun olmasın.

Kazanma modelinin harita feature'ları (map_elo, map_experience; Faz 3'ten önce map_win_rate de)
pipeline.py'de sadece OYNANAN haritalar için üretiliyor. map_win_rate veto modelinin girdisi
olarak burada hesaplanmaya devam ediyor. Harita tahmini (src/veto.py) ve seri tahmini ise
havuzdaki 7 haritanın hepsi için aynı bilgiye ihtiyaç duyuyor: "bu maçtan önce A takımının
Nuke'taki Elo'su neydi?". Bu modül o soruyu herhangi bir (takım, harita, zaman) için cevaplar.

SIZINTI KURALI: T anındaki bir sorgu, yalnızca datetime < T olan haritaları görür. Aynı
maçın haritaları aynı datetime'ı taşıdığı için maçın kendi sonucu asla dahil olmaz.

TUTARLILIK: map_elo / map_experience pipeline.py'deki fonksiyonların (build_team_map_match_agg,
add_map_advantage, add_map_elo) çıktısından türetilir; map_win_rate aynı satırlardan (galibiyet /
oynanan). Oynanan bir harita için buradaki değer, features_engineered.parquet'teki değerle aynıdır
(bkz. check_consistency). Canlı tahmin de aynı sınıfı kullanır (kazanma modelinin harita feature'ları
team_map_state ile, veto feature'ları build ile): sorgu zamanı maç zamanı, verilmezse verideki
son maçtan hemen sonrası.

Üretilen ham bağlam (harita başına, team1 ve team2 için ayrı):
    map_elo, map_win_rate (geçmiş yoksa 0.5), map_experience  -> kariyer boyu, pipeline ile aynı
    share_count, share_total                -> son SHARE_WINDOW_DAYS günde o haritayı kaç kez
                                               oynadı / toplam kaç harita oynadı
    global_share                            -> aynı pencerede tüm maçlarda haritanın payı
    h2h_meetings, h2h_map_played            -> son H2H_WINDOW_DAYS günde iki takımın karşılaşması
                                               ve bunların kaçında bu harita oynandı
    map_age_days                            -> harita, en son havuza girişinden bu yana kaç
                                               gündür oynanıyor (yeni haritaların payı düşük olur)
"""

from __future__ import annotations

import logging
from collections import defaultdict

import numpy as np
import pandas as pd

from src.pipeline import (
    ELO_INITIAL,
    ELO_K_FACTOR,
    add_map_advantage,
    add_map_elo,
    build_team_map_match_agg,
    labeled_maps,
)

logger = logging.getLogger("map_context")

SHARE_WINDOW_DAYS = 90
H2H_WINDOW_DAYS = 365
POOL_GAP_DAYS = 60  # eda_cleaning.CleaningConfig.pool_run_gap_days ile aynı: bu kadar oynanmayan harita havuz dışı sayılır
DEFAULT_WIN_RATE = 0.5  # pipeline.FeatureConfig.global_prior_win_rate ile aynı


class MapContext:
    """Geçmiş haritalardan bir kez kurulur; sonra istenen (team1, team2, zaman, havuz)
    sorgularına harita başına bağlam üretir."""

    def __init__(self, maps: pd.DataFrame):
        maps = labeled_maps(maps)
        maps["datetime"] = pd.to_datetime(maps["datetime"])
        self.map_names = sorted(maps["map_name"].unique())
        self._build_map_state(maps)
        self._build_share_tables(maps)
        self._build_h2h(maps)
        self._build_map_age(maps)

    # ------------------------------------------------------------------ #
    # Kariyer boyu harita durumu (pipeline.py ile aynı tanımlar)
    # ------------------------------------------------------------------ #
    def _build_map_state(self, maps: pd.DataFrame) -> None:
        """Her (takım, harita, maç) satırı için MAÇ SONRASI durum. T anındaki durum, T'den
        önceki son satırın maç sonrası durumudur -- pipeline'daki shift(1) mantığının aynısı."""
        tml = add_map_elo(add_map_advantage(build_team_map_match_agg(maps)))
        expected = 1.0 / (1.0 + 10 ** ((tml["opponent_map_elo"] - tml["map_elo"]) / 400.0))
        tml = tml.sort_values(["team_name", "map_name", "datetime", "match_id"])
        # Aynı anda iki maç: ikisinin güncellemesi de maç sonrası duruma dahil (pipeline._replay_elo)
        delta = ELO_K_FACTOR * (tml["map_win"] - expected)
        tml["post_map_elo"] = tml["map_elo"] + delta.groupby([tml["team_name"], tml["map_name"], tml["datetime"]]).transform("sum")
        grp = tml.groupby(["team_name", "map_name"])["map_win"]
        tml["post_n"] = grp.cumcount() + 1
        tml["post_wins"] = grp.cumsum()
        self._state = tml[["team_name", "map_name", "datetime", "post_map_elo", "post_n", "post_wins"]] \
            .sort_values("datetime", kind="stable").reset_index(drop=True)
        self.team_map_long = tml  # check_consistency için

    def _state_asof(self, keys: pd.DataFrame) -> pd.DataFrame:
        """keys: [row_id, team_name, map_name, datetime] -> map_elo, map_win_rate, map_experience."""
        q = keys.sort_values("datetime")
        merged = pd.merge_asof(q, self._state, on="datetime", by=["team_name", "map_name"],
                               allow_exact_matches=False, direction="backward")
        merged = merged.set_index("row_id").reindex(keys["row_id"])
        n = merged["post_n"].fillna(0.0)
        return pd.DataFrame({
            "map_elo": merged["post_map_elo"].fillna(ELO_INITIAL).to_numpy(),
            "map_win_rate": np.where(n > 0, merged["post_wins"] / n.where(n > 0, 1.0), DEFAULT_WIN_RATE),
            "map_experience": n.to_numpy(),
        }, index=keys.index)

    def team_map_state(self, team_names: list[str], map_names: list[str], when: pd.Timestamp) -> pd.DataFrame:
        """(takım, harita) çiftlerinin `when` anındaki durumu: map_elo, map_win_rate, map_experience
        -- pipeline.py'nin o anda oynanan bir maç için üreteceği değerler. Kazanma modelinin
        harita feature'ları (src/predict.py) buradan gelir."""
        keys = pd.DataFrame({"row_id": np.arange(len(team_names)), "team_name": list(team_names),
                             "map_name": list(map_names)})
        keys["datetime"] = pd.Timestamp(when)
        keys["datetime"] = keys["datetime"].astype(self._state["datetime"].dtype)
        return self._state_asof(keys).reset_index(drop=True)

    # ------------------------------------------------------------------ #
    # Son SHARE_WINDOW_DAYS gündeki oynama payları
    # ------------------------------------------------------------------ #
    def _build_share_tables(self, maps: pd.DataFrame) -> None:
        """Takım başına kümülatif oynama sayıları. Pencere [T - gün, T) sayısı iki as-of
        okumasının farkı. Aynı datetime'daki satırlar (bir maçın haritaları) tek adımda
        eklenir, yani bir maçın haritaları ya hepsi pencerede ya hiçbiri."""
        plays = pd.concat([
            maps[["datetime", "map_name", "team1"]].rename(columns={"team1": "team_name"}),
            maps[["datetime", "map_name", "team2"]].rename(columns={"team2": "team_name"}),
        ], ignore_index=True)
        onehot = pd.get_dummies(plays["map_name"]).reindex(columns=self.map_names, fill_value=False).astype(float)
        plays = pd.concat([plays[["datetime", "team_name"]], onehot], axis=1).sort_values(["team_name", "datetime"])

        team_cum = plays.groupby("team_name")[self.map_names].cumsum()
        team_cum[["datetime", "team_name"]] = plays[["datetime", "team_name"]]
        self._team_cum = team_cum.drop_duplicates(["team_name", "datetime"], keep="last").sort_values("datetime")

        glob = plays.sort_values("datetime")
        glob_cum = glob[self.map_names].cumsum()
        glob_cum["datetime"] = glob["datetime"].to_numpy()
        self._global_cum = glob_cum.drop_duplicates("datetime", keep="last").sort_values("datetime")

    def _cum_asof(self, table: pd.DataFrame, when: pd.Series, team: pd.Series | None) -> np.ndarray:
        q = pd.DataFrame({"datetime": when.to_numpy(), "_ord": np.arange(len(when))})
        by = None
        if team is not None:
            q["team_name"] = team.to_numpy()
            by = "team_name"
        merged = pd.merge_asof(q.sort_values("datetime"), table, on="datetime", by=by,
                               allow_exact_matches=False, direction="backward").sort_values("_ord")
        return merged[self.map_names].fillna(0.0).to_numpy()

    def _window_counts(self, when: pd.Series, team: pd.Series | None) -> np.ndarray:
        table = self._team_cum if team is not None else self._global_cum
        start = when - pd.Timedelta(days=SHARE_WINDOW_DAYS)
        return self._cum_asof(table, when, team) - self._cum_asof(table, start, team)

    # ------------------------------------------------------------------ #
    # H2H: iki takımın önceki karşılaşmalarında oynanan haritalar
    # ------------------------------------------------------------------ #
    def _build_h2h(self, maps: pd.DataFrame) -> None:
        meetings = maps.groupby("match_id").agg(
            datetime=("datetime", "first"), team1=("team1", "first"), team2=("team2", "first"),
            played=("map_name", lambda s: frozenset(s)))
        self._h2h: dict[frozenset, list[tuple[pd.Timestamp, frozenset]]] = defaultdict(list)
        for m in meetings.sort_values("datetime").itertuples():
            self._h2h[frozenset((m.team1, m.team2))].append((m.datetime, m.played))

    def _h2h_counts(self, team1: str, team2: str, when: pd.Timestamp) -> tuple[int, dict]:
        start = when - pd.Timedelta(days=H2H_WINDOW_DAYS)
        hits = [played for dt, played in self._h2h.get(frozenset((team1, team2)), []) if start <= dt < when]
        counts: dict[str, int] = defaultdict(int)
        for played in hits:
            for m in played:
                counts[m] += 1
        return len(hits), counts

    # ------------------------------------------------------------------ #
    # Haritanın havuzdaki yaşı
    # ------------------------------------------------------------------ #
    def _build_map_age(self, maps: pd.DataFrame) -> None:
        """Her harita için oynanma dönemlerinin başlangıçları (POOL_GAP_DAYS'ten uzun boşluk
        yeni dönem başlatır). T anındaki yaş: T'den önce başlamış son dönemin başlangıcından
        bu yana geçen gün -- sadece T'den önceki oynanışlarla belirlenir."""
        gap = pd.Timedelta(days=POOL_GAP_DAYS)
        self._run_starts: dict[str, list[pd.Timestamp]] = {}
        self._last_play: dict[str, np.ndarray] = {}
        for name, dates in maps.groupby("map_name")["datetime"]:
            d = np.sort(dates.to_numpy())
            starts = [d[0]] + [d[i] for i in range(1, len(d)) if d[i] - d[i - 1] > gap]
            self._run_starts[name] = np.array(starts)
            self._last_play[name] = d

    def _map_age_days(self, map_name: str, when: pd.Timestamp) -> float:
        plays = self._last_play.get(map_name)
        t = np.datetime64(when)
        if plays is None or plays[0] >= t:
            return 0.0
        last_before = plays[np.searchsorted(plays, t, side="left") - 1]
        if t - last_before > np.timedelta64(POOL_GAP_DAYS, "D"):
            return 0.0  # uzun süredir oynanmıyor: yeniden giriyorsa yeni sayılır
        starts = self._run_starts[map_name]
        start = starts[np.searchsorted(starts, t, side="left") - 1]
        return float((t - start) / np.timedelta64(1, "D"))

    # ------------------------------------------------------------------ #
    # Ana sorgu
    # ------------------------------------------------------------------ #
    def build(self, queries: pd.DataFrame) -> pd.DataFrame:
        """queries: [query_id, datetime, team1, team2, map_pool (liste)].

        Döner: her (query_id, map_name) için bir satır (havuz sırası korunur)."""
        q = queries.reset_index(drop=True).copy()
        q["datetime"] = pd.to_datetime(q["datetime"])

        counts = {}
        for side in ("team1", "team2"):
            counts[side] = self._window_counts(q["datetime"], q[side])
        glob = self._window_counts(q["datetime"], None)
        col = {m: i for i, m in enumerate(self.map_names)}

        rows = []
        for i, r in enumerate(q.itertuples(index=False)):
            meetings, h2h = self._h2h_counts(r.team1, r.team2, r.datetime)
            g_total = glob[i].sum()
            for map_name in r.map_pool:
                j = col.get(map_name)
                rows.append({
                    "query_id": r.query_id, "datetime": r.datetime, "team1": r.team1, "team2": r.team2,
                    "map_name": map_name,
                    "team1_share_count": counts["team1"][i, j] if j is not None else 0.0,
                    "team1_share_total": counts["team1"][i].sum(),
                    "team2_share_count": counts["team2"][i, j] if j is not None else 0.0,
                    "team2_share_total": counts["team2"][i].sum(),
                    "global_share": (glob[i, j] / g_total) if (j is not None and g_total > 0) else 0.0,
                    "h2h_meetings": meetings, "h2h_map_played": h2h.get(map_name, 0),
                    "map_age_days": self._map_age_days(map_name, r.datetime),
                })
        out = pd.DataFrame(rows)

        for side in ("team1", "team2"):
            keys = out[[side, "map_name", "datetime"]].rename(columns={side: "team_name"})
            keys.insert(0, "row_id", np.arange(len(keys)))
            state = self._state_asof(keys)
            for c in ("map_elo", "map_win_rate", "map_experience"):
                out[f"{side}_{c}"] = state[c].to_numpy()
        return out


def check_consistency(ctx: MapContext, features: pd.DataFrame, n: int = 3000, seed: int = 0) -> float:
    """Oynanan haritalarda MapContext ile features_engineered.parquet'in harita feature'ları
    aynı mı? En büyük mutlak farkı döner (0'a yakın olmalı). map_win_rate Faz 3'ten beri
    parquet'te yok (yalnız veto modelinin girdisi); tabloda olan kolonlar karşılaştırılır."""
    sample = features.sample(min(n, len(features)), random_state=seed)
    q = sample[["match_id", "datetime", "team1", "team2", "map_name"]].copy()
    q["query_id"] = np.arange(len(q))
    q["map_pool"] = q["map_name"].map(lambda m: [m])
    out = ctx.build(q).set_index("query_id").sort_index()
    worst = 0.0
    cols = [c for c in ("map_elo", "map_win_rate", "map_experience") if f"team1_{c}" in features.columns]
    for side in ("team1", "team2"):
        for c in cols:
            diff = np.abs(out[f"{side}_{c}"].to_numpy() - sample[f"{side}_{c}"].to_numpy())
            logger.info("%s_%s: en büyük fark %.6f", side, c, diff.max())
            worst = max(worst, float(diff.max()))
    return worst
