"""
src/predict.py
----------------
Eğitilmiş modeli (models/champion_model.pkl) ve metadata'yı yükleyip, HENÜZ
OYNANMAMIŞ bir maç için ("Team A vs Team B, X haritasında") tahmin üretir.

Zorluk: train.py'deki feature'lar geçmiş, tamamlanmış maçlardan hesaplanmıştı.
Burada ise elimizde henüz oynanmamış bir maç var — bu yüzden pipeline.py'deki
AYNI rolling/expanding mantığını, "bugüne kadarki TÜM geçmiş" üzerinden (shift
YAPMADAN, çünkü artık gerçekten geçmişte kalan veriden bahsediyoruz) yeniden
kullanıyoruz. Bu iki modülün feature tanımlarının birbirinden sapmaması hayati
önem taşıdığı için pipeline.py'deki üretim fonksiyonlarını DOĞRUDAN import
ediyoruz (kopyala-yapıştır yapmıyoruz).

Kullanım (CLI):
    python -m src.predict --team1 "Natus Vincere" --team2 "Vitality" --map Mirage --tier tier1 --bestof 3

Kullanım (Python içinden / API'den):
    from src.predict import Predictor
    predictor = Predictor()
    result = predictor.predict("Natus Vincere", "Vitality", map_name="Mirage", tier="tier1", best_of=3)

Harita belli değilken (veto modeli hangi haritaların geleceğini, harita modeli her haritayı
kimin kazanacağını tahmin eder, bkz. src/veto.py ve src/series.py):
    python -m src.predict --team1 "Natus Vincere" --team2 "Vitality" --bestof 3
    python -m src.predict --team1 "Natus Vincere" --team2 "Vitality" --bestof 3 --maps Mirage,Inferno,Nuke
    result = predictor.predict_series("Natus Vincere", "Vitality", best_of=3)
    result = predictor.predict_series("Natus Vincere", "Vitality", best_of=3, maps=["Mirage", "Inferno", "Nuke"])
--maps ile dizilim elle verilir: pick'ler, en sonda decider.
"""

from __future__ import annotations

import argparse
import json
import logging
from dataclasses import dataclass
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from src.map_context import MapContext
from src.pipeline import (
    ELO_INITIAL as ELO_INITIAL_FALLBACK,
    add_elo_ratings,
    add_h2h,
    add_map_advantage,
    add_map_elo,
    add_player_rolling_form,
    add_rest_days,
    add_roster_stability,
    add_streak,
    add_team_form,
    build_player_match_agg,
    build_team_map_match_agg,
    build_team_match_long,
    compute_current_map_elo,
    compute_current_team_state,
)
from src.series import series_for_lineup, series_from_maps
from src.symmetry import symmetric_proba
from src.veto import (N_PICKS, POOL_SIZE, VetoModel, build_feature_tensor, lineup_set_probs, mask_of,
                      most_likely_lineup)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("predict")


@dataclass
class PredictConfig:
    processed_dir: Path = Path("data/processed")
    models_dir: Path = Path("models")
    global_prior_win_rate: float = 0.5
    player_form_window: int = 5
    form_windows: tuple = (5, 10)
    # Aktif harita havuzu: verideki SON maç tarihinden geriye bu kadar gün içinde
    # en az active_pool_min_plays kez oynanmış haritalar.
    active_pool_window_days: int = 60
    active_pool_min_plays: int = 3
    # Arayüzün takım listesi: verideki son maçtan geriye bu kadar gün içinde en az bir maça
    # çıkmış takımlar. Tahmin yine verideki her takım için yapılabilir.
    active_team_window_days: int = 120


def compute_active_map_pool(maps: pd.DataFrame, window_days: int, min_plays: int) -> tuple[set, pd.Timestamp]:
    """Aktif harita havuzunu veriden çıkarır.

    CS2'de harita havuzu yılda birkaç kez değişiyor (ör. Cache'in havuza girmesi). Listeyi
    elle tutmak yerine: son `window_days` gün içinde en az `min_plays` kez oynanmış haritalar
    aktif sayılır. Havuzdan çıkan harita oynanmadığı için kendiliğinden düşer, yeni gelen
    kendiliğinden eklenir.

    Referans tarih BUGÜN değil verideki son maç -- veri birkaç hafta eskiyse havuz boş
    kalmasın diye. min_plays, pencerede tek seferlik görünen bir haritanın havuza
    girmesini engeller.
    """
    dt = pd.to_datetime(maps["datetime"])
    as_of = dt.max()
    recent = maps.loc[dt >= as_of - pd.Timedelta(days=window_days), "map_name"]
    counts = recent.value_counts()
    return set(counts[counts >= min_plays].index), as_of


def veto_pool(maps: pd.DataFrame, active: set, window_days: int) -> list[str]:
    """Veto modeli tam POOL_SIZE (7) harita bekliyor. Havuz değişiminden hemen sonra son 60
    gün hem çıkan hem giren haritayı içerebilir (8 harita); o durumda pencerede en çok
    oynanan 7'si alınır -- çıkan harita oynanmadıkça payı düşüyor."""
    if len(active) == POOL_SIZE:
        return sorted(active)
    dt = pd.to_datetime(maps["datetime"])
    recent = maps.loc[dt >= dt.max() - pd.Timedelta(days=window_days), "map_name"]
    counts = recent[recent.isin(active)].value_counts()
    chosen = sorted(counts.sort_values(ascending=False, kind="stable").index[:POOL_SIZE])
    logger.warning("Aktif havuzda %d harita var, veto için en çok oynanan %d tanesi alındı: %s",
                   len(active), POOL_SIZE, chosen)
    return chosen


class Predictor:
    """Modeli ve geçmiş veriyi bir kez yükler, sonrasında birden çok tahmin için
    tekrar tekrar kullanılabilir (API içinde tek bir instance ayakta tutulmalı —
    her istekte diskten yeniden yüklemek maliyetlidir)."""

    def __init__(self, cfg: PredictConfig | None = None):
        self.cfg = cfg or PredictConfig()
        self._load_model_and_metadata()
        self._load_and_build_snapshots()

    # ----------------------------------------------------------------- #
    def _load_model_and_metadata(self) -> None:
        model_path = self.cfg.models_dir / "champion_model.pkl"
        meta_path = self.cfg.models_dir / "model_metadata.json"

        if not model_path.exists() or not meta_path.exists():
            raise FileNotFoundError(
                f"Model veya metadata bulunamadı ({model_path}, {meta_path}). "
                "Önce 'python -m src.train' çalıştırıldığından emin ol."
            )

        logger.info("Model yükleniyor: %s", model_path)
        self.model = joblib.load(model_path)
        with open(meta_path, "r", encoding="utf-8") as f:
            self.metadata = json.load(f)

        self.feature_cols = self.metadata["feature_cols"]
        self.categorical_features = self.metadata["categorical_features"]
        logger.info("Model: %s | %s", self.metadata["champion_model_name"],
                    self.metadata.get("deployed_model",
                                      f"kalibrasyon: {self.metadata.get('calibration_strategy', 'raw')}"))

        # Veto modeli (seri tahmini için). Yoksa harita tahmini yine çalışır.
        veto_path = self.cfg.models_dir / "veto_model.json"
        self.veto_model = None
        if veto_path.exists():
            with open(veto_path, "r", encoding="utf-8") as f:
                self.veto_metadata = json.load(f)
            self.veto_model = VetoModel.from_dict(self.veto_metadata["model"])
            logger.info("Veto modeli yüklendi (%d maçla eğitildi).", self.veto_metadata["final_fit_matches"])
        else:
            logger.warning("%s yok -> seri tahmini devre dışı ('python -m src.veto' ile üretilir).", veto_path)

    # ----------------------------------------------------------------- #
    def _load_and_build_snapshots(self) -> None:
        """pipeline.py'deki üretim fonksiyonlarını yeniden kullanarak takım/oyuncu
        bazlı 'bugüne kadarki durum' tablolarını bir kez inşa eder ve bellekte tutar."""
        logger.info("Geçmiş veri okunuyor ve snapshot tabloları inşa ediliyor...")
        maps = pd.read_parquet(self.cfg.processed_dir / "maps_clean.parquet")
        matches = pd.read_parquet(self.cfg.processed_dir / "matches_summary.parquet")

        self.team_long = add_h2h(add_team_form(build_team_match_long(matches), self.cfg.form_windows))
        self.team_long = add_elo_ratings(self.team_long)
        self.team_long = add_rest_days(self.team_long)
        self.team_long = add_streak(self.team_long)
        self.current_state = compute_current_team_state(self.team_long).set_index("team_name")
        self.team_map_long = add_map_advantage(build_team_map_match_agg(maps))
        self.team_map_long = add_map_elo(self.team_map_long)
        self.current_map_elo = compute_current_map_elo(self.team_map_long).set_index(["team_name", "map_name"])

        player_match = build_player_match_agg(maps)
        self.player_match = add_player_rolling_form(player_match, self.cfg.player_form_window)

        # Her takımın en güncel kadrosunu tahmin etmek için: o takımın SON oynadığı
        # maçtaki oyuncu id'lerini referans alıyoruz.
        self.latest_roster = self._build_latest_roster(maps)
        self.current_roster_overlap = self._build_current_roster_overlap(maps)

        self.known_teams = set(self.team_long["team_name"].unique())
        self.known_maps = set(self.team_map_long["map_name"].unique())
        logger.info("%d benzersiz takım, %d benzersiz harita geçmişte bulundu.",
                    len(self.known_teams), len(self.known_maps))

        self.active_maps, self.map_pool_as_of = compute_active_map_pool(
            maps, self.cfg.active_pool_window_days, self.cfg.active_pool_min_plays)
        if not self.active_maps:
            logger.warning("Son %d günde yeterince oynanan harita yok -> aktif havuz yerine tüm haritalar kullanılacak.",
                           self.cfg.active_pool_window_days)
            self.active_maps = set(self.known_maps)
        logger.info("Aktif harita havuzu (%s itibarıyla, son %d gün): %s", self.map_pool_as_of.date(),
                    self.cfg.active_pool_window_days, sorted(self.active_maps))
        inactive = sorted(self.known_maps - self.active_maps)
        if inactive:
            logger.info("Havuz dışı (geçmişte var, artık oynanmıyor): %s", inactive)

        # Referans bugün değil verideki son maç (harita havuzuyla aynı): veri güncellenmezse
        # liste günler geçtikçe kendiliğinden boşalmasın.
        last_match = self.current_state["last_match_datetime"]
        cutoff = self.map_pool_as_of - pd.Timedelta(days=self.cfg.active_team_window_days)
        self.active_teams = set(last_match[last_match >= cutoff].index)
        logger.info("Aktif takım: %d / %d (son %d günde maça çıkanlar).", len(self.active_teams),
                    len(self.known_teams), self.cfg.active_team_window_days)

        # Seri tahmini için: havuzdaki her haritada takım durumu (veto feature'ları)
        self.map_context = MapContext(maps)
        self.veto_pool = veto_pool(maps, self.active_maps, self.cfg.active_pool_window_days)

    @staticmethod
    def _build_latest_roster(maps: pd.DataFrame) -> dict:
        """DİKKAT: aynı sebeple (bkz. _build_current_roster_overlap) önce iki
        perspektifi birleştirip datetime'a göre sıralamak gerekir."""
        frames = []
        for side in ("team1", "team2"):
            player_cols = [f"{side}_player{p}_id" for p in range(1, 6)]
            sub = maps[["datetime", side] + player_cols].rename(columns={side: "team_name"})
            sub.columns = ["datetime", "team_name"] + [f"p{p}" for p in range(1, 6)]
            frames.append(sub)
        combined = pd.concat(frames, ignore_index=True).sort_values("datetime")

        roster = {}
        player_cols = [f"p{p}" for p in range(1, 6)]
        for team_name, group in combined.groupby("team_name"):
            last_row = group.iloc[-1]
            roster[team_name] = [int(pid) for pid in last_row[player_cols].dropna().tolist()]
        return roster

    @staticmethod
    def _build_current_roster_overlap(maps: pd.DataFrame) -> dict:
        """Her takım için, EN SON iki maçındaki kadrolar arasındaki örtüşmeyi (0-5)
        hesaplar -- 'şu an kadro ne kadar yeni/oturmuş' sinyali. Henüz oynanmamış
        bir maç için bu, elimizdeki en iyi proxy: takımın son geçişi ne kadar
        istikrarlıydı.

        DİKKAT: bir takım kimi maçta 'team1', kimi maçta 'team2' tarafında olabilir --
        bu yüzden ÖNCE iki perspektifi BİRLEŞTİRİP datetime'a göre sıralamak gerekir,
        yoksa takımın sadece bir taraftaki maçları görülür ve sıralama yanlış çıkar.
        """
        frames = []
        for side in ("team1", "team2"):
            player_cols = [f"{side}_player{p}_id" for p in range(1, 6)]
            sub = maps[["datetime", side] + player_cols].rename(columns={side: "team_name"})
            sub.columns = ["datetime", "team_name"] + [f"p{p}" for p in range(1, 6)]
            frames.append(sub)
        combined = pd.concat(frames, ignore_index=True).sort_values("datetime")

        overlap = {}
        player_cols = [f"p{p}" for p in range(1, 6)]
        for team_name, group in combined.groupby("team_name"):
            rosters = [frozenset(r.dropna().tolist()) for _, r in group[player_cols].iterrows()]
            # aynı maçın tekrar eden satırlarını (birden fazla harita) ayıklamak için
            # sadece BİRBİRİNDEN FARKLI ardışık roster'ları tut
            unique_seq = []
            for r in rosters:
                if not unique_seq or unique_seq[-1] != r:
                    unique_seq.append(r)
            if len(unique_seq) >= 2:
                overlap[team_name] = len(unique_seq[-1] & unique_seq[-2])
        return overlap

    def _roster_stability_snapshot(self, team_name: str) -> float:
        return float(self.current_roster_overlap.get(team_name, 3.0))  # bkz. pipeline.py fillna değeriyle tutarlı

    # ----------------------------------------------------------------- #
    # Snapshot fonksiyonları -- "bugün itibarıyla bu takımın durumu ne?"
    # ----------------------------------------------------------------- #
    def _team_form_snapshot(self, team_name: str) -> dict:
        rows = self.team_long[self.team_long["team_name"] == team_name].sort_values("datetime")
        if rows.empty:
            logger.warning("'%s' geçmiş veride bulunamadı -> varsayılan (lig ortalaması) değerler kullanılacak.", team_name)
            return {f"form_last{w}": self.cfg.global_prior_win_rate for w in self.cfg.form_windows} | {
                "form_career": self.cfg.global_prior_win_rate
            }
        win = rows["match_win"]
        out = {f"form_last{w}": win.tail(w).mean() for w in self.cfg.form_windows}
        out["form_career"] = win.mean()
        return out

    def _h2h_snapshot(self, team_name: str, opponent_name: str) -> dict:
        rows = self.team_long[
            (self.team_long["team_name"] == team_name) & (self.team_long["opponent_name"] == opponent_name)
        ]
        if rows.empty:
            return {"h2h_win_rate": self.cfg.global_prior_win_rate, "h2h_matches_played": 0}
        return {"h2h_win_rate": rows["match_win"].mean(), "h2h_matches_played": float(len(rows))}

    def _map_snapshot(self, team_name: str, map_name: str) -> dict:
        rows = self.team_map_long[
            (self.team_map_long["team_name"] == team_name) & (self.team_map_long["map_name"] == map_name)
        ]
        key = (team_name, map_name)
        map_elo = float(self.current_map_elo.loc[key, "current_map_elo"]) if key in self.current_map_elo.index else ELO_INITIAL_FALLBACK

        if rows.empty:
            return {"map_win_rate": self.cfg.global_prior_win_rate, "map_experience": 0.0, "map_elo": map_elo}
        return {"map_win_rate": rows["map_win"].mean(), "map_experience": float(len(rows)), "map_elo": map_elo}

    def _firepower_snapshot(self, team_name: str) -> dict:
        player_ids = self.latest_roster.get(team_name, [])
        if not player_ids:
            logger.warning("'%s' için kadro bilgisi bulunamadı -> lig medyanı kullanılacak.", team_name)
            med = self.player_match[["adr_roll", "kast_roll", "kddiff_roll"]].median()
            return {
                "team_adr_form": med["adr_roll"], "team_kast_form": med["kast_roll"],
                "team_kddiff_form": med["kddiff_roll"], "roster_avg_experience": 0.0,
            }

        latest_stats = (
            self.player_match[self.player_match["player_id"].isin(player_ids)]
            .sort_values("datetime")
            .groupby("player_id")
            .tail(1)
        )
        if latest_stats.empty:
            med = self.player_match[["adr_roll", "kast_roll", "kddiff_roll"]].median()
            return {
                "team_adr_form": med["adr_roll"], "team_kast_form": med["kast_roll"],
                "team_kddiff_form": med["kddiff_roll"], "roster_avg_experience": 0.0,
            }

        return {
            "team_adr_form": latest_stats["adr_roll"].mean(),
            "team_kast_form": latest_stats["kast_roll"].mean(),
            "team_kddiff_form": latest_stats["kddiff_roll"].mean(),
            "roster_avg_experience": float(len(latest_stats)),
        }

    def _current_state_snapshot(self, team_name: str) -> dict:
        if team_name not in self.current_state.index:
            return {"elo": ELO_INITIAL_FALLBACK, "streak": 0.0, "rest_days": 60.0}
        row = self.current_state.loc[team_name]
        # Referans BUGÜN değil verideki son maç: veri statik, now() kullanılırsa günler
        # geçtikçe her takımın rest_days'i 60'a dayanır ve tahminler veri değişmeden kayar.
        rest_days = (self.map_pool_as_of - row["last_match_datetime"]).total_seconds() / 86400.0
        return {
            "elo": float(row["current_elo"]),
            "streak": float(row["current_streak"]),
            "rest_days": float(min(max(rest_days, 0.0), 60.0)),
        }

    # ----------------------------------------------------------------- #
    def _build_feature_row(self, team1: str, team2: str, map_name: str, tier: str, best_of: int) -> pd.DataFrame:
        t1_form = self._team_form_snapshot(team1)
        t2_form = self._team_form_snapshot(team2)
        h2h = self._h2h_snapshot(team1, team2)
        t1_map = self._map_snapshot(team1, map_name)
        t2_map = self._map_snapshot(team2, map_name)
        t1_fp = self._firepower_snapshot(team1)
        t2_fp = self._firepower_snapshot(team2)
        t1_state = self._current_state_snapshot(team1)
        t2_state = self._current_state_snapshot(team2)
        t1_roster_overlap = self._roster_stability_snapshot(team1)
        t2_roster_overlap = self._roster_stability_snapshot(team2)

        row = {
            "team1_form_last5": t1_form["form_last5"], "team1_form_last10": t1_form["form_last10"],
            "team1_form_career": t1_form["form_career"],
            "team2_form_last5": t2_form["form_last5"], "team2_form_last10": t2_form["form_last10"],
            "team2_form_career": t2_form["form_career"],
            "team1_h2h_win_rate": h2h["h2h_win_rate"], "team1_h2h_matches_played": h2h["h2h_matches_played"],
            "team1_map_win_rate": t1_map["map_win_rate"], "team1_map_experience": t1_map["map_experience"],
            "team2_map_win_rate": t2_map["map_win_rate"], "team2_map_experience": t2_map["map_experience"],
            "team1_map_elo": t1_map["map_elo"], "team2_map_elo": t2_map["map_elo"],
            "team1_team_adr_form": t1_fp["team_adr_form"], "team1_team_kast_form": t1_fp["team_kast_form"],
            "team1_team_kddiff_form": t1_fp["team_kddiff_form"],
            "team2_team_adr_form": t2_fp["team_adr_form"], "team2_team_kast_form": t2_fp["team_kast_form"],
            "team2_team_kddiff_form": t2_fp["team_kddiff_form"],
            "team1_roster_avg_experience": t1_fp["roster_avg_experience"],
            "team2_roster_avg_experience": t2_fp["roster_avg_experience"],
            "diff_form_last5": t1_form["form_last5"] - t2_form["form_last5"],
            "diff_form_last10": t1_form["form_last10"] - t2_form["form_last10"],
            "diff_form_career": t1_form["form_career"] - t2_form["form_career"],
            "diff_map_win_rate": t1_map["map_win_rate"] - t2_map["map_win_rate"],
            "diff_map_elo": t1_map["map_elo"] - t2_map["map_elo"],
            "diff_h2h_win_rate": h2h["h2h_win_rate"] - 0.5,
            "diff_team_adr_form": t1_fp["team_adr_form"] - t2_fp["team_adr_form"],
            "diff_team_kast_form": t1_fp["team_kast_form"] - t2_fp["team_kast_form"],
            "diff_team_kddiff_form": t1_fp["team_kddiff_form"] - t2_fp["team_kddiff_form"],
            "team1_elo": t1_state["elo"], "team2_elo": t2_state["elo"],
            "team1_rest_days": t1_state["rest_days"], "team2_rest_days": t2_state["rest_days"],
            "team1_streak": t1_state["streak"], "team2_streak": t2_state["streak"],
            "diff_elo": t1_state["elo"] - t2_state["elo"],
            "diff_rest_days": t1_state["rest_days"] - t2_state["rest_days"],
            "diff_streak": t1_state["streak"] - t2_state["streak"],
            "team1_roster_overlap_prev": t1_roster_overlap, "team2_roster_overlap_prev": t2_roster_overlap,
            "diff_roster_overlap_prev": t1_roster_overlap - t2_roster_overlap,
            "map_name": map_name, "tier": tier, "bestOf": str(best_of),
        }

        df = pd.DataFrame([row])[self.feature_cols]
        levels = self.metadata.get("category_levels", {})
        for c in self.categorical_features:
            if c in levels:  # eğitimdekiyle aynı kategori listesi (train.py build_category_levels)
                df[c] = pd.Categorical(df[c].astype(str), categories=levels[c])
            else:            # eski metadata (category_levels yok)
                df[c] = df[c].astype("category")
        return df

    # ----------------------------------------------------------------- #
    def predict(self, team1: str, team2: str, map_name: str, tier: str = "tier1", best_of: int = 3) -> dict:
        for name, label in ((team1, "team1"), (team2, "team2")):
            if name not in self.known_teams:
                logger.warning("'%s' (%s) geçmiş veride yok -> soğuk başlangıç (lig ortalaması) varsayımıyla tahmin edilecek.", name, label)
        if map_name not in self.active_maps:
            raise ValueError(
                f"'{map_name}' aktif harita havuzunda değil. Aktif haritalar: {', '.join(sorted(self.active_maps))}"
            )

        X = self._build_feature_row(team1, team2, map_name, tier, best_of)
        # İki sıranın ortalaması: "A vs B" ile "B vs A" birbirinin tam tümleyeni olur
        # (bkz. src/symmetry.py -- train.py de metrikleri aynı fonksiyonla ölçüyor).
        proba_team1 = float(symmetric_proba(self.model, X)[0])

        return {
            "team1": team1,
            "team2": team2,
            "map": map_name,
            "tier": tier,
            "best_of": best_of,
            "team1_win_probability": round(proba_team1, 4),
            "team2_win_probability": round(1 - proba_team1, 4),
            "predicted_winner": team1 if proba_team1 >= 0.5 else team2,
            "model": self.metadata["champion_model_name"],
        }

    # ----------------------------------------------------------------- #
    def predict_series(self, team1: str, team2: str, best_of: int = 3, tier: str = "tier1",
                       maps: list[str] | None = None) -> dict:
        """Harita belli değilken: hangi haritalar gelir, her haritayı kim kazanır, bu haritalarla
        seriyi kim alır?

        maps verilmezse dizilimi veto modeli seçer: en olası harita kümesi (sırasız; Bo3'te 2
        pick + decider) ve kümedeki en olası decider. maps verilirse (elle giriş) o haritalar
        kullanılır; sıra: pick'ler, en sonda decider (Bo1'de tek harita).

        Döner:
            lineup          dizilimdeki haritalar: rol (pick / decider), gelme olasılığı, team1'in
                            o haritayı kazanma olasılığı
            lineup_probability  bu harita kümesinin vetodan çıkma olasılığı (veto modeline göre)
            series          bu haritalar oynanırsa seri olasılığı ve skor dağılımı
            series_overall  dizilim belirsizliği dahil (tüm olası dizilimler üzerinden ortalama)
            maps            havuzdaki her harita (elle seçim listesi için)
        Takım sırası sonucu değiştirmez: iki model de sıradan bağımsız (bkz. src/series.py)."""
        if self.veto_model is None:
            raise RuntimeError("Veto modeli yüklü değil, seri tahmini yapılamıyor.")
        if best_of not in (1, 3, 5):
            raise ValueError("best_of yalnızca 1, 3 veya 5 olabilir.")
        n_maps = N_PICKS[best_of] + 1
        if maps is not None:
            maps = [m.strip() for m in maps]
            if len(maps) != n_maps:
                raise ValueError(f"Bo{best_of} için {n_maps} harita girilmeli (pick'ler, en sonda decider).")
            if len(set(maps)) != len(maps):
                raise ValueError("Aynı harita dizilimde iki kez olamaz.")
            outside = [m for m in maps if m not in self.active_maps]
            if outside:
                raise ValueError(f"Aktif harita havuzunda olmayan harita: {', '.join(outside)}. "
                                 f"Aktif haritalar: {', '.join(sorted(self.active_maps))}")
        for name, label in ((team1, "team1"), (team2, "team2")):
            if name not in self.known_teams:
                logger.warning("'%s' (%s) geçmiş veride yok -> soğuk başlangıç varsayımıyla tahmin edilecek.", name, label)

        pool = self.veto_pool
        # Referans BUGÜN değil verideki son maç (bkz. _current_state_snapshot): sorgu anı
        # son maçtan hemen sonrası -> geçmişin tamamı dahil.
        query = pd.DataFrame([{"query_id": 0, "datetime": self.map_pool_as_of + pd.Timedelta(seconds=1),
                               "team1": team1, "team2": team2, "map_pool": pool}])
        ctx_rows = self.map_context.build(query)
        X_veto, names = build_feature_tensor(ctx_rows, np.array([0]), self.veto_model.alpha)
        names = list(names[0])

        # Kazanma olasılıkları: havuz haritaları + (havuz 8 haritaysa) elle seçilen havuz dışı aktif harita
        extra = [m for m in (maps or []) if m not in names]
        all_maps = names + extra
        X_maps = pd.concat([self._build_feature_row(team1, team2, m, tier, best_of) for m in all_maps],
                           ignore_index=True)
        q_all = dict(zip(all_maps, symmetric_proba(self.model, X_maps).tolist()))
        q = np.array([[q_all[m] for m in names]])
        P = self.veto_model.perm_distribution(X_veto, best_of)
        s = series_from_maps(q, P, best_of)
        in_veto = dict(zip(names, s["map_in_veto"][0].tolist()))

        if maps is None:
            picks, decider, set_prob = most_likely_lineup(P[0], best_of)
            pick_maps = sorted((names[j] for j in picks), key=lambda m: -in_veto[m])
            lineup_maps, source = pick_maps + [names[decider]], "model"
        else:
            lineup_maps, source = maps, "manual"
            set_prob = None
            if not extra:
                set_prob = float(lineup_set_probs(P, best_of)[0, mask_of(names.index(m) for m in maps)])

        given = series_for_lineup(np.array([[q_all[m] for m in lineup_maps]]), best_of)
        lineup = [{"map": m,
                   "role": "decider" if i == n_maps - 1 else "pick",
                   "in_veto_probability": round(in_veto[m], 4) if m in in_veto else None,
                   "team1_win_probability": round(q_all[m], 4)}
                  for i, m in enumerate(lineup_maps)]
        pool_maps = sorted(
            ({"map": m,
              "played_probability": round(float(s["map_played"][0, j]), 4),
              "in_veto_probability": round(in_veto[m], 4),
              "team1_win_probability": round(q_all[m], 4)}
             for j, m in enumerate(names)),
            key=lambda d: -d["in_veto_probability"])
        return {
            "team1": team1,
            "team2": team2,
            "best_of": best_of,
            "lineup_source": source,
            "lineup": lineup,
            "lineup_probability": None if set_prob is None else round(set_prob, 4),
            "series": self._series_summary(team1, team2, given),
            "series_overall": self._series_summary(team1, team2, s),
            "maps": pool_maps,
            "model": f"{self.metadata['champion_model_name']} + veto",
        }

    @staticmethod
    def _series_summary(team1: str, team2: str, s: dict) -> dict:
        p1 = float(s["team1_win"][0])
        return {
            "team1_win_probability": round(p1, 4),
            "team2_win_probability": round(1 - p1, 4),
            "predicted_winner": team1 if p1 >= 0.5 else team2,
            "score_probabilities": [{"score": f"{w}-{l}", "probability": round(float(v[0]), 4)}
                                    for (w, l), v in sorted(s["scores"].items(), key=lambda kv: (-kv[0][0], kv[0][1]))],
        }


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="CS2 maç/harita tahmini üretir.")
    parser.add_argument("--team1", required=True)
    parser.add_argument("--team2", required=True)
    parser.add_argument("--map", dest="map_name", default=None,
                        help="Tek harita tahmini. Verilmezse dizilim + seri tahmini yapılır.")
    parser.add_argument("--maps", default=None,
                        help="Dizilimi elle ver, virgülle: pick'ler, en sonda decider (ör. Mirage,Inferno,Nuke)")
    parser.add_argument("--tier", default="tier1")
    parser.add_argument("--bestof", type=int, default=3)
    parser.add_argument("--processed-dir", type=Path, default=Path("data/processed"))
    parser.add_argument("--models-dir", type=Path, default=Path("models"))
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = PredictConfig(processed_dir=args.processed_dir, models_dir=args.models_dir)
    predictor = Predictor(cfg)
    if args.map_name is None:
        lineup = [m for m in args.maps.split(",") if m.strip()] if args.maps else None
        try:
            r = predictor.predict_series(args.team1, args.team2, args.bestof, args.tier, maps=lineup)
        except (ValueError, RuntimeError) as exc:
            print(f"\nHATA: {exc}\n")
            return
        pct = lambda p: "-" if p is None else f"%{p * 100:.0f}"  # noqa: E731
        print("\n" + "=" * 62)
        print(f"  {r['team1']}  vs  {r['team2']}   (Bo{r['best_of']})")
        print("=" * 62)
        what = "Model dizilimi" if r["lineup_source"] == "model" else "Elle girilen dizilim"
        print(f"  {what} -- bu haritaların birlikte gelme olasılığı: {pct(r['lineup_probability'])}")
        print(f"  {'':10}{'Harita':<12}{'gelme':>7}   {r['team1']} kazanır")
        for m in r["lineup"]:
            role = "decider" if m["role"] == "decider" else "pick"
            print(f"  {role:<10}{m['map']:<12}{pct(m['in_veto_probability']):>7}   {pct(m['team1_win_probability']):>5}")
        for key, title in (("series", "Bu haritalarla seri"), ("series_overall", "Dizilim belirsizliği dahil")):
            s = r[key]
            print(f"  {title}: {r['team1']} %{s['team1_win_probability'] * 100:.1f} | "
                  f"{r['team2']} %{s['team2_win_probability'] * 100:.1f}   ("
                  + "  ".join(f"{x['score']} %{x['probability'] * 100:.0f}" for x in s["score_probabilities"]) + ")")
        print("=" * 62 + "\n")
        return
    try:
        result = predictor.predict(args.team1, args.team2, args.map_name, args.tier, args.bestof)
    except ValueError as exc:
        print(f"\nHATA: {exc}\n")
        return

    print("\n" + "=" * 50)
    print(f"  {result['team1']}  vs  {result['team2']}   ({result['map']})")
    print("=" * 50)
    print(f"  {result['team1']}: %{result['team1_win_probability'] * 100:.1f}")
    print(f"  {result['team2']}: %{result['team2_win_probability'] * 100:.1f}")
    print(f"  Tahmin edilen kazanan: {result['predicted_winner']}")
    print("=" * 50 + "\n")


if __name__ == "__main__":
    main()