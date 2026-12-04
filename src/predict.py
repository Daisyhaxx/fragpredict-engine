"""
src/predict.py
----------------
Eğitilmiş modeli (models/champion_model.pkl) ve metadata'yı yükleyip, HENÜZ
OYNANMAMIŞ bir maç için ("Team A vs Team B, X haritasında") tahmin üretir.

Zorluk: eğitimdeki feature'lar pipeline.py'de, her maç için SADECE o maçtan önceki maçlarla
hesaplanıyor. Tahmin edilen maçın feature'ları da tam olarak pipeline'ın o maç için
üreteceği değerler olmalı -- yoksa model eğitimde görmediği bir dağılımla beslenir.

Yöntem: henüz oynanmamış maç, takımın (ve oyuncularının, kadrosunun, H2H geçmişinin) sonuna
sonucu boş bir "bekleyen maç" satırı olarak eklenir ve pipeline.py'nin AYNI fonksiyonları
(add_team_form, add_rest_days, add_streak, add_h2h, add_player_rolling_form,
aggregate_team_firepower, add_roster_overlap, fill_missing_features, add_diff_features)
çalıştırılır; modele bekleyen satırın değerleri gider. Fonksiyonlar import ediliyor,
kopyalanmıyor. Oyuncu puanı (diff_pg) pipeline'ın kullandığı AYNI motordan
(src/player_rating.py): motor geçmişi bir kez oynatır, her oyuncunun T'den önceki son durumunu
okur (RD'nin hareketsizlikle büyümesi T'ye göre) ve takım gücünü pipeline'ınkiyle aynı
fonksiyonla hesaplar. Harita durumu src/map_context.py.

Bekleyen maçın iki girdisi:
    zaman  -> match_datetime; verilmezse verideki son maçtan 1 sn sonrası (rest_days buna göre:
              takımın önceki maçından o ana kadar geçen gün, en fazla 60 -- eğitimle aynı tanım)
    kadro  -> rosters; verilmezse takımın T'den önceki, en az 4 oyuncusu bilinen son kadrosu
              (maçın harita satırından ya da ham is_total satırından; deneydeki servis kuralı).
              Böyle bir kadro yoksa oyuncu puanı yerine takım adı Elo'su, diğer kadro
              özellikleri için takımın harita satırlı son maçındaki kadro kullanılır.
Geçmiş: datetime < maç zamanı. Eğitim tablosuyla birebir aynı olduğu
tests/test_train_serve_parity.py ile test ediliyor.

Takım adı: predict / predict_series adı olduğu gibi kullanır. Artık kullanılmayan (kadrosunun
çekirdeği başka adla oynayan) bir ad için güncel adı resolve_team verir (src/team_identity.py);
API ve panel tahminden önce çağırır.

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
    PERF_STATS,
    add_diff_features,
    add_h2h,
    add_player_rolling_form,
    add_rest_days,
    add_roster_overlap,
    add_streak,
    add_team_form,
    aggregate_team_firepower,
    build_player_match_agg,
    build_team_match_long,
    build_team_roster_long,
    fill_missing_features,
)
from src.player_rating import PlayerRatingEngine, load_match_lineups
from src.series import MAP_STATE_COLS, series_for_lineup, series_from_maps, series_sigma
from src.symmetry import symmetric_proba
from src.team_identity import Resolution, find_successions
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
    form_windows: tuple = (5,)
    # Aktif harita havuzu: verideki SON maç tarihinden geriye bu kadar gün içinde
    # en az active_pool_min_plays kez oynanmış haritalar.
    active_pool_window_days: int = 60
    active_pool_min_plays: int = 3
    # Arayüzün takım listesi: verideki son maçtan geriye bu kadar gün içinde en az bir maça
    # çıkmış takımlar. Tahmin yine verideki her takım için yapılabilir.
    active_team_window_days: int = 120
    # Oyuncu verisi olmayan takımın ADR/KAST formu (kolon adı -> değer). None: model metadata'sı
    # (train.py "firepower_fill" yazar; iki taraf için aynı değer). Eski metadata'da yoksa veriden
    # (firepower_fill_values). Veriyi kesip geçmişi yeniden oynatan testler eğitim tablosunun taraf
    # başına medyanlarını verir.
    firepower_fill: dict | None = None


# Henüz oynanmamış (tahmin edilen) maçın geçmiş tablolarına eklenen geçici satırının kimliği.
# Gerçek match_id'ler pozitif.
PENDING_MATCH_ID = -1
TEAM_SIDE_COLS = ("match_id", "datetime", "team_name", "opponent_name", "match_win")


def training_firepower_medians(maps: pd.DataFrame, player_match: pd.DataFrame, window: int) -> dict:
    """Eğitim tablosunun oyuncu performansı doldurma değerleri: harita satırları üzerinden kolon
    medyanı (pipeline.fill_missing_features), team1 ve team2 için AYRI. Birleştirme
    pipeline.assemble_match_level_features'takinin aynısı: takımın o maçtaki oyuncularının rolling
    formu, (match_id, team_id) ile harita satırına. tests/test_train_serve_parity.py
    features_engineered.parquet ile birebir aynı olduğunu kontrol ediyor."""
    team_fp = aggregate_team_firepower(add_player_rolling_form(player_match, window))
    fill = {}
    for side in ("team1", "team2"):
        vals = maps[["match_id", f"{side}_id"]].merge(
            team_fp, left_on=["match_id", f"{side}_id"], right_on=["match_id", "team_id"], how="left")
        for stat in PERF_STATS:
            fill[f"{side}_team_{stat}_form"] = float(vals[f"team_{stat}_form"].median())
    return fill


def firepower_fill_values(maps: pd.DataFrame, player_match: pd.DataFrame, window: int) -> dict:
    """Tahminde oyuncu verisi olmayan kadronun ADR/KAST formu: iki tarafa da AYNI değer,
    eğitimdeki team1 ve team2 medyanlarının ortalaması (training_firepower_medians). Normalde model
    metadata'sından okunur (train.firepower_fill_from_table, aynı değer); bu fonksiyon metadata'sında
    değer olmayan eski modeller için.

    Eğitim tablosu her kolonu kendi medyanıyla doldurur ve kaynakta team1 çoğunlukla güçlü taraf
    olduğu için iki medyan farklı (ADR 73,25 / 72,78). Tahminde bunu aynen kullanmak takım sırasını
    sonuca sokar: aynı takım team1'de yazılınca 73,25, team2'de yazılınca 72,78 alır, X(B,A) ile
    X(A,B)'nin aynası ayrışır ve P(A,B) + P(B,A) = 1 bozulur (gözlenen 1,0023). Model ayna
    satırlarla eğitildiği için her slot iki değeri de gördü; ortalama ikisinin arasında kalır.
    Bedeli: oyuncu geçmişi olmayan satırlarda (eğitimde %1,7 / %3,5) eğitim değerinden en çok
    0,24 ADR / 0,19 KAST sapma."""
    med = training_firepower_medians(maps, player_match, window)
    fill = {}
    for stat in PERF_STATS:
        v = (med[f"team1_team_{stat}_form"] + med[f"team2_team_{stat}_form"]) / 2
        fill[f"team1_team_{stat}_form"] = fill[f"team2_team_{stat}_form"] = v
    return fill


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

    def __init__(self, cfg: PredictConfig | None = None, maps: pd.DataFrame | None = None,
                 matches: pd.DataFrame | None = None, lineups: dict | None = None):
        """maps / matches verilmezse cfg.processed_dir'deki parquet'ler okunur (testler geçmişi
        belli bir ana kadar kesip doğrudan verir). lineups: {(match_id, takım): oyuncu id'leri};
        verilmezse match_lineups.parquet. Motor yalnızca matches'teki maçların kadrosuna baktığı
        için kesilmiş geçmişle tam kadro tablosu kullanılabilir."""
        self.cfg = cfg or PredictConfig()
        self._load_model_and_metadata()
        if maps is None:
            maps = pd.read_parquet(self.cfg.processed_dir / "maps_clean.parquet")
        if matches is None:
            matches = pd.read_parquet(self.cfg.processed_dir / "matches_summary.parquet")
        if lineups is None:
            lineups = load_match_lineups(self.cfg.processed_dir / "match_lineups.parquet")
        self._load_and_build_snapshots(maps, matches, lineups)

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
        # Eski metadata'da sürüm yok: Faz 3 öncesi model (takım adı Elo'su, 43 özellik)
        self.model_version = self.metadata.get("model_version", "elo-43")
        logger.info("Model: %s (%s) | %s", self.metadata["champion_model_name"], self.model_version,
                    self.metadata.get("deployed_model",
                                      f"kalibrasyon: {self.metadata.get('calibration_strategy', 'raw')}"))
        # Seri etkisi (haritalar arası bağımlılık, src/series.py): metadata'da yoksa 0 = bağımsız haritalar
        self.series_sigma = series_sigma(self.metadata)
        logger.info("Seri tahmini: %s", f"seri etkisi σ={self.series_sigma}" if self.series_sigma > 0
                    else "haritalar bağımsız (metadata'da series_dependence yok)")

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
    def _load_and_build_snapshots(self, maps: pd.DataFrame, matches: pd.DataFrame, lineups: dict) -> None:
        """pipeline.py'nin girdi tablolarını (takım-maç, oyuncu-maç, kadro geçmişi) bir kez kurar
        ve takım/oyuncu bazında bellekte tutar. Feature'lar her tahminde, bu geçmişin sonuna
        bekleyen maç eklenerek pipeline fonksiyonlarıyla hesaplanır (bkz. _team_side). Oyuncu
        puanı motoru (src/player_rating.py) geçmişi bir kez oynatır."""
        logger.info("Geçmiş veri hazırlanıyor...")

        # Takım-maç geçmişi (form, rest_days, streak, H2H)
        team_long = build_team_match_long(matches).sort_values(["team_name", "datetime"])
        self._team_rows = {t: g[list(TEAM_SIDE_COLS)] for t, g in team_long.groupby("team_name", sort=False)}

        # Oyuncu puanları (diff_pg): pipeline'ın kullandığı motor, aynı girdiler
        self.ratings = PlayerRatingEngine()
        self.ratings.run(matches, maps, lineups)

        # Oyuncu-maç performansı (Player Firepower) ve kadro geçmişi (Roster Stability)
        player_match = build_player_match_agg(maps)
        self._player_rows = dict(tuple(player_match.groupby("player_id", sort=False)))
        roster_long = build_team_roster_long(maps)
        self._roster_rows = dict(tuple(roster_long.groupby("team_name", sort=False)))
        self.firepower_fill = self.cfg.firepower_fill or self.metadata.get("firepower_fill")
        if self.firepower_fill is None:
            logger.warning("Model metadata'sında firepower_fill yok (eski model) -> doldurma değeri veriden hesaplanıyor.")
            self.firepower_fill = firepower_fill_values(maps, player_match, self.cfg.player_form_window)

        # Harita durumu (map_elo / map_win_rate / map_experience): hem kazanma modelinin harita
        # feature'ları hem seri tahminindeki veto feature'ları buradan
        self.map_context = MapContext(maps)

        # Varsayılan maç zamanı: verideki son maçtan hemen sonra (bkz. _resolve_match_datetime)
        self.data_as_of = max(maps["datetime"].max(), matches["datetime"].max())
        self.default_match_datetime = self.data_as_of + pd.Timedelta(seconds=1)
        # Kadro verilmezse varsayılan (bkz. default_lineup), verinin sonu itibarıyla
        self.latest_roster = {t: list(lu) for t in self._team_rows
                              if (lu := self.default_lineup(t, self.default_match_datetime)) is not None}

        self.known_teams = set(self._team_rows)
        self.known_maps = set(maps["map_name"].unique())
        teams_without_maps = len(self.known_teams - set(self._roster_rows))
        logger.info("%d benzersiz takım (%d tanesinin harita/oyuncu verisi yok; %d tanesinin en az 4 oyunculu "
                    "bilinen kadrosu yok), %d benzersiz harita geçmişte bulundu.", len(self.known_teams),
                    teams_without_maps, len(self.known_teams - set(self.latest_roster)), len(self.known_maps))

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
        last_match = team_long.groupby("team_name")["datetime"].max()
        cutoff = self.map_pool_as_of - pd.Timedelta(days=self.cfg.active_team_window_days)
        self.active_teams = set(last_match[last_match >= cutoff].index)
        logger.info("Aktif takım: %d / %d (son %d günde maça çıkanlar; %d tanesinin harita/oyuncu verisi yok).",
                    len(self.active_teams), len(self.known_teams), self.cfg.active_team_window_days,
                    len(self.active_teams - set(self._roster_rows)))

        self.veto_pool = veto_pool(maps, self.active_maps, self.cfg.active_pool_window_days)

        # Takım kimliği devri (src/team_identity.py): artık kullanılmayan ad -> çekirdeğinin güncel adı.
        # Tahmin fonksiyonları adı OLDUĞU GİBİ kullanır; çözümleme çağıranın işi (API, panel).
        self.identity = find_successions(matches, lineups)
        self.team_last_match = last_match.to_dict()
        ceded_active = sorted(t for t in self.active_teams if t in self.identity.successions)
        logger.info("Takım kimliği: %d devredilmiş ad (%d tanesi aktif listede: %s).", len(self.identity.successions),
                    len(ceded_active), ", ".join(f"{t} -> {self.identity.resolve(t).resolved}" for t in ceded_active))

    def resolve_team(self, name: str) -> Resolution:
        """Tahminde kullanılacak ad: ad devredilmişse zincirin sonundaki güncel ad, değilse aynısı.
        Resolution.reason() kısa gerekçe; .chain devir halkaları (bkz. src/team_identity.py)."""
        return self.identity.resolve(name)

    def team_status(self, name: str) -> dict:
        """Ad hakkında arayüz/panel bilgisi: veride var mı, son maç, aktif listede mi, halefi."""
        if name not in self.known_teams:
            return {"name": name, "known": False}
        r = self.resolve_team(name)
        return {"name": name, "known": True, "last_match": self.team_last_match[name],
                "active": name in self.active_teams, "successor": r.resolved if r.changed else None,
                "successor_since": r.chain[-1].new_first_core_match if r.changed else None}

    # ----------------------------------------------------------------- #
    # Bekleyen maç -- "T anında oynanan bir maç için pipeline ne üretirdi?"
    # Her fonksiyon geçmişin (datetime < T) sonuna sonucu boş bir satır ekler, pipeline.py
    # fonksiyonunu çalıştırır ve o satırın değerini döner. Değerler HAM (doldurulmamış);
    # eksikler en sonda pipeline.fill_missing_features ile doldurulur.
    # ----------------------------------------------------------------- #
    def default_lineup(self, team: str, T: pd.Timestamp) -> tuple | None:
        """Kadro verilmezse varsayılan: takımın T'den önceki, en az 4 oyuncusu bilinen son kadrosu
        (maçın harita satırından ya da ham is_total satırından; experiments/phase2'deki servis
        kuralı, `ph2_final_serve`). Yoksa None."""
        return self.ratings.default_lineup(team, int(pd.Timestamp(T).as_unit("ns").value))

    def _team_side(self, team: str, opponent: str, T: pd.Timestamp, lineup) -> dict:
        """Takımın form / rest_days / streak / oyuncu puanı / firepower / roster_overlap değerleri."""
        hist = self._team_rows.get(team)
        hist = hist[hist["datetime"] < T] if hist is not None else hist
        pending = pd.DataFrame({"match_id": [PENDING_MATCH_ID], "datetime": [T], "team_name": [team],
                                "opponent_name": [opponent], "match_win": [np.nan]})
        frame = pending if hist is None or hist.empty else pd.concat([hist, pending], ignore_index=True)
        frame = add_streak(add_rest_days(add_team_form(frame, self.cfg.form_windows)))
        row = frame[frame["match_id"] == PENDING_MATCH_ID].iloc[0]
        out = {c: row[c] for c in frame.columns if c.startswith("form_")}
        out["rest_days"] = row["rest_days"]
        out["streak"] = row["streak"]

        if lineup is None:
            lineup = self.default_lineup(team, T)
        # Oyuncu puanı: kadro yoksa (verilmedi ve en az 4 oyunculu kadrosu bilinmiyor) takım adı Elo'su
        out["pg"] = self.ratings.team_value(team, lineup, T)["pg"]

        rost = self._roster_rows.get(team)
        rost = rost[rost["datetime"] < T] if rost is not None else rost
        if lineup is None and rost is not None and len(rost):
            lineup = rost["roster_set"].iloc[-1]  # varsayılan kadro yok: harita satırlı son maçtaki kadro
        out |= self._firepower(lineup, T)
        out["roster_overlap_prev"] = self._roster_overlap(team, rost, lineup, T)
        return out

    def _firepower(self, lineup, T: pd.Timestamp) -> dict:
        """Kadronun ADR/KAST formu ve geçmişi olan oyuncu sayısı (pipeline:
        add_player_rolling_form + aggregate_team_firepower). Kadro bilinmiyorsa NaN."""
        cols = ("team_adr_form", "team_kast_form", "roster_avg_experience")
        players = sorted({int(p) for p in lineup}) if lineup is not None else []
        if not players:
            return dict.fromkeys(cols, np.nan)
        hist = [g[g["datetime"] < T] for p in players if (g := self._player_rows.get(p)) is not None]
        pending = pd.DataFrame({"match_id": PENDING_MATCH_ID, "datetime": T, "team_id": PENDING_MATCH_ID,
                                "player_id": players, "adr": np.nan, "kast": np.nan})
        pm = add_player_rolling_form(pd.concat(hist + [pending], ignore_index=True), self.cfg.player_form_window)
        fp = aggregate_team_firepower(pm[pm["match_id"] == PENDING_MATCH_ID]).iloc[0]
        return {c: float(fp[c]) for c in cols}

    @staticmethod
    def _roster_overlap(team: str, rost: pd.DataFrame | None, lineup, T: pd.Timestamp) -> float:
        """Kadronun takımın bir önceki maçındaki kadroyla ortak oyuncu sayısı (pipeline:
        add_roster_overlap). Önceki maç ya da kadro bilinmiyorsa NaN."""
        if lineup is None:
            return np.nan
        pending = pd.DataFrame({"match_id": [PENDING_MATCH_ID], "datetime": [T], "team_name": [team],
                                "roster_set": [frozenset(lineup)]})
        frame = pending if rost is None or rost.empty else pd.concat([rost, pending], ignore_index=True)
        frame = add_roster_overlap(frame)
        value = frame.loc[frame["match_id"] == PENDING_MATCH_ID, "roster_overlap_prev"].iloc[0]
        return np.nan if value is None else float(value)

    def _h2h(self, team: str, opponent: str, T: pd.Timestamp) -> dict:
        """team'in opponent'a karşı geçmişi (pipeline: add_h2h)."""
        hist = self._team_rows.get(team)
        hist = hist[(hist["opponent_name"] == opponent) & (hist["datetime"] < T)] if hist is not None else hist
        pending = pd.DataFrame({"match_id": [PENDING_MATCH_ID], "datetime": [T], "team_name": [team],
                                "opponent_name": [opponent], "match_win": [np.nan]})
        frame = pending if hist is None or hist.empty else pd.concat([hist, pending], ignore_index=True)
        row = add_h2h(frame).set_index("match_id").loc[PENDING_MATCH_ID]
        return {"h2h_win_rate": row["h2h_win_rate"]}

    def _resolve_match_datetime(self, match_datetime) -> pd.Timestamp:
        """Tahmin edilen maçın zamanı. Verilmezse verideki son maçtan 1 sn sonrası: tahmin, veri
        güncellenmedikçe sabit kalır (now() kullanılsaydı günler geçtikçe her takımın rest_days'i
        60'a dayanır, aradaki maçları veri bilmediği halde uzun ara varsayılırdı). Verilirse son
        maçtan SONRA olmalı -- geçmiş, maç zamanından önceki veridir."""
        if match_datetime is None:
            return self.default_match_datetime
        T = pd.Timestamp(match_datetime)
        if T.tzinfo is not None:
            T = T.tz_convert("UTC").tz_localize(None)
        if T <= self.data_as_of:
            raise ValueError(f"Maç zamanı verideki son maçtan ({self.data_as_of}) sonra olmalı.")
        return T

    # ----------------------------------------------------------------- #
    def _build_feature_rows(self, team1: str, team2: str, map_names: list[str], tier: str, best_of,
                            match_datetime=None, rosters: dict | None = None) -> pd.DataFrame:
        """Modelin girdisi: her harita için bir satır, pipeline'ın T anında oynanan bu maç için
        features_engineered.parquet'e yazacağı değerler.

        match_datetime: maç zamanı T; geçmiş = datetime < T. Verilmezse varsayılan (bkz.
                        _resolve_match_datetime). Burada doğrulanmaz: testler geçmişteki bir
                        maçı kendi anı itibarıyla yeniden üretir.
        rosters:        takım adı -> maçta oynayacak oyuncu id'leri. Verilmeyen takım için
                        default_lineup varsayılır (en az 4 oyuncusu bilinen son kadro)."""
        T = self.default_match_datetime if match_datetime is None else pd.Timestamp(match_datetime)
        rosters = rosters or {}
        raw = {}
        for side, team, opponent in (("team1", team1, team2), ("team2", team2, team1)):
            for k, v in self._team_side(team, opponent, T, rosters.get(team)).items():
                raw[f"{side}_{k}"] = v
        for k, v in self._h2h(team1, team2, T).items():
            raw[f"team1_{k}"] = v  # H2H team1 perspektifinden (bkz. src/symmetry.py)

        rows = pd.DataFrame([raw] * len(map_names))
        for side, team in (("team1", team1), ("team2", team2)):
            state = self.map_context.team_map_state([team] * len(map_names), list(map_names), T)
            for c in MAP_STATE_COLS:
                rows[f"{side}_{c}"] = state[c].to_numpy()
        rows = add_diff_features(fill_missing_features(rows, self.cfg.global_prior_win_rate, self.firepower_fill))
        rows["map_name"] = list(map_names)
        rows["tier"] = tier
        rows["bestOf"] = str(best_of)

        df = rows[self.feature_cols].copy()
        levels = self.metadata.get("category_levels", {})
        for c in self.categorical_features:
            if c in levels:  # eğitimdekiyle aynı kategori listesi (train.py build_category_levels)
                df[c] = pd.Categorical(df[c].astype(str), categories=levels[c])
            else:            # eski metadata (category_levels yok)
                df[c] = df[c].astype("category")
        return df

    def _build_feature_row(self, team1: str, team2: str, map_name: str, tier: str, best_of, **kwargs) -> pd.DataFrame:
        """Tek harita için _build_feature_rows."""
        return self._build_feature_rows(team1, team2, [map_name], tier, best_of, **kwargs)

    # ----------------------------------------------------------------- #
    def predict(self, team1: str, team2: str, map_name: str, tier: str = "tier1", best_of: int = 3,
                match_datetime=None, rosters: dict | None = None) -> dict:
        """match_datetime: maçın oynanacağı an (rest_days ve oyuncu RD'si buna göre). Verilmezse
        verideki son maçtan hemen sonrası; verilirse son maçtan sonra olmalı (bkz.
        _resolve_match_datetime). rosters: takım adı -> oynayacak oyuncu id'leri (isteğe bağlı;
        verilmeyen takım için son bilinen kadro)."""
        for name, label in ((team1, "team1"), (team2, "team2")):
            if name not in self.known_teams:
                logger.warning("'%s' (%s) geçmiş veride yok -> soğuk başlangıç (lig ortalaması) varsayımıyla tahmin edilecek.", name, label)
        if map_name not in self.active_maps:
            raise ValueError(
                f"'{map_name}' aktif harita havuzunda değil. Aktif haritalar: {', '.join(sorted(self.active_maps))}"
            )

        T = self._resolve_match_datetime(match_datetime)
        X = self._build_feature_rows(team1, team2, [map_name], tier, best_of, match_datetime=T, rosters=rosters)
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
            "model_version": self.model_version,
        }

    # ----------------------------------------------------------------- #
    def predict_series(self, team1: str, team2: str, best_of: int = 3, tier: str = "tier1",
                       maps: list[str] | None = None, match_datetime=None, rosters: dict | None = None) -> dict:
        """Harita belli değilken: hangi haritalar gelir, her haritayı kim kazanır, bu haritalarla
        seriyi kim alır?

        maps verilmezse dizilimi veto modeli seçer: en olası harita kümesi (sırasız; Bo3'te 2
        pick + decider) ve kümedeki en olası decider. maps verilirse (elle giriş) o haritalar
        kullanılır; sıra: pick'ler, en sonda decider (Bo1'de tek harita).
        match_datetime, rosters: bkz. predict.

        Döner:
            lineup          dizilimdeki haritalar: rol (pick / decider), gelme olasılığı, team1'in
                            o haritayı kazanma olasılığı (seri öncesi; decider için seri 1-1'e
                            gelirse koşullu olasılık seri etkisi yüzünden bundan farklı)
            lineup_probability  bu harita kümesinin vetodan çıkma olasılığı (veto modeline göre)
            series          bu haritalar oynanırsa seri olasılığı ve skor dağılımı
            series_overall  dizilim belirsizliği dahil (tüm olası dizilimler üzerinden ortalama)
            maps            havuzdaki her harita (elle seçim listesi için)
        Seri ve skor olasılıkları metadata'daki seri etkisiyle (self.series_sigma; 0 = bağımsız).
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
        # Sorgu anı maç zamanı (varsayılan: son maçtan hemen sonrası -> geçmişin tamamı dahil),
        # kazanma modelinin feature'larıyla aynı an.
        T = self._resolve_match_datetime(match_datetime)
        query = pd.DataFrame([{"query_id": 0, "datetime": T, "team1": team1, "team2": team2, "map_pool": pool}])
        ctx_rows = self.map_context.build(query)
        X_veto, names = build_feature_tensor(ctx_rows, np.array([0]), self.veto_model.alpha)
        names = list(names[0])

        # Kazanma olasılıkları: havuz haritaları + (havuz 8 haritaysa) elle seçilen havuz dışı aktif harita
        extra = [m for m in (maps or []) if m not in names]
        all_maps = names + extra
        X_maps = self._build_feature_rows(team1, team2, all_maps, tier, best_of, match_datetime=T, rosters=rosters)
        q_all = dict(zip(all_maps, symmetric_proba(self.model, X_maps).tolist()))
        q = np.array([[q_all[m] for m in names]])
        P = self.veto_model.perm_distribution(X_veto, best_of)
        s = series_from_maps(q, P, best_of, self.series_sigma)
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

        given = series_for_lineup(np.array([[q_all[m] for m in lineup_maps]]), best_of, self.series_sigma)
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
            # Seri etkisi model adında: series_predictions kayıtlarında hangi seri hesabının
            # kullanıldığı ayırt edilsin (api/main._logged_model_name sürümü de ekler)
            "model": f"{self.metadata['champion_model_name']} + veto"
                     + (f" + seri etkisi σ={self.series_sigma:g}" if self.series_sigma > 0 else ""),
            "model_version": self.model_version,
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