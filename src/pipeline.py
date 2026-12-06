"""
src/pipeline.py
-----------------
Harita-seviyesi (maps_clean.parquet), maç-seviyesi (matches_summary.parquet) ve kadro
(match_lineups.parquet) temiz verilerinden model eğitimi için feature üretir:

    1. Güç puanı (PG)  -> oyuncu bazlı Glicko-1, takım gücü = kadronun ortalaması
                          (src/player_rating.py; modelin en ağır özelliği diff_pg)
    2. Team Form       -> son 5 maçtaki galibiyet oranı, seri (streak), dinlenme günü
    3. Harita          -> takımın o haritadaki deneyimi ve harita Elo'su
    4. Head-to-Head     -> iki takımın birbirine karşı tarihsel üstünlüğü
    5. Player Firepower -> başlangıç kadrosunun son maçlardaki ortalama ADR/KAST'ı, deneyimi
    6. Kadro istikrarı  -> bir önceki maçla ortak oyuncu sayısı

Takım adı Elo'su (team1_elo / team2_elo / diff_elo) modelde değil; src/series.py'nin "yalnız
Elo" karşılaştırma ölçütü için üretilmeye devam ediyor.

KRİTİK TASARIM KARARI (DATA LEAKAGE ÖNLEME):
    EDA'da doğrulandığı üzere, aynı match_id'ye ait tüm harita satırları BİREBİR AYNI
    datetime damgasını taşıyor (bir Bo3/Bo5'in tüm haritaları aynı gün/saat gösteriliyor).
    Bu yüzden feature'lar ham datetime sıralamasıyla hesaplanırsa, örneğin bir serinin
    1. haritasının sonucu 2. haritayı tahmin ederken sızabilir.

    Çözüm: Tüm rolling/expanding istatistikler ÖNCE MAÇ SEVİYESİNDE (match_id bazında,
    haritalar birleştirilmiş halde) hesaplanır, ve her maç için hesaplama SADECE o maçtan
    KRONOLOJİK OLARAK ÖNCEKİ maçları kullanır (mevcut match_id'nin kendisi ve aynı ana ait
    hiçbir harita dahil edilmez). Elde edilen "maç öncesi" feature değeri, o maça ait TÜM
    harita satırlarına aynen kopyalanır. Böylece bir Bo3'ün 2. haritası, 1. haritanın
    sonucunu "bilerek" tahmin edilmiş olmaz.

Çıktı:
    data/processed/features_engineered.parquet
    -> harita-seviyesi tablo + team1_*/team2_* feature'ları + fark (diff) kolonları
       + hedef değişken team1_map_win
"""

from __future__ import annotations

import argparse
import logging
from dataclasses import dataclass
from itertools import groupby
from pathlib import Path

import numpy as np
import pandas as pd

from src.player_rating import add_player_ratings, load_match_lineups
from src.team_history import TeamHistory

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("pipeline")

# Elo sabitleri modül seviyesinde -- hem add_elo_ratings/add_map_elo hem de predict.py'deki
# "güncel Elo" hesaplaması AYNI sabitleri kullanmalı, yoksa tutarsızlık oluşur.
ELO_K_FACTOR = 24.0
ELO_INITIAL = 1500.0

# Eksik değer sabitleri (bkz. fill_missing_features) -- predict.py de aynı fonksiyonu kullanır.
REST_DAYS_CAP = 60.0        # rest_days üst sınırı; geçmişi olmayan takım da bu değeri alır
ROSTER_OVERLAP_FILL = 3.0   # önceki maç kadrosu bilinmiyorsa roster_overlap_prev
PERF_FORM_SUFFIXES = ("_adr_form", "_kast_form")
PERF_STATS = ("adr", "kast")
PERF_FORM_START = {"adr": 73.0, "kast": 70.0}  # verinin ilk anı: doldurulacak değer için henüz geçmiş yok


def _elo_expected(r_self: float, r_opp: float) -> float:
    return 1.0 / (1.0 + 10 ** ((r_opp - r_self) / 400.0))


@dataclass
class FeatureConfig:
    processed_dir: Path
    output_dir: Path
    form_windows: tuple = (5,)             # Team Form için rolling pencere boyutları
    player_form_window: int = 5            # Oyuncu firepower için rolling pencere boyutu
    map_advantage_min_history: int = 1     # Map advantage için min. geçmiş maç sayısı
    global_prior_win_rate: float = 0.5     # Hiç geçmişi olmayan takım/eşleşme için varsayılan


# --------------------------------------------------------------------------- #
# Yardımcılar
# --------------------------------------------------------------------------- #
def labeled_maps(maps: pd.DataFrame) -> pd.DataFrame:
    """maps_clean'in adı ve galibi bilinen satırları: eğitim satırları, harita Elo'su, harita deneyimi,
    veto. Kalan satırlar yalnız oyuncu formu, kadro ve oyuncu puanında kullanılır."""
    out = maps[maps["map_name"].notna() & maps["team1_map_win"].notna()].reset_index(drop=True)
    return out.assign(team1_map_win=out["team1_map_win"].astype(int))


def _prior_mean(s: pd.Series, window: int | None = None) -> pd.Series:
    """Her satır için, ondan ÖNCEKİ bilinen son `window` değerin (None: hepsinin) ortalaması. Boş değer
    (istatistiği olmayan harita, sonucu bilinmeyen seri) pencerede yer kaplamaz."""
    known = s.dropna()
    roll = known.expanding(min_periods=1) if window is None else known.rolling(window, min_periods=1)
    return roll.mean().reindex(s.index).ffill().shift(1)


def _before_simultaneous(df: pd.DataFrame, keys: list[str], cols: list[str]) -> pd.DataFrame:
    """Aynı anda (datetime) birden çok maçı olan takımın/oyuncunun satırları birbirinin sonucunu
    görmesin: hepsi o andaki ilk satırın (maç öncesi) değerini alır. df keys + datetime sıralı olmalı."""
    first = ~df.duplicated(keys + ["datetime"]).to_numpy()
    pos = np.maximum.accumulate(np.where(first, np.arange(len(df)), 0))
    for c in cols:
        df[c] = df[c].to_numpy()[pos]
    return df


def _replay_elo(games: list[tuple], k_factor: float, initial_elo: float) -> tuple[list[float], list[float]]:
    """games: kronolojik (datetime, anahtar, rakip anahtarı, sonuç). Maç öncesi Elo'lar. Aynı andaki
    maçlar önceki durumu okur, güncellemeler birlikte uygulanır; sonucu bilinmeyen maç güncellemez."""
    elo: dict = {}
    pre_self, pre_opp = [], []
    for _, group in groupby(games, key=lambda g: g[0]):
        updates = []
        for _, key, opp, won in group:
            r, o = elo.get(key, initial_elo), elo.get(opp, initial_elo)
            pre_self.append(r)
            pre_opp.append(o)
            if not np.isnan(won):
                e = _elo_expected(r, o)
                updates += [(key, k_factor * (won - e)), (opp, k_factor * ((1 - won) - (1 - e)))]
        for key, d in updates:
            elo[key] = elo.get(key, initial_elo) + d
    return pre_self, pre_opp


# --------------------------------------------------------------------------- #
# match_id seviyesinde uzun (long) format inşası
# --------------------------------------------------------------------------- #
def build_team_match_long(matches: pd.DataFrame) -> pd.DataFrame:
    """Her maç için iki perspektif satırı üretir (team1 açısından, team2 açısından).

    NOT: Grup/eşleştirme anahtarı team_id DEĞİL team_name'dir; team_id bu veri
    setinde maç bazında değişen güvenilmez bir kolondur (bkz. eda_cleaning.py).
    team_id yine de referans için tutulur ama hiçbir groupby/join anahtarında
    kullanılmaz.
    """
    a = matches.rename(columns={
        "team1_id": "team_id", "team2_id": "opponent_id",
        "team1": "team_name", "team2": "opponent_name",
        "team1_match_win": "match_win",
    })[["match_id", "datetime", "tier", "team_id", "opponent_id", "team_name", "opponent_name", "match_win"]]

    b = matches.rename(columns={
        "team2_id": "team_id", "team1_id": "opponent_id",
        "team2": "team_name", "team1": "opponent_name",
    })
    b["match_win"] = 1 - matches["team1_match_win"]
    b = b[["match_id", "datetime", "tier", "team_id", "opponent_id", "team_name", "opponent_name", "match_win"]]

    long_df = pd.concat([a, b], ignore_index=True)
    return long_df.sort_values(["team_name", "datetime", "match_id"]).reset_index(drop=True)


def build_team_map_match_agg(maps: pd.DataFrame) -> pd.DataFrame:
    """Harita satırlarını match_id + takım bazında özetler (map advantage feature'ı için
    her (team_name, map_name) çiftinin maç-seviyesi galibiyet geçmişini oluşturur).

    Grup anahtarı team_name'dir (bkz. build_team_match_long'daki not: team_id güvenilmez).
    """
    rows = []
    for side, opp_side in (("team1", "team2"), ("team2", "team1")):
        sub = maps[["match_id", "datetime", "map_name", side, opp_side]].copy()
        sub = sub.rename(columns={side: "team_name", opp_side: "opponent_name"})
        sub["map_win"] = maps["team1_map_win"] if side == "team1" else (1 - maps["team1_map_win"])
        rows.append(sub)
    long_df = pd.concat(rows, ignore_index=True)

    # Nadiren aynı maçta aynı harita teknik nedenlerle (restart) iki kez oynanmış olabilir.
    # Map-advantage feature'ı (match_id, team_name, map_name) bazında BENZERSİZ anahtar
    # gerektirir; bu durumda o maçtaki performansı ortalayarak tek satıra indirgiyoruz.
    before = len(long_df)
    long_df = long_df.groupby(
        ["match_id", "team_name", "opponent_name", "map_name", "datetime"], as_index=False
    )["map_win"].mean()
    if before != len(long_df):
        logger.warning("Aynı maç içinde tekrar oynanan harita(lar) nedeniyle %d satır birleştirildi.", before - len(long_df))

    return long_df.sort_values(["team_name", "map_name", "datetime", "match_id"]).reset_index(drop=True)


def build_player_match_agg(maps: pd.DataFrame) -> pd.DataFrame:
    """Her (match_id, team_id, player_id) için o maçtaki ortalama performansı çıkarır
    (bir maçta birden fazla harita oynanmışsa performans o maç içinde ortalanır)."""
    frames = []
    for side in ("team1", "team2"):
        for p in range(1, 6):
            cols = {
                "match_id": "match_id",
                "datetime": "datetime",
                f"{side}_id": "team_id",
                f"{side}_player{p}_id": "player_id",
                f"{side}_player{p}_adr": "adr",
                f"{side}_player{p}_kast": "kast",
            }
            sub = maps[list(cols.keys())].rename(columns=cols)
            frames.append(sub)

    long_df = pd.concat(frames, ignore_index=True)
    long_df = long_df.dropna(subset=["player_id"])
    long_df["player_id"] = long_df["player_id"].astype(int)

    # Aynı maçta birden fazla harita oynandıysa -> o maç için oyuncu performansını ortala
    match_level = (
        long_df.groupby(["match_id", "datetime", "team_id", "player_id"], as_index=False)
        .agg(adr=("adr", "mean"), kast=("kast", "mean"))
    )
    return match_level.sort_values(["player_id", "datetime", "match_id", "team_id"]).reset_index(drop=True)


# --------------------------------------------------------------------------- #
# Feature 1: Team Form (rolling win rate, shifted -> leakage-free)
# --------------------------------------------------------------------------- #
def add_team_form(team_long: pd.DataFrame, windows: tuple) -> pd.DataFrame:
    """Son w maçtaki galibiyet oranı (form_last{w}). Eski form_last10 ve form_career (kariyer
    boyu oran) Faz 3'te çıkarıldı: L1 her walk-forward bloğunda attı, puanla aynı bilgiyi
    taşıyorlardı."""
    team_long = team_long.sort_values(["team_name", "datetime", "match_id"]).copy()
    grp = team_long.groupby("team_name")["match_win"]
    for w in windows:
        # mevcut maçın SONUCUNU dahil etmeden, ondan önceki w maça bakar
        team_long[f"form_last{w}"] = grp.transform(lambda s: _prior_mean(s, w))
    return _before_simultaneous(team_long, ["team_name"], [f"form_last{w}" for w in windows])


# --------------------------------------------------------------------------- #
# Feature 2: Map Advantage (takımın o haritadaki deneyimi, shifted)
# --------------------------------------------------------------------------- #
def add_map_advantage(team_map_long: pd.DataFrame) -> pd.DataFrame:
    """map_experience: takımın o haritada daha önce oynadığı maç sayısı. Haritadaki galibiyet
    oranı (map_win_rate) Faz 3'te modelden çıkarıldı (takımın genel gücünün üstüne bir şey
    eklemiyordu); veto modelinin kullandığı oran src/map_context.py'de ayrıca hesaplanıyor."""
    team_map_long = team_map_long.sort_values(["team_name", "map_name", "datetime", "match_id"]).copy()
    grp = team_map_long.groupby(["team_name", "map_name"])["map_win"]
    team_map_long["map_experience"] = grp.transform(
        lambda s: s.shift(1).expanding(min_periods=1).count()
    )
    return _before_simultaneous(team_map_long, ["team_name", "map_name"], ["map_experience"])


# --------------------------------------------------------------------------- #
# Feature 9: Harita-özel Elo (genel Elo'dan farklı olarak SADECE o haritadaki
# maçlarla güncellenir -- bir takımın Mirage'daki gücü, Inferno'daki gücünden
# bağımsız olarak izlenir)
# --------------------------------------------------------------------------- #
def add_map_elo(team_map_long: pd.DataFrame, k_factor: float = ELO_K_FACTOR, initial_elo: float = ELO_INITIAL) -> pd.DataFrame:
    """add_elo_ratings ile AYNI mantık, tek fark: Elo defteri (dict) her harita için
    AYRI tutulur -- yani bir takımın 'Mirage Elo'su' sadece Mirage maçlarıyla,
    'Inferno Elo'su' sadece Inferno maçlarıyla güncellenir.

    KRİTİK: team_map_long'da her (match_id, map_name) için İKİ satır var (team1
    perspektifi + team2 perspektifi -- aynaları). Döngüde bir maçı SADECE BİR KEZ
    işlemek şart; aksi halde ikinci (ayna) satır, ilk satırın güncellediği Elo'yu
    'maç öncesi' zannedip okur -- bu da maçın kendi sonucunun sızmasına yol açar
    (yaşanmış bir bug: AUC'de gerçekçi olmayan bir sıçramaya sebep olmuştu).
    Bu yüzden add_elo_ratings'teki gibi ÖNCE (match_id, map_name) bazında TEK
    satıra (team1 perspektifi) indirgeyip, döngüde HER İKİ takımı birlikte
    güncelliyoruz; ayna satırlar döngüden SONRA, ayrıca üretiliyor.
    """
    single_side = team_map_long.drop_duplicates(subset=["match_id", "map_name"]).sort_values(
        ["datetime", "match_id", "map_name"])
    pre_elo_self, pre_elo_opp = _replay_elo(
        [(r.datetime, (r.team_name, r.map_name), (r.opponent_name, r.map_name), float(r.map_win))
         for r in single_side.itertuples(index=False)], k_factor, initial_elo)

    single_side = single_side.copy()
    single_side["map_elo"] = pre_elo_self
    single_side["opponent_map_elo"] = pre_elo_opp

    # team1 perspektifinden hesapladık; team2 (ayna) perspektifi için karşılık üretiyoruz
    team1_side = single_side[["match_id", "map_name", "team_name", "map_elo", "opponent_map_elo"]]
    team2_side = single_side[["match_id", "map_name", "opponent_name", "opponent_map_elo", "map_elo"]].rename(
        columns={"opponent_name": "team_name", "opponent_map_elo": "map_elo", "map_elo": "opponent_map_elo"}
    )
    elo_long = pd.concat([team1_side, team2_side], ignore_index=True)

    team_map_long = team_map_long.merge(elo_long, on=["match_id", "map_name", "team_name"], how="left")
    return team_map_long


def compute_current_map_elo(team_map_long: pd.DataFrame) -> pd.DataFrame:
    """compute_current_team_state'in harita-özel versiyonu -- predict.py'nin henüz
    oynanmamış bir maç için 'bugün itibarıyla bu takımın BU HARİTADAKİ Elo'su ne'
    sorusuna cevap vermesini sağlar."""
    last_rows = (
        team_map_long.sort_values("datetime")
        .groupby(["team_name", "map_name"], as_index=False)
        .last()[["team_name", "map_name", "datetime", "map_elo", "opponent_map_elo", "map_win"]]
    )
    expected = last_rows.apply(lambda r: _elo_expected(r["map_elo"], r["opponent_map_elo"]), axis=1)
    last_rows["current_map_elo"] = last_rows["map_elo"] + ELO_K_FACTOR * (last_rows["map_win"] - expected)
    return last_rows[["team_name", "map_name", "current_map_elo"]]


# --------------------------------------------------------------------------- #
# Feature 3: Head-to-Head (expanding win rate against THIS specific opponent, shifted)
# --------------------------------------------------------------------------- #
def add_h2h(team_long: pd.DataFrame) -> pd.DataFrame:
    """Rakibe karşı geçmiş galibiyet oranı. (Karşılaşma sayısı h2h_matches_played, ayna eğitimli
    LR'da ağırlığı tam sıfır olduğu için Faz 3'te çıkarıldı.)"""
    team_long = team_long.sort_values(["team_name", "opponent_name", "datetime", "match_id"]).copy()
    grp = team_long.groupby(["team_name", "opponent_name"])["match_win"]
    team_long["h2h_win_rate"] = grp.transform(_prior_mean)
    return _before_simultaneous(team_long, ["team_name", "opponent_name"], ["h2h_win_rate"])


# --------------------------------------------------------------------------- #
# Feature 5: Elo Rating (maç sonuçlarına göre iteratif olarak güncellenen güç puanı)
# --------------------------------------------------------------------------- #
def add_elo_ratings(team_long: pd.DataFrame, k_factor: float = ELO_K_FACTOR, initial_elo: float = ELO_INITIAL) -> pd.DataFrame:
    """Klasik Elo güncellemesi. Her maç KRONOLOJİK sırayla işlenir; bir takımın Elo'su
    SADECE o maçtan SONRA güncellenir -- yani her satıra yazılan değer, o maça
    GİRERKENKİ (maç öncesi) Elo'dur. Bu doğası gereği leakage-free bir yöntemdir
    (rolling/shift'e ihtiyaç duymaz, çünkü Elo zaten sıralı/iteratif hesaplanır).

    Faz 3'ten beri kazanma modelinin özelliği değil (yerine oyuncu puanı, src/player_rating.py);
    src/series.py'nin "yalnız Elo" karşılaştırması için üretiliyor.

    Aynı datetime'da başlayan maçlar birbirinin sonucunu görmez (bkz. _replay_elo); sonuç satır
    sırasından bağımsız.
    """
    # Her maçı bir kez işleyeceğiz (iki perspektif satırından sadece team1 tarafını
    # kullanmak yeterli -- team2'nin güncellemesi de aynı döngüde yapılacak).
    matches = (
        team_long[team_long["team_id"].notna()]  # güvence: tüm satırlar zaten dolu
        .drop_duplicates(subset=["match_id"])
        .sort_values(["datetime", "match_id"], kind="stable")
        [["match_id", "datetime", "team_name", "opponent_name", "match_win"]]
    )

    pre_match_elo_self, pre_match_elo_opp = _replay_elo(
        [(r.datetime, r.team_name, r.opponent_name, float(r.match_win)) for r in matches.itertuples(index=False)],
        k_factor, initial_elo)

    matches = matches.copy()
    matches["elo_self"] = pre_match_elo_self
    matches["elo_opp"] = pre_match_elo_opp
    # İşlenme sırası (compute_current_team_state son maçı buna göre seçer). Feature değerlerini değiştirmez.
    matches["elo_seq"] = np.arange(len(matches))

    # team1 perspektifinden hesapladık; team2 perspektifi için ayna (mirror) satırlar üretiyoruz
    team1_side = matches.rename(columns={"team_name": "team_name", "elo_self": "elo", "elo_opp": "opponent_elo"})
    team2_side = matches.rename(columns={"opponent_name": "team_name_tmp"})
    team2_side = team2_side.assign(
        team_name=matches["opponent_name"], opponent_name_tmp=matches["team_name"],
        elo=matches["elo_opp"], opponent_elo=matches["elo_self"],
    )[["match_id", "datetime", "team_name", "elo", "opponent_elo", "elo_seq"]]

    team1_side = team1_side[["match_id", "datetime", "team_name", "elo", "opponent_elo", "elo_seq"]]
    elo_long = pd.concat([team1_side, team2_side], ignore_index=True)

    team_long = team_long.merge(elo_long, on=["match_id", "team_name", "datetime"], how="left")
    return team_long


# --------------------------------------------------------------------------- #
# Feature 6: Rest Days (son maçtan bu yana kaç gün geçti -- yorgunluk/maç trafiği)
# --------------------------------------------------------------------------- #
def add_rest_days(team_long: pd.DataFrame, cap_days: float = REST_DAYS_CAP) -> pd.DataFrame:
    team_long = team_long.sort_values(["team_name", "datetime", "match_id"]).copy()
    grp = team_long.groupby("team_name")["datetime"]
    prev_datetime = grp.shift(1)
    rest = (team_long["datetime"] - prev_datetime).dt.total_seconds() / 86400.0
    # İlk maç (geçmişi yok) ya da çok uzun aralar (sezon arası) -> cap_days ile sınırla,
    # aksi halde outlier'lar modelin bu feature'a aşırı ağırlık vermesine yol açabilir.
    team_long["rest_days"] = rest.clip(upper=cap_days).fillna(cap_days)
    return _before_simultaneous(team_long, ["team_name"], ["rest_days"])


# --------------------------------------------------------------------------- #
# Feature 7: Win/Loss Streak (mevcut galibiyet[+] / mağlubiyet[-] serisi uzunluğu)
# --------------------------------------------------------------------------- #
def _streak_from_results(results: pd.Series) -> pd.Series:
    """[1,1,0,1,1,1] -> [0,1,2,0,1,2,3] (shift edilmemiş ham seri, çağıran shift eder)."""
    streaks = []
    current = 0
    for won in results:
        streaks.append(current)
        if won == 1:
            current = current + 1 if current >= 0 else 1
        elif won == 0:  # sonucu bilinmeyen seri (NaN) seriyi değiştirmez
            current = current - 1 if current <= 0 else -1
    return pd.Series(streaks, index=results.index)


def add_streak(team_long: pd.DataFrame) -> pd.DataFrame:
    team_long = team_long.sort_values(["team_name", "datetime", "match_id"]).copy()
    # DİKKAT: _streak_from_results, her satır için ÖNCE o ana kadarki seriyi kaydedip
    # SONRA güncelliyor -- yani fonksiyonun kendisi zaten "bu maçtan önceki seri"
    # mantığını taşıyor. Üstüne ekstra shift(1) uygulamak ÇİFTE kaydırma hatası olurdu.
    team_long["streak"] = team_long.groupby("team_name")["match_win"].transform(_streak_from_results)
    return _before_simultaneous(team_long, ["team_name"], ["streak"])


def _next_streak(current: float, won: int) -> float:
    """add_streak'teki güncelleme kuralının aynısı -- tek bir sonraki adımı hesaplar
    (predict.py'nin 'şu anki güncel seri' snapshot'ı için kullanılır)."""
    if won == 1:
        return current + 1 if current >= 0 else 1
    return current - 1 if current <= 0 else -1


def compute_current_team_state(team_long: pd.DataFrame) -> pd.DataFrame:
    """Her takım için EN GÜNCEL (son bilinen maçtan SONRAKİ) Elo ve seri durumunu üretir.
    team_long'daki 'elo'/'streak' kolonları o maça GİRERKENKİ değerdir; burada son
    maçın gerçek sonucunu da işleyerek bir adım ileri taşıyoruz -- predict.py'nin
    henüz oynanmamış bir maç için ihtiyaç duyduğu 'bugün itibarıyla' durum budur.

    Son satır = add_elo_ratings'in o takım için SON İŞLEDİĞİ maç (elo_seq): takımın son anında iki
    maçı varsa ikisinin güncellemesi de dahil olur (yalnız datetime'a göre sıralamak aynı andaki
    iki maçtan rastgele birini seçerdi).
    """
    order = ["datetime", "elo_seq"] if "elo_seq" in team_long.columns else ["datetime"]
    last_rows = (
        team_long.sort_values(order)
        .groupby("team_name", as_index=False)
        .last()[["team_name", "datetime", "elo", "opponent_elo", "streak", "match_win"]]
    )
    expected = last_rows.apply(lambda r: _elo_expected(r["elo"], r["opponent_elo"]), axis=1)
    last_rows["current_elo"] = last_rows["elo"] + ELO_K_FACTOR * (last_rows["match_win"] - expected)
    last_rows["current_streak"] = last_rows.apply(
        lambda r: _next_streak(r["streak"], int(r["match_win"])), axis=1
    )
    last_rows = last_rows.rename(columns={"datetime": "last_match_datetime"})
    return last_rows[["team_name", "last_match_datetime", "current_elo", "current_streak"]]


# --------------------------------------------------------------------------- #
# Feature 8: Roster Stability (bir önceki maça göre kadro değişimi)
# --------------------------------------------------------------------------- #
def build_team_roster_long(maps: pd.DataFrame) -> pd.DataFrame:
    """Her (match_id, team_name) için sahaya çıkan kadro (oyuncu id kümesi, roster_set). Maçın
    ilk harita satırı alınır. predict.py roster_overlap_prev'in "önceki kadrosunu" buradan okur
    (varsayılan kadro ise oyuncu puanı motorundan: en az 4 id'li son kadro, src/player_rating.py)."""
    rows = []
    for side in ("team1", "team2"):
        player_cols = [f"{side}_player{p}_id" for p in range(1, 6)]
        sub = maps[["match_id", "datetime", side] + player_cols].rename(columns={side: "team_name"})
        sub = sub.drop_duplicates(subset=["match_id", "team_name"]).copy()
        sub["roster_set"] = sub[player_cols].apply(
            lambda r: frozenset(p for p in r if pd.notna(p)), axis=1
        )
        rows.append(sub[["match_id", "datetime", "team_name", "roster_set"]])
    return pd.concat(rows, ignore_index=True).sort_values(["team_name", "datetime", "match_id"])


def add_roster_overlap(roster_long: pd.DataFrame) -> pd.DataFrame:
    """roster_long'un her satırına, takımın BİR ÖNCEKİ maçındaki kadroyla kaç oyuncunun ORTAK
    olduğunu (0-5) ekler. predict.py henüz oynanmamış maçı sona bir satır olarak ekleyip aynı
    fonksiyonu çağırır."""
    roster_long = roster_long.sort_values(["team_name", "datetime", "match_id"]).copy()
    roster_long["prev_roster_set"] = roster_long.groupby("team_name")["roster_set"].shift(1)
    roster_long = _before_simultaneous(roster_long, ["team_name"], ["prev_roster_set"])

    def _overlap(row):
        if pd.isna(row["prev_roster_set"]):
            return None  # ilk maç -> geçmiş yok
        return len(row["roster_set"] & row["prev_roster_set"])

    roster_long["roster_overlap_prev"] = roster_long.apply(_overlap, axis=1)
    return roster_long


def add_roster_stability(maps: pd.DataFrame) -> pd.DataFrame:
    """Her (match_id, team_name) satırı için, takımın BİR ÖNCEKİ maçındaki kadroyla
    kaç oyuncunun ORTAK olduğunu (0-5) hesaplar -- leakage-free (sadece geçmişe bakar)."""
    roster_long = add_roster_overlap(build_team_roster_long(maps))
    return roster_long[["match_id", "team_name", "roster_overlap_prev"]]


# --------------------------------------------------------------------------- #
# Feature 4: Player Firepower (rolling avg ADR/KAST per player, shifted)
# --------------------------------------------------------------------------- #
def add_player_rolling_form(player_match: pd.DataFrame, window: int) -> pd.DataFrame:
    player_match = player_match.sort_values(["player_id", "datetime", "match_id", "team_id"]).copy()
    grp = player_match.groupby("player_id")
    for col in PERF_STATS:
        player_match[f"{col}_roll"] = grp[col].transform(lambda s: _prior_mean(s, window))
    return _before_simultaneous(player_match, ["player_id"], [f"{c}_roll" for c in PERF_STATS])


def aggregate_team_firepower(player_match_with_roll: pd.DataFrame) -> pd.DataFrame:
    """Her (match_id, team_id) için kadronun ortalama rolling ADR/KAST'ını üretir. (KDDIFF formu
    Faz 3'te çıkarıldı: L1 her walk-forward bloğunda attı.)"""
    team_fp = (
        player_match_with_roll.groupby(["match_id", "team_id"], as_index=False)
        .agg(
            team_adr_form=("adr_roll", "mean"),
            team_kast_form=("kast_roll", "mean"),
            roster_avg_experience=("adr_roll", "count"),  # kaç oyuncunun geçmiş verisi vardı
        )
    )
    return team_fp


# --------------------------------------------------------------------------- #
# Her şeyi maç seviyesinde birleştirip harita satırlarına yayma
# --------------------------------------------------------------------------- #
def assemble_match_level_features(
    matches: pd.DataFrame,
    team_long: pd.DataFrame,
    team_map_long: pd.DataFrame,
    team_fp: pd.DataFrame,
    roster_stability: pd.DataFrame,
    cfg: FeatureConfig,
    player_strength: pd.DataFrame,
) -> pd.DataFrame:
    """team1_* / team2_* olarak maç başına tek satırlık feature tablosu üretir.
    player_strength: (match_id, team_name) başına maç öncesi oyuncu puanı gücü (add_player_ratings)."""

    form_cols = (
        [c for c in team_long.columns if c.startswith("form_")]
        + ["h2h_win_rate", "elo", "opponent_elo", "rest_days", "streak"]
    )
    team_side = team_long[["match_id", "team_name"] + form_cols]

    out = matches[["match_id", "datetime", "tier", "team1_id", "team2_id", "team1", "team2", "team1_match_win"]].copy()

    for side, id_col, name_col in (("team1", "team1_id", "team1"), ("team2", "team2_id", "team2")):
        # Rolling form / H2H: team_name bazlı join (team_id güvenilmez, bkz. yukarıdaki not)
        merged = out[["match_id", name_col]].merge(
            team_side, left_on=["match_id", name_col], right_on=["match_id", "team_name"], how="left"
        )
        for c in form_cols:
            out[f"{side}_{c}"] = merged[c].values

        # Oyuncu puanı gücü (PG): match_id + team_name
        pg = out[["match_id", name_col]].merge(
            player_strength[["match_id", "team_name", "pg"]], left_on=["match_id", name_col],
            right_on=["match_id", "team_name"], how="left", validate="many_to_one"
        )
        out[f"{side}_pg"] = pg["pg"].values

        # Roster stability: match_id + team_name bazlı join
        rs = out[["match_id", name_col]].merge(
            roster_stability, left_on=["match_id", name_col], right_on=["match_id", "team_name"], how="left"
        )
        out[f"{side}_roster_overlap_prev"] = rs["roster_overlap_prev"].values

        # Player firepower: team_id burada sadece AYNI MAÇ içinde team1/team2 tarafını
        # ayırt etmek için kullanılıyor (bu kapsamda güvenli, çünkü çapraz-maç
        # karşılaştırma yapmıyoruz).
        fp = out[["match_id", id_col]].merge(
            team_fp, left_on=["match_id", id_col], right_on=["match_id", "team_id"], how="left"
        )
        for c in ("team_adr_form", "team_kast_form", "roster_avg_experience"):
            out[f"{side}_{c}"] = fp[c].values

    # Map advantage, harita bazlı olduğu için haritalar-seviyesinde birleştirilecek (aşağıda)
    return out


def attach_map_features(maps: pd.DataFrame, match_features: pd.DataFrame, team_map_long: pd.DataFrame, cfg: FeatureConfig) -> pd.DataFrame:
    drop_cols = [c for c in ("tier", "team1_match_win", "team1", "team2") if c in match_features.columns]
    df = maps.merge(match_features.drop(columns=drop_cols), on=["match_id", "datetime"], how="left", suffixes=("", "_mf"))

    for side in ("team1", "team2"):
        key = maps[["match_id", "map_name", side]].rename(columns={side: "team_name"})
        merged = key.merge(team_map_long, on=["match_id", "team_name", "map_name"], how="left")
        df[f"{side}_map_experience"] = merged["map_experience"].values
        df[f"{side}_map_elo"] = merged["map_elo"].values

    df = fill_missing_features(df, cfg.global_prior_win_rate)
    return add_diff_features(df)


def fill_perf_form(df: pd.DataFrame) -> None:
    """Eksik ADR/KAST formunu, o satırın anından kesin önceki bilinen değerlerin medyanıyla doldurur
    (df yerinde değişir). Tüm verinin medyanı geleceği (ve test dönemini) geçmişe sızdırırdı; taraf
    başına ayrı medyan da takım sırasını sonuca sokardı."""
    for stat in PERF_STATS:
        cols = [f"{s}_team_{stat}_form" for s in ("team1", "team2")]
        known = pd.concat([df[["datetime", c]].set_axis(["datetime", "v"], axis=1) for c in cols]).dropna()
        known = known.sort_values("datetime", kind="stable")
        times, values = known["datetime"].to_numpy(), known["v"].to_numpy(float)
        for T in df.loc[df[cols].isna().any(axis=1), "datetime"].unique():
            past = values[:np.searchsorted(times, np.datetime64(T), "left")]
            at = df["datetime"] == T
            df.loc[at, cols] = df.loc[at, cols].fillna(float(np.median(past)) if len(past) else PERF_FORM_START[stat])


def fill_missing_features(df: pd.DataFrame, global_prior_win_rate: float,
                          perf_fill: dict | None = None) -> pd.DataFrame:
    """Geçmişi olmayan takım/eşleşme/oyuncu için eksik değerleri doldurur (df yerinde değişir).

    perf_fill: oyuncu performansı kolonlarının (ADR/KAST formu) doldurma değerleri.
    Verilmezse (eğitim tablosu) satırın anından ÖNCEKİ bilinen değerlerin iki taraf birleşik medyanı
    (fill_perf_form). predict.py model metadata'sındaki değeri verir: aynı medyan, verinin sonu
    itibarıyla (train.firepower_fill_from_table)."""
    # Eksik geçmiş -> global prior ile doldur (soğuk başlangıç / yeni takım problemi)
    fill_cols = [c for c in df.columns if c.endswith(("_win_rate", "form_last5"))]
    for c in fill_cols:
        df[c] = df[c].fillna(global_prior_win_rate)

    count_cols = [c for c in df.columns if c.endswith("_experience")]
    for c in count_cols:
        df[c] = df[c].fillna(0)

    # Oyuncu performans feature'ları için lig ortalaması ile doldurma (soğuk başlangıç)
    if perf_fill is None:
        fill_perf_form(df)
    else:
        for c in (c for c in df.columns if c.endswith(PERF_FORM_SUFFIXES)):
            df[c] = df[c].fillna(perf_fill[c])

    # Yeni takım (hiç Elo geçmişi yok) -> başlangıç Elo'su (1500)
    # Roster overlap eksikse (takımın ilk maçı) -> "tam yeni kadro" varsayımı yerine
    # nötr bir değer: 5 oyuncunun 3'ü aynı kalmış gibi (hafif iyimser bir öncül,
    # aşırı karamsar bir sinyal vermemesi için ortalamaya yakın bir değer seçildi)
    side_fill = (("elo", ELO_INITIAL), ("opponent_elo", ELO_INITIAL), ("rest_days", REST_DAYS_CAP),
                 ("streak", 0.0), ("roster_overlap_prev", ROSTER_OVERLAP_FILL), ("map_elo", ELO_INITIAL))
    for side in ("team1", "team2"):
        for base, value in side_fill:
            col = f"{side}_{base}"
            if col in df.columns:  # tahmin satırında opponent_elo yok
                df[col] = df[col].fillna(value)
    return df


DIFF_BASES = ("form_last5", "team_adr_form", "team_kast_form", "elo", "rest_days", "streak",
              "roster_overlap_prev", "map_elo", "pg")


def add_diff_features(df: pd.DataFrame) -> pd.DataFrame:
    """Fark (diff) kolonları -> modelin doğrudan "kim daha iyi" sinyalini görmesi için.

    Yalnız iki tarafı da tabloda olan kolonların farkı alınır: predict.py takım adı Elo'sunu
    (modelde değil; yalnız src/series.py'nin karşılaştırma ölçütü) hesaplamıyor. Modelin istediği
    bir fark eksik kalırsa predict.py'nin feature_cols seçimi KeyError verir -- sessiz eksik olmaz."""
    for base in DIFF_BASES:
        a, b = f"team1_{base}", f"team2_{base}"
        if a in df.columns and b in df.columns:
            df[f"diff_{base}"] = df[a] - df[b]

    df["diff_h2h_win_rate"] = df["team1_h2h_win_rate"] - 0.5  # zaten team1 perspektifinden simetrik
    return df


# --------------------------------------------------------------------------- #
# Ana pipeline
# --------------------------------------------------------------------------- #
def run(cfg: FeatureConfig) -> pd.DataFrame:
    logger.info("Temiz veri okunuyor: %s", cfg.processed_dir)
    maps = pd.read_parquet(cfg.processed_dir / "maps_clean.parquet")  # eğitim satırları: labeled_maps(maps)
    matches = pd.read_parquet(cfg.processed_dir / "matches_summary.parquet")
    lineups = load_match_lineups(cfg.processed_dir / "match_lineups.parquet")

    logger.info("Oyuncu puanları (PG, oyuncu başına Glicko-1) hesaplanıyor...")
    player_strength, _ = add_player_ratings(matches, maps, lineups)
    logger.info("PG: %d (maç, takım) satırı; kadrosu bilinmeyen (takım adı Elo'suna düşen) taraf: %.1f%%",
                len(player_strength), 100 * (player_strength["pg_known"] == 0).mean())

    # Buradan sonrası takım adı yerine geçmiş anahtarıyla (ad devri / kadro kopması, src/team_history.py);
    # görünen adlar en sonda geri konur
    history = TeamHistory().run(matches, lineups)
    names = maps.set_index("game_id")[["team1", "team2"]]
    matches, maps = history.rename(matches), history.rename(maps)
    player_strength = history.rename(player_strength, ("team_name",))

    logger.info("Team-match long format inşa ediliyor...")
    team_long = build_team_match_long(matches)
    team_long = add_team_form(team_long, cfg.form_windows)
    team_long = add_h2h(team_long)
    team_long = add_elo_ratings(team_long)
    team_long = add_rest_days(team_long)
    team_long = add_streak(team_long)

    logger.info("Team-map long format inşa ediliyor (Map Advantage)...")
    played = labeled_maps(maps)
    team_map_long = build_team_map_match_agg(played)
    team_map_long = add_map_advantage(team_map_long)
    team_map_long = add_map_elo(team_map_long)

    logger.info("Oyuncu performans geçmişi inşa ediliyor (Player Firepower)...")
    player_match = build_player_match_agg(maps)
    player_match = add_player_rolling_form(player_match, cfg.player_form_window)
    team_fp = aggregate_team_firepower(player_match)

    logger.info("Kadro istikrarı (roster stability) hesaplanıyor...")
    roster_stability = add_roster_stability(maps)

    logger.info("Maç-seviyesi feature tablosu birleştiriliyor...")
    match_features = assemble_match_level_features(matches, team_long, team_map_long, team_fp, roster_stability, cfg,
                                                   player_strength)

    logger.info("Feature'lar harita-seviyesi tabloya yayılıyor...")
    final_df = attach_map_features(played, match_features, team_map_long, cfg)
    for side in ("team1", "team2"):
        final_df[side] = final_df["game_id"].map(names[side])

    logger.info("Final feature tablosu: %d satır, %d kolon", *final_df.shape)

    engineered_cols = [c for c in final_df.columns if c.startswith(("team1_form", "team2_form", "diff_", "team1_h2h", "team2_h2h", "team1_map_", "team2_map_", "team1_team_", "team2_team_", "team1_pg", "team2_pg"))]
    logger.info("Üretilen feature kolonları (%d adet):\n%s", len(engineered_cols), "\n".join(engineered_cols))

    nan_check = final_df[engineered_cols].isna().sum()
    remaining_nans = nan_check[nan_check > 0]
    if len(remaining_nans):
        logger.warning("Hâlâ NaN içeren feature kolonları:\n%s", remaining_nans.to_string())
    else:
        logger.info("Tüm feature kolonlarında NaN kalmadı.")

    return final_df


def save(df: pd.DataFrame, output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    path = output_dir / "features_engineered.parquet"
    df.to_parquet(path, index=False, engine="pyarrow")
    logger.info("Kaydedildi -> %s (%.1f MB)", path, path.stat().st_size / 1e6)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="CS2 feature engineering pipeline.")
    parser.add_argument("--processed-dir", type=Path, default=Path("data/processed"))
    parser.add_argument("--output-dir", type=Path, default=Path("data/processed"))
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = FeatureConfig(processed_dir=args.processed_dir, output_dir=args.output_dir)
    df = run(cfg)
    save(df, cfg.output_dir)


if __name__ == "__main__":
    main()