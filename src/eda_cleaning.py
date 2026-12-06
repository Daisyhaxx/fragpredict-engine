"""
src/eda_cleaning.py
--------------------
CS2 Pro Matches veri seti (cs2_all_tiers_games.csv + tier dosyaları + teams/players/
tournaments referans tabloları) için EDA ve veri temizleme pipeline'ının ilk aşaması.

VERİ SETİ HAKKINDA KRİTİK NOTLAR (EDA sırasında keşfedildi):
    1. cs2_all_tiers_games.csv = tier1 + tier2 + tier3 dosyalarının birleşimidir.
       Bu üç dosya match_id bazında birbirini dışlar (kesişim yok). Bu yüzden
       tier bilgisini ayrı dosyalardan çıkarıp ana tabloya bir kolon olarak
       geri ekliyoruz -> modelin "rakip seviyesi" sinyalini öğrenebilmesi için.

    2. `is_total` kolonu satır granülaritesini belirler:
         - is_total == False -> GERÇEKTEN OYNANMIŞ harita satırı (skor + oyuncu stat'ları dolu)
         - is_total == True  -> maç özeti / oynanmamış harita placeholder'ı (skor 0-0,
           oyuncu stat'ı yok). Eğitim için KULLANILAMAZ, filtrelenir.

    3. `team1_win` kolonu maç bazlı DEĞİL, harita bazlıdır (Bo3/Bo5 maçlarda satırdan
       satıra değişir). Ancak score1_game/score2_game ile tutarsız olabiliyor: 2026Q2'den
       itibaren haritaların ~%18'inde bu kolon harita yerine SERİ kazananını gösteriyor
       (toplamda ~%4; harita skorları ise seri skorlarıyla tutarlı). Bu yüzden nihai hedef
       değişkeni ham kolondan değil, skorlardan yeniden türetiyoruz:
       team1_map_win = score1_game > score2_game.

    4. *** ÖNEMLİ DÜZELTME (ilk EDA'da yanlış varsayılmıştı) ***
       team_id bu veri setinde İSTİKRARLI bir takım kimliği DEĞİLDİR — aynı takım
       (ör. Natus Vincere) yüzlerce maçında onlarca farklı team_id ile görünüyor
       (muhtemelen kaynağın etkinlik/kadro bazlı iç kaydı). Buna karşın player_id
       oyuncu bazında tamamen stabildir. Bu yüzden takım bazlı rolling feature'larda
       (form, map advantage, H2H) grup anahtarı team_id DEĞİL, takım İSMİ olmalı;
       oyuncu bazlı feature'larda (firepower) ise player_id güvenle kullanılabilir.

    5. Haritaların oynanma sırası game_id sırasıdır: 3 harita oynanan Bo3'lerin ~%98,5'inde
       ilk iki harita 1-1 bitiyor (1. ve 2. harita pick, 3. harita decider). 2-0 biten bir
       Bo3'ün OYNANMAYAN decider'ı, is_total satırında map_name dolu ve skor 0-0 olarak
       duruyor (2026 3. çeyreğinden itibaren bu kayıt veri setinde yok).

    6. Takım adının yazımı değişebiliyor ("BetBoom Team" -> Mart 2026'dan beri "BETBOOM TEAM").
       Ad grup anahtarı olduğu için (not 4) bu, takımın geçmişini sıfırlıyordu; yalnız yazım farkı
       olan adlar temizliğin başında birleştiriliyor (bkz. unify_team_spellings).

    7. Kaynak hataları kuralla düzeltiliyor, gerçek değeri veriden çıkmayan alan boş bırakılıyor:
       tekrarlı oyuncu id'si (fix_player_ids), berabere seri ve bestOf (fix_series), geçersiz harita
       skoru ve kopya istatistik (build_map_level_table). Not 2'nin istisnası: ~420 oynanmış haritanın
       adı ve skoru yalnız is_total satırında duruyor (recover_total_maps).

Çıktılar:
    - data/processed/maps_clean.parquet     -> harita bazlı (bir satır = bir oynanan harita)
                                                 Bu, feature engineering ve model eğitimi
                                                 için ANA tablo olacak. Adı (map_name) ya da
                                                 galibi (team1_map_win) boş satırlar yalnız oyuncu
                                                 formu, kadro ve puan içindir; eğitime girmez
                                                 (pipeline.labeled_maps).
    - data/processed/matches_summary.parquet -> maç bazlı özet (bir satır = bir maç)
                                                 H2H ve maç-seviyesi rolling feature'lar için.
    - data/processed/match_veto.parquet      -> maç bazlı harita seçimi (bir satır = bir maç):
                                                 oynanma sırası, decider, o tarihteki harita
                                                 havuzu ve veri bütünlüğü durumu. Veto
                                                 (harita tahmin) modeli için.
    - data/processed/match_lineups.parquet   -> maç başına kadro (bir satır = bir maçta bir
                                                 takım): oyuncu id'leri. Oyuncu bazlı güç puanı
                                                 (src/player_rating.py) için.

Kullanım:
    python -m src.eda_cleaning --raw-dir data/raw --output-dir data/processed
"""

from __future__ import annotations

import argparse
import logging
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("eda_cleaning")


# --------------------------------------------------------------------------- #
# Konfigürasyon
# --------------------------------------------------------------------------- #
@dataclass
class CleaningConfig:
    raw_dir: Path
    output_dir: Path

    all_tiers_file: str = "cs2_all_tiers_games.csv"
    tier_files: dict = None  # __post_init__'te doldurulacak
    teams_file: str = "teams.csv"
    players_file: str = "players.csv"
    tournaments_file: str = "tournaments.csv"

    min_valid_date: str = "2018-01-01"

    # Harita havuzu yeniden kurulumu (bkz. reconstruct_map_pool_runs)
    pool_size: int = 7
    pool_run_gap_days: int = 60

    def __post_init__(self):
        if self.tier_files is None:
            self.tier_files = {
                "tier1": "cs2_tier1_games.csv",
                "tier2": "cs2_tier2_games.csv",
                "tier3": "cs2_tier3_games.csv",
            }


# --------------------------------------------------------------------------- #
# Yükleme
# --------------------------------------------------------------------------- #
def load_csv(path: Path) -> pd.DataFrame:
    if not path.exists():
        logger.error("Dosya bulunamadı: %s", path)
        sys.exit(1)
    return pd.read_csv(path, low_memory=False)


def load_all_sources(cfg: CleaningConfig) -> dict[str, pd.DataFrame]:
    logger.info("Ham dosyalar okunuyor: %s", cfg.raw_dir)
    data = {
        "games": load_csv(cfg.raw_dir / cfg.all_tiers_file),
        "teams": load_csv(cfg.raw_dir / cfg.teams_file),
        "players": load_csv(cfg.raw_dir / cfg.players_file),
        "tournaments": load_csv(cfg.raw_dir / cfg.tournaments_file),
    }
    for tier_name, fname in cfg.tier_files.items():
        data[tier_name] = load_csv(cfg.raw_dir / fname)

    logger.info("games: %d satır, %d kolon", *data["games"].shape)
    logger.info("teams: %d satır | players: %d satır | tournaments: %d satır",
                len(data["teams"]), len(data["players"]), len(data["tournaments"]))
    return data


# --------------------------------------------------------------------------- #
# Tier etiketleme
# --------------------------------------------------------------------------- #
def attach_tier_label(games: pd.DataFrame, cfg: CleaningConfig, data: dict) -> pd.DataFrame:
    """match_id -> tier eşlemesini tier1/tier2/tier3 dosyalarından çıkarır."""
    tier_map: dict[int, str] = {}
    for tier_name in cfg.tier_files:
        ids = data[tier_name]["match_id"].unique()
        overlap = set(ids) & set(tier_map.keys())
        if overlap:
            logger.warning("%d match_id birden fazla tier dosyasında bulundu.", len(overlap))
        tier_map.update({mid: tier_name for mid in ids})

    games["tier"] = games["match_id"].map(tier_map)
    unmatched = games["tier"].isna().sum()
    if unmatched:
        logger.warning("%d satır hiçbir tier dosyasıyla eşleşmedi -> 'unknown' etiketlenecek.", unmatched)
        games["tier"] = games["tier"].fillna("unknown")

    logger.info("Tier dağılımı:\n%s", games["tier"].value_counts().to_string())
    return games


# --------------------------------------------------------------------------- #
# Takım adı yazımı
# --------------------------------------------------------------------------- #
SPELLING_LINEUP_MIN = 4  # kadro kanıtı sayılan en az bilinen oyuncu
SPELLING_CORE_MIN = 3    # yazım değişirken ortak kalması gereken oyuncu (team_identity core_min ile aynı)


def _spelling_conflict(rows: pd.DataFrame, names: list[str]) -> str | None:
    """Aynı yazım anahtarlı adlar aynı takım olamıyorsa nedeni, olabiliyorsa None.
    rows: bu adların (match_id, datetime, team, players, n) satırları."""
    if (rows.groupby(["match_id", "side"])["team"].first().groupby(level=0).size() > 1).any():
        return "birbirlerine karşı oynamışlar"
    by_time = rows.groupby("datetime")
    if ((by_time["match_id"].nunique() > 1) & (by_time["team"].nunique() > 1)).any():
        return "aynı anda ayrı maçlarda oynamışlar"
    full = rows[rows["n"] >= SPELLING_LINEUP_MIN].sort_values(["datetime", "match_id"], kind="mergesort")
    if set(full["team"]) != set(names):
        return "bir yazımın kadrosu bilinmiyor"
    seq = list(zip(full["team"], full["players"]))
    if any(a != b and len(set(pa) & set(pb)) < SPELLING_CORE_MIN for (a, pa), (b, pb) in zip(seq, seq[1:])):
        return f"yazım değişirken kadroda {SPELLING_CORE_MIN} ortak oyuncu yok"
    return None


def unify_team_spellings(games: pd.DataFrame) -> pd.DataFrame:
    """Yalnız yazımı (büyük/küçük harf, boşluk) farklı olan takım adlarını EN SON kullanılan yazımda
    birleştirir. team1/team2 güncel yazım olur; ham yazım team1_raw/team2_raw'da kalır (eski yazımla
    gelen istekler için, bkz. src/team_identity.py).

    Yazım benzerliği yetmez, kadro kanıtı da gerekir (bkz. _spelling_conflict): yazımın her
    değişiminde önceki ve sonraki kadronun en az 3 oyuncusu ortak olmalı; adlar birbirine karşı ya da
    aynı anda ayrı maçlarda oynamamış olmalı. Kanıt yoksa ya da çelişiyorsa adlar ayrı kalır ve uyarı
    loglanır. team_id kanıt olarak kullanılmaz: maçtan maça değişiyor (not 4)."""
    games = games.assign(**{f"{s}_raw": games[s] for s in SIDES})
    by_key: dict[str, set] = {}
    for name in pd.unique(games[list(SIDES)].to_numpy().ravel()):
        if pd.notna(name):
            by_key.setdefault("".join(name.casefold().split()), set()).add(name)
    groups = [sorted(g) for g in by_key.values() if len(g) > 1]
    if not groups:
        return games

    long = _side_lineups(games)  # önce team1 satırları, sonra team2
    long["side"] = np.repeat(SIDES, len(games))
    long["datetime"] = np.tile(pd.to_datetime(games["datetime"], format="mixed", errors="coerce"), len(SIDES))
    renames = {}
    for names in groups:
        rows = long[long["team"].isin(names)]
        conflict = _spelling_conflict(rows, names)
        if conflict:
            logger.warning("Yazımı benzer takım adları birleştirilmedi (%s): %s", conflict, ", ".join(names))
            continue
        last = rows.groupby("team")["datetime"].max()
        current = max(names, key=lambda n: (last[n], n))
        renames.update({n: current for n in names if n != current})
        logger.info("Takım adı yazımı birleştirildi: %s -> %s", ", ".join(n for n in names if n != current), current)
    for s in SIDES:
        games[s] = games[s].replace(renames)
    return games


# --------------------------------------------------------------------------- #
# Kaynak hataları
# --------------------------------------------------------------------------- #
PLAYER_STATS = ("kills", "deaths", "assists", "adr", "kast", "kddiff")
PLAYER_ID_WINDOW_DAYS = 30  # iki tarafta yazılı oyuncunun hangi takımda oynadığına bakılan komşu maçlar


def _player_cols(suffixes: tuple, sides: tuple = ("team1", "team2")) -> list[str]:
    """Oyuncu kolonları; "" son eki oyuncu adı (team1_player1)."""
    return [f"{s}_player{p}" + (f"_{x}" if x else "") for s in sides for p in range(1, 6) for x in suffixes]


def valid_map_score(df: pd.DataFrame) -> pd.Series:
    """Bitmiş bir CS2 haritasının skoru mu: 13-(0..11) ya da uzatma 16-(12..14), 19-(15..17), ..."""
    hi, lo = df[["score1_game", "score2_game"]].max(axis=1), df[["score1_game", "score2_game"]].min(axis=1)
    return ((hi == 13) & (lo <= 11)) | ((hi >= 16) & ((hi - 16) % 3 == 0) & (hi - lo).between(2, 4))


def _map_win(df: pd.DataFrame) -> pd.Series:
    """team1 haritayı aldı mı (1/0); skor yoksa ya da eşitse NaN."""
    diff = df["score1_game"] - df["score2_game"]
    return (diff > 0).astype(float).where(diff.notna() & (diff != 0))


def _map_tally(df: pd.DataFrame) -> pd.DataFrame:
    """Maç başına harita galibiyetleri (team1 / team2), galibi bilinen satırlardan."""
    g = df.groupby("match_id")["team1_map_win"]
    return pd.DataFrame({"w1": g.sum(), "w2": g.count() - g.sum()})


def fix_player_ids(games: pd.DataFrame) -> pd.DataFrame:
    """Aynı satırda iki kez yazılmış oyuncu id'leri.
        aynı tarafta   -> ikinci slot (id + istatistik) boşaltılır
        iki tarafta    -> oyuncunun 30 gün içindeki önceki VE sonraki maçı aynı takımdaysa o tarafta
                          kalır; değilse hangi takımda oynadığı bilinmiyor, iki taraftan da silinir
    Yalnız kadrolara bakar (maç sonucu kullanılmaz)."""
    games = games.copy()
    when = pd.to_datetime(games["datetime"], format="mixed", errors="coerce")

    def clear(i, side, slot):
        games.loc[i, _player_cols(("", "id") + PLAYER_STATS, (side,))[slot * 8:slot * 8 + 8]] = np.nan

    ids = {s: games[PLAYER_ID_COLS[s]].to_numpy(float) for s in SIDES}
    n_same, clash = 0, []
    for k, i in enumerate(games.index):
        seen = {}
        for s in SIDES:
            for slot, pid in enumerate(ids[s][k]):
                if np.isnan(pid):
                    continue
                if (s, pid) in seen:
                    clear(i, s, slot)
                    n_same += 1
                    continue
                seen[s, pid] = slot
        clash += [(k, pid) for s, pid in seen if s == SIDES[0] and (SIDES[1], pid) in seen]

    n_kept = 0
    if clash:
        clash_matches = {(games["match_id"].iat[k], pid) for k, pid in clash}
        long = pd.concat([pd.DataFrame({"pid": ids[s][:, j], "team": games[s].to_numpy(), "when": when.to_numpy(),
                                        "match_id": games["match_id"].to_numpy()}) for s in SIDES for j in range(5)])
        long = long[[(m, p) not in clash_matches for m, p in zip(long["match_id"], long["pid"])]].sort_values("when", kind="stable")
        for k, pid in clash:
            i, t, window = games.index[k], when.iat[k], pd.Timedelta(days=PLAYER_ID_WINDOW_DAYS)
            h = long[(long["pid"] == pid) & ((long["when"] - t).abs() <= window)]
            near = list(h.loc[h["when"] < t, "team"].iloc[-1:]) + list(h.loc[h["when"] > t, "team"].iloc[:1])
            owner = near[0] if len(near) == 2 and near[0] == near[1] else None
            n_kept += owner in (games.at[i, "team1"], games.at[i, "team2"])
            for s in SIDES:
                if games.at[i, s] != owner or owner is None:
                    for slot in np.flatnonzero(ids[s][k] == pid):
                        clear(i, s, slot)
    logger.info("Oyuncu id'si: aynı tarafta tekrar %d slot boşaltıldı; iki tarafta yazılı %d satır "
                "(%d tanesinde takımı kesin, kalanı iki taraftan silindi).", n_same, len(clash), n_kept)
    return games


def fix_series(games: pd.DataFrame) -> pd.DataFrame:
    """Seri düzeyindeki hatalar.
        berabere skor -> Bo3/Bo5'te haritalar tek bir galip gösteriyorsa seri skoru haritalardan
                         (göstermiyorsa skor kalır, kazanan bilinmiyor: bkz. build_match_summary_table)
        bestOf        -> 1 ya da boş ama skor 2-0 / 2-1: Bo3"""
    games = games.copy()
    need = games["bestOf"].map({3: 2, 5: 3})
    tie = games["score1_match"].notna() & (games["score1_match"] == games["score2_match"])
    own = games[tie & (games["is_total"] == False) & valid_map_score(games)]  # noqa: E712
    tally = _map_tally(own.assign(team1_map_win=_map_win(own))).reindex(games["match_id"]).set_index(games.index)
    fix = tie & (tally.max(axis=1) == need) & (tally.min(axis=1) < need)
    games.loc[fix, ["score1_match", "score2_match"]] = tally[fix].to_numpy()

    hi, lo = games[["score1_match", "score2_match"]].max(axis=1), games[["score1_match", "score2_match"]].min(axis=1)
    bo3 = (games["bestOf"].isna() | (games["bestOf"] == 1)) & (hi == 2) & (lo < 2)
    games.loc[bo3, "bestOf"] = 3
    n = games["match_id"].where(tie).nunique()
    logger.info("Berabere yazılmış %d seri: %d tanesinin skoru haritalardan düzeltildi. bestOf düzeltilen maç: %d",
                n, games["match_id"].where(fix).nunique(), games["match_id"].where(bo3).nunique())
    return games


def check_map_scores(df: pd.DataFrame) -> pd.DataFrame:
    """Geçersiz harita skoru (ör. "0-1"): maçın harita dökümü seri skoruna tam uyuyorsa galip doğrudur,
    yalnız skor boşaltılır (round farkı bilinmiyor); uymuyorsa galip de bilinmiyor sayılır."""
    df = df.copy()
    bad = df["team1_map_win"].notna() & ~valid_map_score(df)
    tally = _map_tally(df).reindex(df["match_id"]).set_index(df.index)
    proven = (tally["w1"] == df["score1_match"]) & (tally["w2"] == df["score2_match"])
    df.loc[bad, ["score1_game", "score2_game"]] = np.nan
    df.loc[bad & ~proven, "team1_map_win"] = np.nan
    logger.info("Geçersiz harita skoru: %d (%d tanesinin galibi de bilinmiyor).", bad.sum(), (bad & ~proven).sum())
    return df


def drop_copied_stats(df: pd.DataFrame) -> pd.DataFrame:
    """Aynı maçın iki haritasında on oyuncunun istatistikleri birebir aynıysa biri kopyadır; hangisi
    olduğu bilinmediği için ikisinin de istatistiği boşaltılır (skor kalır)."""
    df = df.copy()
    stats = _player_cols(PLAYER_STATS)
    copied = df.duplicated(["match_id"] + stats, keep=False) & (df[_player_cols(("adr",))].notna().sum(axis=1) >= 6)
    df.loc[copied, stats] = np.nan
    logger.info("Kopya istatistik: %d haritanın oyuncu istatistiği boşaltıldı.", copied.sum())
    return df


def recover_total_maps(df: pd.DataFrame, games: pd.DataFrame) -> pd.DataFrame:
    """Kendi satırı olmayan, adı ve skoru yalnız is_total satırında duran oynanmış haritalar.

    Şart: geçerli skor, harita o maçta zaten yok, galibiyet seri skoruna sığıyor. is_total satırındaki
    istatistikler SERİ toplamı olduğu için alınmaz; kadro maçın kendi satırından (yoksa is_total'den).
    Haritanın oynanma sırası bilinmiyor -> veto tablosuna girmez. game_id: is_total satırınınki (negatif)."""
    t = games[(games["is_total"] == True) & games["map_name"].notna() & valid_map_score(games)].copy()  # noqa: E712
    t["map_name"] = t["map_name"].str.strip().str.title()
    t["datetime"] = pd.to_datetime(t["datetime"], format="mixed", errors="coerce")
    t["team1_map_win"] = _map_win(t)
    t = t[t["datetime"].notna()].drop_duplicates("match_id")
    tally = _map_tally(df).reindex(t["match_id"]).fillna(0).set_index(t.index)
    fits = (tally["w1"] + t["team1_map_win"] <= t["score1_match"]) & (tally["w2"] + 1 - t["team1_map_win"] <= t["score2_match"])
    played = set(zip(df["match_id"], df["map_name"]))
    new = np.array([k not in played for k in zip(t["match_id"], t["map_name"])], dtype=bool)
    t = t[fits & new]
    if t.empty:
        return df

    t = t.assign(recovered=True, is_total=False)
    t[_player_cols(PLAYER_STATS)] = np.nan
    cols = _player_cols(("", "id"))
    own = df.sort_values(["match_id", "game_id"]).drop_duplicates("match_id").set_index("match_id")[cols]
    has_own = t["match_id"].isin(own.index)
    t.loc[has_own, cols] = own.loc[t.loc[has_own, "match_id"]].to_numpy()
    logger.info("is_total satırından kurtarılan harita: %d", len(t))
    return pd.concat([df, t[df.columns]], ignore_index=True)


# --------------------------------------------------------------------------- #
# Harita (map) seviyesi temizlik — ANA eğitim tablosu
# --------------------------------------------------------------------------- #
def build_map_level_table(games: pd.DataFrame, cfg: CleaningConfig) -> pd.DataFrame:
    logger.info("--- Harita (map) seviyesi tablo inşa ediliyor ---")

    df = games[games["is_total"] == False].drop(columns=[f"{s}_raw" for s in SIDES])  # noqa: E712 (pandas bool mask netliği için)
    logger.info("is_total==False filtresi sonrası: %d satır", len(df))

    named = df[["map_name", "score1_game", "score2_game"]].notna().all(axis=1)
    has_stats = df[_player_cols(("adr",))].notna().any(axis=1)
    logger.info("Adı ya da skoru eksik %d harita: %d tanesi oyuncu istatistiği için tutuldu, kalanı atıldı.",
                (~named).sum(), (~named & has_stats).sum())
    df = df[named | has_stats].copy()

    df["datetime"] = pd.to_datetime(df["datetime"], format="mixed", errors="coerce")
    before = len(df)
    df = df[df["datetime"].notna() & (df["datetime"] >= cfg.min_valid_date)]
    logger.info("Geçersiz/çok eski tarih nedeniyle %d satır atıldı.", before - len(df))

    before = len(df)
    df = df.drop_duplicates(subset=["match_id", "game_id"], keep="first")
    logger.info("Duplicate (match_id, game_id) nedeniyle %d satır atıldı.", before - len(df))
    df["map_name"] = df["map_name"].str.strip().str.title()

    # Hedef değişken: HAM team1_win yerine skordan yeniden türetilmiş, güvenilir versiyon
    df["team1_map_win"] = _map_win(df)
    labeled = df["team1_map_win"].notna()
    inconsistent = (labeled & (df["team1_map_win"] != df["team1_win"])).sum()
    logger.info(
        "Ham 'team1_win' ile skordan türetilen hedef arasında %d satırda (%0.2f%%) tutarsızlık "
        "bulundu -> güvenilir olan skor-türevi hedef kullanılacak.",
        inconsistent, 100 * inconsistent / max(labeled.sum(), 1),
    )
    df = check_map_scores(df)
    df = drop_copied_stats(df)
    df["recovered"] = False
    df = recover_total_maps(df, games)

    df = df.sort_values(["datetime", "match_id", "game_id"], kind="stable").reset_index(drop=True)

    # Oyuncu stat kolonlarındaki eksiklik oranını raporla (sub/eksik veri senaryoları)
    player_stat_cols = [c for c in df.columns if any(
        c.endswith(suffix) for suffix in ("_kills", "_deaths", "_assists", "_adr", "_kast", "_kddiff")
    )]
    missing_pct = df[player_stat_cols].isna().mean().sort_values(ascending=False) * 100
    logger.info("Oyuncu istatistik kolonlarında en yüksek eksiklik (ilk 6):\n%s",
                missing_pct.head(6).to_string())
    df["team1_missing_p5"] = df["team1_player5"].isna().astype(int)
    df["team2_missing_p5"] = df["team2_player5"].isna().astype(int)

    logger.info("Harita seviyesi final tablo: %d satır, tarih aralığı %s -> %s",
                len(df), df["datetime"].min().date(), df["datetime"].max().date())
    logger.info("Sınıf dengesi (team1_map_win):\n%s",
                df["team1_map_win"].value_counts(normalize=True).round(3).to_string())

    return df


# --------------------------------------------------------------------------- #
# Maç seviyesi özet tablo — H2H ve seri-bazlı feature'lar için
# --------------------------------------------------------------------------- #
def build_match_summary_table(games: pd.DataFrame) -> pd.DataFrame:
    logger.info("--- Maç seviyesi özet tablo inşa ediliyor ---")

    const_cols = [
        "match_id", "tournament", "team1_id", "team1", "team2_id", "team2",
        "score1_match", "score2_match", "bestOf", "datetime", "tier",
        "team1_raw", "team2_raw",  # ham yazım (bkz. unify_team_spellings)
    ]
    summary = (
        games.sort_values(["is_total", "match_id", "game_id"], kind="stable")  # False önce gelsin, ilk kayıt daha güvenilir olsun
        .groupby("match_id", as_index=False)[const_cols[1:]]
        .first()
    )
    summary["datetime"] = pd.to_datetime(summary["datetime"], format="mixed", errors="coerce")
    summary = summary.dropna(subset=["datetime", "score1_match", "score2_match"])
    # Berabere yazılmış (kazananı bilinmeyen) seri: boş -- form, seri, Elo ve H2H bu maçı saymaz
    summary["team1_match_win"] = (summary["score1_match"] > summary["score2_match"]).astype(float).where(
        summary["score1_match"] != summary["score2_match"])
    summary = summary.sort_values(["datetime", "match_id"], kind="stable").reset_index(drop=True)

    logger.info("Maç seviyesi tablo: %d benzersiz maç", len(summary))
    return summary


# --------------------------------------------------------------------------- #
# Maç başına kadro -- oyuncu bazlı güç puanı için
# --------------------------------------------------------------------------- #
SIDES = ("team1", "team2")
PLAYER_ID_COLS = {s: [f"{s}_player{p}_id" for p in range(1, 6)] for s in SIDES}


def _lineup_ids(rows) -> list[tuple]:
    """Satır başına bilinen oyuncu id'leri: sıralı, tekrarsız (eksik id atlanır)."""
    return [tuple(sorted({int(x) for x in r if pd.notna(x)})) for r in rows]


def _side_lineups(df: pd.DataFrame) -> pd.DataFrame:
    """Her satırın iki tarafı için (match_id, team, players, n)."""
    out = []
    for s in SIDES:
        sub = df[["match_id", s] + PLAYER_ID_COLS[s]]
        out.append(pd.DataFrame({"match_id": sub["match_id"].to_numpy(), "team": sub[s].to_numpy(),
                                 "players": _lineup_ids(sub[PLAYER_ID_COLS[s]].to_numpy())}))
    out = pd.concat(out, ignore_index=True)
    out["n"] = out["players"].map(len)
    return out


def build_match_lineups(games: pd.DataFrame, map_df: pd.DataFrame, match_df: pd.DataFrame) -> pd.DataFrame:
    """Maç özetindeki her (match_id, takım adı) için sahaya çıkan kadro.

    Kaynak sırası:
        1. maps_clean'de maçın İLK harita satırı (kendi satırları arasında en küçük game_id). Kadro haritalar arasında
           değişmiyor; ilk harita, serinin sonraki haritaları eksik olsa da aynı kalır.
        2. Harita satırı yoksa (ya da ilk satırda hiç id yoksa) ham verinin is_total satırı:
           o maçta o takım için en çok id'si olan satır (eşitlikte dosyadaki ilk satır).
           Haritası olmayan maçların ~%75'inde kadro burada duruyor.
    Anahtar takım ADI (team_id güvenilmez, bkz. not 4); taraf değil -- takımlar yer
    değiştirse de kadro aynı. Kadro maç öncesi bilinen bilgidir; maçın sonucu ya da
    istatistikleri okunmaz.

    Kolonlar: match_id, team, players (sıralı id listesi; bilinmiyorsa boş), n_known,
    source ('map' | 'raw' | 'none').
    """
    logger.info("--- Maç kadroları (match_lineups) inşa ediliyor ---")
    first = map_df.sort_values(["match_id", "recovered", "game_id"]).drop_duplicates("match_id", keep="first")
    from_maps = _side_lineups(first).rename(columns={"players": "p_map", "n": "n_map"})

    totals = _side_lineups(games[games["is_total"] == True])  # noqa: E712
    totals = (totals.sort_values(["match_id", "team", "n"], ascending=[True, True, False], kind="mergesort")
              .drop_duplicates(["match_id", "team"], keep="first")
              .rename(columns={"players": "p_raw", "n": "n_raw"}))

    base = pd.concat([match_df[["match_id", s]].rename(columns={s: "team"}) for s in SIDES], ignore_index=True)
    base = base.merge(from_maps, on=["match_id", "team"], how="left").merge(totals, on=["match_id", "team"], how="left")
    has_map = (base["n_map"].fillna(0) > 0).to_numpy()
    has_raw = (base["n_raw"].fillna(0) > 0).to_numpy()
    base["players"] = [list(pm) if hm else (list(pr) if hr else [])
                       for pm, pr, hm, hr in zip(base["p_map"], base["p_raw"], has_map, has_raw)]
    base["source"] = np.where(has_map, "map", np.where(has_raw, "raw", "none"))
    base["n_known"] = base["players"].map(len)
    out = base[["match_id", "team", "players", "n_known", "source"]]

    logger.info("Kadro kaynağı:\n%s", out["source"].value_counts().to_string())
    logger.info("En az 4 oyuncusu bilinen taraf: %.1f%%", 100 * (out["n_known"] >= 4).mean())
    return out


# --------------------------------------------------------------------------- #
# Harita seçimi (veto) tablosu -- harita tahmin modeli için
# --------------------------------------------------------------------------- #
def reconstruct_map_pool_runs(map_df: pd.DataFrame, gap_days: int, pool_size: int = 7) -> pd.DataFrame:
    """Her haritanın aktif havuzda olduğu dönemleri oynanma geçmişinden çıkarır.

    Bir haritanın ardışık iki oynanışı arasında `gap_days`'ten uzun bir boşluk varsa
    harita o arada havuz dışıdır (ör. Overpass 2024-05'te çıkıp 2025-07'de geri döndü).
    Havuz değişimleri veride keskin: dönemlerin dışında kalan günlerin neredeyse hepsi
    değişim haftaları.

    Neden "son 60 gün" penceresi değil: geçmişe bakan bir pencere, her değişimden sonra
    ~60 gün boyunca hem çıkan hem giren haritayı sayıyor (8 harita) ve maçların ~%22'sinde
    havuz yanlış çıkıyordu. Havuz değişimleri önceden duyurulan, maç öncesinde herkesin
    bildiği bir bilgi -- dönemi tüm veriden kurmak maç sonucu sızdırmaz.

    İki düzeltme: (1) havuzdan çıkan haritanın tek tük geç oynanışı (eski havuzla süren küçük
    turnuva) dönemini uzatmasın: giren harita çakışmada en az 5 kat çok oynandıysa çıkanın dönemi
    girenin ilk gününden önce biter. (2) Verinin ilk/son günü oynanmamış harita havuz dışı sayılmasın.
    """
    gap = pd.Timedelta(days=gap_days)
    runs = []
    for map_name, dates in map_df.groupby("map_name")["datetime"]:
        dates = dates.sort_values().reset_index(drop=True)
        start = prev = dates.iloc[0]
        for dt in dates.iloc[1:]:
            if dt - prev > gap:
                runs.append((map_name, start, prev))
                start = dt
            prev = dt
        runs.append((map_name, start, prev))
    runs = pd.DataFrame(runs, columns=["map_name", "start", "end"]).sort_values("start").reset_index(drop=True)

    for new in list(runs.itertuples()):
        if len(map_pool_on(runs, new.start)) <= pool_size:
            continue
        for old in list(runs.itertuples()):
            if not (old.start < new.start <= old.end < new.end and old.end - new.start <= gap):
                continue
            both = map_df[map_df["datetime"].between(new.start, old.end)]["map_name"].value_counts()
            if both[new.map_name] >= 5 * both[old.map_name]:
                runs.loc[old.Index, "end"] = new.start.normalize() - pd.Timedelta(1, "ns")

    first, last = map_df["datetime"].min(), map_df["datetime"].max()
    for col, edge in (("start", first), ("end", last)):
        order = (runs[col] - edge).abs().sort_values(kind="stable")
        for i in order.index[:pool_size]:
            if len(map_pool_on(runs, edge)) < pool_size and order[i] <= gap:
                runs.loc[i, col] = edge
    return runs


def map_pool_on(runs: pd.DataFrame, when: pd.Timestamp) -> list[str]:
    """`when` gününde aktif olan haritalar (gün bazında, dönem uçları dahil)."""
    day = when.normalize()
    active = runs[(runs["start"].dt.normalize() <= day) & (runs["end"].dt.normalize() >= day)]
    return sorted(active["map_name"].unique())


def _series_status(best_of: float, score1: float, score2: float, wins: list[int]) -> str:
    """Oynanan haritaların seri skoruyla tutarlılığı. 'ok' dışındaki her değer, maçın
    harita SIRASININ ya da KÜMESİNİN güvenilmez olduğunu söyler."""
    n = len(wins)
    if best_of == 1:
        return "ok" if n == 1 else "bo1_extra_maps"
    need = {3: 2, 5: 3}.get(best_of)
    if need is None:
        return "bad_best_of"
    if max(score1, score2) != need or min(score1, score2) >= need:
        return "bad_series_score"
    if n != score1 + score2:
        return "missing_maps" if n < score1 + score2 else "extra_maps"
    if (sum(wins), n - sum(wins)) != (score1, score2):
        return "tally_mismatch"
    won = lost = 0
    for w in wins[:-1]:  # seri son haritadan önce bitmiş olamaz
        won, lost = won + w, lost + (1 - w)
        if need in (won, lost):
            return "order_conflict"
    return "ok"


def build_match_veto_table(games: pd.DataFrame, map_df: pd.DataFrame, match_df: pd.DataFrame,
                           cfg: CleaningConfig) -> pd.DataFrame:
    """Her maç için hangi haritaların hangi sırayla oynandığını, decider'ı ve maç
    tarihindeki harita havuzunu tek satırda toplar.

    Kolonlar:
        map_order       -> oynanan haritalar, oynanma sırasıyla (game_id)
        decider         -> Bo1: oynanan harita | Bo3: 3. harita | Bo5: 5. harita. Seri
                           decider'dan önce bittiyse ham verideki oynanmamış harita kaydı
                           (is_total satırı, skor 0-0); kayıt yoksa None.
        decider_played  -> decider gerçekten oynandı mı (None: decider bilinmiyor)
        map_pool        -> maç günündeki aktif havuz (bkz. reconstruct_map_pool_runs)
        veto_status     -> 'ok' ya da maçın veto modelinde neden kullanılamayacağı

    Banlar ve haritayı hangi takımın seçtiği veride yok; veto modeli bunları bilinmeyen
    değişken olarak ele alıyor.
    """
    logger.info("--- Harita seçimi (veto) tablosu inşa ediliyor ---")
    # Sırası bilinen, adı ve galibi belli haritalar
    map_df = map_df[map_df["map_name"].notna() & map_df["team1_map_win"].notna() & ~map_df["recovered"]]
    runs = reconstruct_map_pool_runs(map_df, cfg.pool_run_gap_days, cfg.pool_size)
    logger.info("Harita havuzu dönemleri:\n%s", runs.assign(
        start=runs["start"].dt.date, end=runs["end"].dt.date).to_string(index=False))

    seq = (map_df.sort_values(["match_id", "game_id"])
           .groupby("match_id").agg(map_order=("map_name", list), wins=("team1_map_win", list)))

    # Oynanmamış harita kayıtları: is_total satırında map_name dolu ve skor 0-0. Skoru
    # dolu olanlar oynanmış ama kendi satırı olmayan haritalar (recover_total_maps); sıraları
    # bilinmediği için o maçlar 'missing_maps' durumuna düşüyor.
    ph = games[(games["is_total"] == True) & games["map_name"].notna()].copy()  # noqa: E712
    ph = ph[(ph["score1_game"] == 0) & (ph["score2_game"] == 0)]
    ph["map_name"] = ph["map_name"].astype(str).str.strip().str.title()
    unplayed = ph.drop_duplicates("match_id").set_index("match_id")["map_name"]

    rows = []
    for m in match_df.itertuples(index=False):
        order = seq["map_order"].get(m.match_id, [])
        wins = seq["wins"].get(m.match_id, [])
        best_of = m.bestOf
        pool = map_pool_on(runs, m.datetime)

        if not order:
            status = "no_maps"
        elif pd.isna(best_of):
            status = "bad_best_of"
        else:
            status = _series_status(best_of, m.score1_match, m.score2_match, wins)
        if status == "ok" and len(set(order)) != len(order):
            status = "dup_map"
        if status == "ok" and len(pool) != cfg.pool_size:
            status = "pool_ambiguous"
        if status == "ok" and not set(order) <= set(pool):
            status = "outside_pool"

        decider, decider_played = None, None
        if status == "ok":
            n_full = {1: 1, 3: 3, 5: 5}[int(best_of)]
            if len(order) == n_full:
                decider, decider_played = order[-1], True
            elif len(order) == n_full - 1:
                # Seri decider'dan bir harita önce bitti -> oynanmamış kayıt varsa decider o.
                # (Bo5 3-0'da iki harita oynanmadı; kaydın 4. pick mi decider mı olduğu
                # belli olmadığından decider bilinmiyor sayılıyor.)
                rec = unplayed.get(m.match_id)
                if rec is not None and rec in pool and rec not in order:
                    decider, decider_played = rec, False

        rows.append({
            "match_id": m.match_id, "datetime": m.datetime, "tournament": m.tournament, "tier": m.tier,
            "team1": m.team1, "team2": m.team2, "best_of": best_of,
            "score1": m.score1_match, "score2": m.score2_match,
            "map_order": order, "n_maps": len(order),
            "decider": decider, "decider_played": decider_played,
            "map_pool": pool, "veto_status": status,
        })

    veto = pd.DataFrame(rows).sort_values(["datetime", "match_id"], kind="stable").reset_index(drop=True)
    veto["decider_known"] = veto["decider"].notna()

    logger.info("Veto durumu (best_of'a göre):\n%s",
                pd.crosstab(veto["veto_status"], veto["best_of"].fillna(-1)).to_string())
    ok = veto[veto["veto_status"] == "ok"]
    logger.info("Kullanılabilir maç: %d (%.1f%%) | decider bilinen: %d",
                len(ok), 100 * len(ok) / len(veto), int(ok["decider_known"].sum()))
    return veto


# --------------------------------------------------------------------------- #
# Kaydetme
# --------------------------------------------------------------------------- #
def save_outputs(map_df: pd.DataFrame, match_df: pd.DataFrame, veto_df: pd.DataFrame,
                 lineup_df: pd.DataFrame, output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)

    paths = {
        "maps_clean.parquet": map_df,
        "matches_summary.parquet": match_df,
        "match_veto.parquet": veto_df,
        "match_lineups.parquet": lineup_df,
    }
    for fname, df in paths.items():
        path = output_dir / fname
        df.to_parquet(path, index=False, engine="pyarrow")
        logger.info("Kaydedildi -> %s (%.1f MB)", path, path.stat().st_size / 1e6)


# --------------------------------------------------------------------------- #
# Ana pipeline
# --------------------------------------------------------------------------- #
def run(cfg: CleaningConfig) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    data = load_all_sources(cfg)
    games = attach_tier_label(data["games"], cfg, data)
    games = fix_series(fix_player_ids(unify_team_spellings(games)))

    map_df = build_map_level_table(games, cfg)
    match_df = build_match_summary_table(games)
    veto_df = build_match_veto_table(games, map_df, match_df, cfg)
    lineup_df = build_match_lineups(games, map_df, match_df)

    save_outputs(map_df, match_df, veto_df, lineup_df, cfg.output_dir)
    return map_df, match_df, veto_df, lineup_df


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="CS2 maç verisi EDA ve temizleme.")
    parser.add_argument("--raw-dir", type=Path, default=Path("data/raw"))
    parser.add_argument("--output-dir", type=Path, default=Path("data/processed"))
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = CleaningConfig(raw_dir=args.raw_dir, output_dir=args.output_dir)
    run(cfg)


if __name__ == "__main__":
    main()