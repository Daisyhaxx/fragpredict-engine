"""
src/player_rating.py
---------------------
Oyuncu bazlı güç puanı ("PG"): her oyuncunun kendi Glicko-1 puanı (r) ve belirsizliği (RD).
Takımın gücü, sahadaki kadronun puan ortalaması. Kazanma modelinin `diff_pg` özelliği
(team1_pg - team2_pg) buradan gelir.

Neden takım adı Elo'su yerine: takım kimliği isme bağlıydı -- kadro başka isme geçince puan
sıfırlanıyor, isim aynı kalıp kadro değişince puan aynen taşınıyordu; her yeni takım tier'ine ve
kadrosuna bakılmadan 1500'den başlıyordu. Oyuncu puanı bu durumların hepsini tek mekanizmayla
çözer (deney: experiments/phase2, `ph2_4a_dropL1`).

Tanım
    Kadro      data/processed/match_lineups.parquet (eda_cleaning.build_match_lineups): maçın ilk
               harita satırı, yoksa ham is_total satırı. Anahtar (match_id, takım adı).
    Oyuncu     ilk görüldüğü an 2024-01-01'den önceyse 1500, sonraysa 1450 ile başlar; RD 250
               (aynı zamanda tavan). Oynamadığı her gün RD büyür: RD <- min(sqrt(RD^2 + 6^2 x gün), 250).
    Takım      S = kadroda bilinen oyuncuların puan ortalaması; takım RD'si = oyuncuların maç
               öncesi RD'lerinin karekök ortalaması. Kadroda hiç id yoksa S = takım adı Elo'su
               (ikili sonuç, K = 24, başlangıç 1500 -- bu modülün kendi defteri) ve RD = 250.
    Sonuç      Her harita bir Glicko oyunu. Ağırlık ln(1 + |round farkı|)/ln 6 x
               2,2/(2,2 + 0,001 x haritayı kazananın maç öncesi S avantajı). Harita satırı eksik
               haritalar seri skorundan ağırlık 1 ile tamamlanır; skor da yoksa maçın ikili sonucu.
    Güncelleme E = 1/(1 + 10^(-g(RD_rakip)(S - S_rakip)/400)); v = Σ w g² E(1-E), δ = Σ w g (s - E).
               Takımın her bilinen oyuncusu KENDİ maç öncesi RD'siyle güncellenir:
               r += Q/(1/RD² + Q² v) x δ,  RD = (1/RD² + Q² v)^-1/2.
    Zaman      Aynı datetime'daki maçlar tek grup: hepsi gruptan önceki durumu okur, güncellemeler
               grup bitince birlikte uygulanır (maç kendi sonucunu, aynı serinin diğer haritalarını
               ya da eşzamanlı bir maçı asla görmez; satır sırasından bağımsız).

Eğitim/tahmin tutarlılığı: pipeline (geçmişin her maçı için maç öncesi S) ve predict.py (henüz
oynanmamış maç için S) AYNI motoru ve aynı `team_strength` fonksiyonunu kullanır. Motor her grubun
sonundaki durumu oyuncu/takım bazında saklar; T anındaki bir sorgu, T'den önceki son durumu okur --
yani pipeline'ın T anında oynanan bir maça yazacağı değeri verir (tests/test_train_serve_parity.py).
"""

from __future__ import annotations

import math
from bisect import bisect_left
from collections import defaultdict
from dataclasses import dataclass

import numpy as np
import pandas as pd

Q = math.log(10) / 400.0
MOV_NORM = math.log(6.0)          # ln(1 + round farkı), 5 round farkında 1'e normalize
DAY = np.timedelta64(1, "D")


@dataclass(frozen=True)
class PlayerRatingConfig:
    rd0: float = 250.0              # başlangıç RD'si ve tavanı
    rd_c: float = 6.0               # hareketsizlik: RD^2 her gün rd_c^2 büyür
    p0: float = 1500.0              # entrant_from'dan önce ilk görülen oyuncunun başlangıcı
    p0_entrant: float = 1450.0      # entrant_from ve sonrasında ilk görülen oyuncunun başlangıcı
    entrant_from: str = "2024-01-01"
    team_k: float = 24.0            # yedek takım adı Elo'su (kadrosu bilinmeyen taraf)
    team_initial: float = 1500.0
    mov_cap: float = 2.2            # ağırlıktaki favori düzeltmesi: mov_cap / (mov_cap + mov_edge x avantaj)
    mov_edge: float = 0.001
    default_lineup_min: int = 4     # servis: kadro verilmezse takımın en az bu kadar id'li son kadrosu


# --------------------------------------------------------------------------- #
# Girdiler
# --------------------------------------------------------------------------- #
def load_match_lineups(path) -> dict[tuple, tuple]:
    """match_lineups.parquet -> {(match_id, takım adı): sıralı oyuncu id'leri}."""
    df = pd.read_parquet(path)
    return lineup_dict(df)


def lineup_dict(df: pd.DataFrame) -> dict[tuple, tuple]:
    return {(int(m), t): tuple(int(p) for p in ps) for m, t, ps in zip(df["match_id"], df["team"], df["players"])}


def map_results(maps: pd.DataFrame) -> dict[int, tuple[np.ndarray, np.ndarray]]:
    """match_id -> (team1'in harita galibiyetleri, round farkı çarpanı ln(1+|fark|)/ln 6), game_id
    sırasıyla. Skoru eksik haritanın farkı 5 sayılır (çarpan 1); galibi bilinmeyen harita alınmaz
    (seri skorundan tamamlanır, bkz. match_games)."""
    maps = maps[maps["team1_map_win"].notna()]
    mp = maps[["match_id", "game_id", "team1_map_win", "score1_game", "score2_game"]].sort_values(
        ["match_id", "game_id"], kind="mergesort")
    mid = mp["match_id"].to_numpy()
    if len(mid) == 0:
        return {}
    w = mp["team1_map_win"].to_numpy(float)
    margin = np.abs(mp["score1_game"].to_numpy(float) - mp["score2_game"].to_numpy(float))
    lm = np.log1p(np.nan_to_num(margin, nan=5.0)) / MOV_NORM
    starts = np.r_[0, np.flatnonzero(mid[1:] != mid[:-1]) + 1]
    ends = np.r_[starts[1:], len(mid)]
    return {int(mid[a]): (w[a:b], lm[a:b]) for a, b in zip(starts, ends)}


# --------------------------------------------------------------------------- #
# Ortak hesaplar (pipeline döngüsü ve servis aynı fonksiyonları çağırır)
# --------------------------------------------------------------------------- #
def glicko_g(rd: float) -> float:
    return 1.0 / math.sqrt(1.0 + 3.0 * Q * Q * rd * rd / (math.pi ** 2))


def inflate_rd(rd: float, last_ns: int | None, T_ns: int, cfg: PlayerRatingConfig) -> float:
    """Oyuncunun T anındaki RD'si: son maçından bu yana geçen günlerle büyür, rd0'da tavan."""
    if last_ns is not None and cfg.rd_c > 0:
        gap = np.timedelta64(T_ns - last_ns, "ns") / DAY
        rd = math.sqrt(rd * rd + cfg.rd_c * cfg.rd_c * gap)
    return min(rd, cfg.rd0)


def team_strength(ratings: list[float], rds: list[float], fallback: float, cfg: PlayerRatingConfig) -> tuple[float, float]:
    """Takımın maç öncesi gücü S ve RD'si. ratings/rds kadronun bilinen oyuncuları (sıralı id
    sırasıyla); boşsa S = fallback (takım adı Elo'su), RD = rd0."""
    if ratings:
        return sum(ratings) / len(ratings), math.sqrt(sum(rd ** 2 for rd in rds) / len(rds))
    return fallback, cfg.rd0


def match_games(match_id: int, win: float, s1: float, s2: float, r1: float, r2: float,
                results: dict, cfg: PlayerRatingConfig) -> list[tuple[float, float]]:
    """Bir maçın Glicko 'oyunları': (team1 sonucu, ağırlık) listesi. r1/r2 maç öncesi S."""
    games = []
    obs1 = obs2 = 0
    if match_id in results:
        w, lm = results[match_id]
        for wi, li in zip(w, lm):
            dw = (r1 - r2) if wi >= 0.5 else (r2 - r1)          # haritayı kazananın avantajı
            games.append((float(wi), li * cfg.mov_cap / (cfg.mov_cap + cfg.mov_edge * dw)))
            if wi >= 0.5:
                obs1 += 1
            else:
                obs2 += 1
    if s1 + s2 > 0:
        if s1 >= obs1 and s2 >= obs2:                            # harita tablosunda eksik haritalar
            games += [(1.0, 1.0)] * int(s1 - obs1) + [(0.0, 1.0)] * int(s2 - obs2)
    elif not games and not math.isnan(win):  # 0-0 yazılmış maçın sonucu bilinmiyor
        games = [(win, 1.0)]
    return games


def _ns(t) -> int:
    return int(pd.Timestamp(t).as_unit("ns").value)


# --------------------------------------------------------------------------- #
# Motor
# --------------------------------------------------------------------------- #
class PlayerRatingEngine:
    """Geçmişi kronolojik oynatır; her maç için maç öncesi takım gücünü üretir ve her grubun
    sonundaki durumu saklar (T anındaki sorgular için)."""

    def __init__(self, cfg: PlayerRatingConfig | None = None):
        self.cfg = cfg or PlayerRatingConfig()
        self._entrant_ns = _ns(self.cfg.entrant_from)
        self._reset_history()

    def _reset_history(self) -> None:
        # oyuncu -> (grup zamanları [ns], grup sonrası (r, RD))
        self._p_times: dict[int, list[int]] = defaultdict(list)
        self._p_vals: dict[int, list[tuple[float, float]]] = defaultdict(list)
        # takım adı -> grup sonrası yedek Elo / en az default_lineup_min id'li son kadro
        self._t_times: dict[str, list[int]] = defaultdict(list)
        self._t_elo: dict[str, list[float]] = defaultdict(list)
        self._l_times: dict[str, list[int]] = defaultdict(list)
        self._l_vals: dict[str, list[tuple]] = defaultdict(list)
        self.data_end_ns: int | None = None

    def start_rating(self, T_ns: int) -> float:
        return self.cfg.p0 if T_ns < self._entrant_ns else self.cfg.p0_entrant

    # ------------------------------------------------------------------ #
    def run(self, matches: pd.DataFrame, maps: pd.DataFrame, lineups: dict) -> pd.DataFrame:
        """Her (match_id, takım) için maç öncesi değerler: pg (S), pg_rd, pg_known (kullanılan id
        sayısı; 0 = yedek Elo). matches: matches_summary; maps: maps_clean; lineups: lineup_dict."""
        cfg = self.cfg
        self._reset_history()
        results = map_results(maps)
        m = matches[["match_id", "datetime", "team1", "team2", "score1_match", "score2_match",
                     "team1_match_win"]].sort_values(["datetime", "match_id"], kind="mergesort").reset_index(drop=True)
        mids = m["match_id"].to_numpy()
        dts = m["datetime"].to_numpy().astype("datetime64[ns]").astype(np.int64)
        t1, t2 = m["team1"].to_numpy(object), m["team2"].to_numpy(object)
        win = m["team1_match_win"].to_numpy(float)
        s1 = m["score1_match"].fillna(0).to_numpy(float)
        s2 = m["score2_match"].fillna(0).to_numpy(float)

        R: dict[int, float] = {}
        RD: dict[int, float] = {}
        last: dict[int, int | None] = {}
        telo: dict[str, float] = {}
        tlast: dict[str, tuple] = {}
        rows = []

        n = len(m)
        starts = np.r_[0, np.flatnonzero(dts[1:] != dts[:-1]) + 1] if n else np.array([], int)
        ends = np.r_[starts[1:], n] if n else np.array([], int)
        for a, b in zip(starts.tolist(), ends.tolist()):
            T = int(dts[a])
            # 1) ilk kez görülen oyuncular
            for i in range(a, b):
                for name in (t1[i], t2[i]):
                    for p in lineups.get((int(mids[i]), name), ()):
                        if p not in R:
                            R[p], RD[p], last[p] = self.start_rating(T), cfg.rd0, None
            # 2) maç öncesi takım değerleri (gruptan önceki durum)
            rd_pre: dict[int, float] = {}
            pend = []
            for i in range(a, b):
                side = {}
                for name in (t1[i], t2[i]):
                    players = lineups.get((int(mids[i]), name), ())
                    for p in players:
                        if p not in rd_pre:
                            rd_pre[p] = inflate_rd(RD[p], last[p], T, cfg)
                    te = telo.get(name, cfg.team_initial)
                    S, RDt = team_strength([R[p] for p in players], [rd_pre[p] for p in players], te, cfg)
                    side[name] = (players, S, RDt, te)
                    rows.append((mids[i], name, S, RDt, len(players)))
                pend.append((i, side))
            # 3) güncellemeleri biriktir
            acc: dict[int, list[float]] = {}
            tdelta: dict[str, float] = defaultdict(float)
            for i, side in pend:
                pa, Sa, RDa, tea = side[t1[i]]
                pb, Sb, RDb, teb = side[t2[i]]
                games = match_games(int(mids[i]), win[i], s1[i], s2[i], Sa, Sb, results, cfg)
                ga, gb = glicko_g(RDb), glicko_g(RDa)
                ea = 1.0 / (1.0 + 10 ** (-ga * (Sa - Sb) / 400.0))
                eb = 1.0 / (1.0 + 10 ** (-gb * (Sb - Sa) / 400.0))
                va = sa = vb = sb = 0.0
                for s, w in games:
                    va += w * ga * ga * ea * (1 - ea)
                    sa += w * ga * (s - ea)
                    vb += w * gb * gb * eb * (1 - eb)
                    sb += w * gb * ((1 - s) - eb)
                for p in pa:
                    x = acc.setdefault(p, [0.0, 0.0])
                    x[0] += va
                    x[1] += sa
                for p in pb:
                    x = acc.setdefault(p, [0.0, 0.0])
                    x[0] += vb
                    x[1] += sb
                # yedek takım adı Elo'su: ikili sonuç, K = team_k
                e = 1.0 / (1.0 + 10 ** ((teb - tea) / 400.0))
                d = 0.0 if math.isnan(win[i]) else cfg.team_k * (win[i] - e)
                tdelta[t1[i]] += d
                tdelta[t2[i]] -= d
            # 4) uygula
            for p, (v, s) in acc.items():
                rd = rd_pre[p]
                if v > 0:
                    denom = 1.0 / (rd * rd) + Q * Q * v
                    R[p] += (Q / denom) * s
                    RD[p] = math.sqrt(1.0 / denom)
                else:
                    RD[p] = rd
            for p in rd_pre:
                if p not in acc:
                    RD[p] = rd_pre[p]
                last[p] = T
                self._p_times[p].append(T)
                self._p_vals[p].append((R[p], RD[p]))
            for name, d in tdelta.items():
                telo[name] = telo.get(name, cfg.team_initial) + d
                self._t_times[name].append(T)
                self._t_elo[name].append(telo[name])
            changed = set()
            for i, side in pend:
                for name in (t1[i], t2[i]):
                    players = side[name][0]
                    if len(players) >= cfg.default_lineup_min:
                        tlast[name] = tuple(players)
                        changed.add(name)
            for name in changed:
                self._l_times[name].append(T)
                self._l_vals[name].append(tlast[name])
        self.data_end_ns = int(dts[-1]) if n else None
        return pd.DataFrame(rows, columns=["match_id", "team_name", "pg", "pg_rd", "pg_known"])

    # ------------------------------------------------------------------ #
    # T anındaki durum (servis): T'den önceki son grubun sonrası
    # ------------------------------------------------------------------ #
    @staticmethod
    def _asof(times: list[int] | None, T_ns: int) -> int:
        """times içinde T'den kesin önceki son kaydın indeksi (yoksa -1)."""
        return bisect_left(times, T_ns) - 1 if times else -1

    def player_pre_match(self, p: int, T_ns: int) -> tuple[float, float]:
        """Oyuncunun T anında oynanan bir maça girerken puanı ve RD'si."""
        k = self._asof(self._p_times.get(p), T_ns)
        if k < 0:
            return self.start_rating(T_ns), self.cfg.rd0       # T'den önce hiç oynamamış
        r, rd = self._p_vals[p][k]
        return r, inflate_rd(rd, self._p_times[p][k], T_ns, self.cfg)

    def team_elo(self, team: str, T_ns: int) -> float:
        k = self._asof(self._t_times.get(team), T_ns)
        return self._t_elo[team][k] if k >= 0 else self.cfg.team_initial

    def default_lineup(self, team: str, T_ns: int) -> tuple | None:
        """Takımın T'den önceki, en az default_lineup_min id'li son kadrosu (yoksa None)."""
        k = self._asof(self._l_times.get(team), T_ns)
        return self._l_vals[team][k] if k >= 0 else None

    def team_value(self, team: str, lineup, T) -> dict:
        """T anında oynanan bir maçta takımın gücü (pipeline'ın o maça yazacağı değer).
        lineup: oyuncu id'leri; boş/None ise takım adı Elo'su."""
        T_ns = _ns(T)
        players = tuple(sorted({int(p) for p in lineup})) if lineup is not None else ()
        pre = [self.player_pre_match(p, T_ns) for p in players]
        S, RDt = team_strength([r for r, _ in pre], [rd for _, rd in pre], self.team_elo(team, T_ns), self.cfg)
        return {"pg": S, "pg_rd": RDt, "pg_known": len(players)}


def add_player_ratings(matches: pd.DataFrame, maps: pd.DataFrame, lineups: dict,
                       cfg: PlayerRatingConfig | None = None) -> tuple[pd.DataFrame, PlayerRatingEngine]:
    """Pipeline girişi: (match_id, team_name) başına maç öncesi pg / pg_rd / pg_known ve motor."""
    engine = PlayerRatingEngine(cfg)
    return engine.run(matches, maps, lineups), engine
