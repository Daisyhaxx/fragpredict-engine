"""
src/team_history.py
--------------------
Takım geçmişinin iç anahtarı (history key). Form, seri, rest_days, H2H, harita Elo'su/deneyimi,
roster_overlap_prev ve veto bağlamı takım ADIYLA değil bu anahtarla gruplanır; görünen adlar değişmez.

Neden: kadro yeni ada geçince geçmiş sıfırlanıyor (Apogee -> Betclic), aynı ad hiç ortak oyuncusu
olmayan bir kadroyla devam edince eski kadronun geçmişi yeni kadroya yazılıyordu (1w Team).

Kural: N adı T anında L kadrosuyla oynuyor. Yalnız T'den KESİN önceki maçlar ve L kullanılır (gelecek
yok; src/team_identity.py geriye dönük baktığı için burada kullanılamaz). Her anahtarın son sahibi
(ad), en az 4 bilinen oyunculu son kadrosu ve son kullanım anı var.
    0) L'de 4'ten az bilinen oyuncu: N'nin elindeki en son anahtar.
    1) N'nin elinde, son kadrosu L ile en az 3 ortak olan anahtar.
    2) Başka adın elinde, son kadrosu L ile en az 4 ortak, en çok 180 gün önce kullanılmış anahtar
       (ad devri). N'nin daha önce kullandığı anahtarda 3 yeter (ödünç giden çekirdek dönüyor).
    3) N'nin elinde, en az 1 ortak oyunculu ya da kadrosu hiç bilinmeyen anahtar.
    4) Yeni, geçmişsiz anahtar.
Devir, yeni sahip anahtarı 14 gün kullanana dek geçicidir: önceki sahip, anahtarı bıraktığı kadrodan en
az 2 oyuncuyla (gerçek 4 kişilik geçişte en çok 1 kalır) ya da kadrosu bilinmeden çıkarsa geri alır
(milli takım, tek etkinlik karışık kadrosu).
Anahtar taşınır, kopyalanmaz: devralınınca eski adın elinden çıkar, iki ad aynı geçmişi paylaşmaz.
Aynı maçın iki tarafı aynı anahtarı alamaz. Devir/ayrılma görmeyen adın anahtarı adın kendisidir.

Eğitim (run) ve tahmin (pair) aynı fonksiyonu çağırır.
"""

from __future__ import annotations

from bisect import bisect_left
from collections import defaultdict
from dataclasses import dataclass

import pandas as pd

from src.player_rating import load_match_lineups

DAY_NS = 86_400 * 10 ** 9
SEP = "\x1f"  # "ad<SEP>2": adın ikinci, geçmişsiz anahtarı (gerçek takım adıyla çakışmasın)


@dataclass(frozen=True)
class HistoryConfig:
    lineup_min: int = 4         # kadro sayılması için bilinen oyuncu (default_lineup_min ile aynı)
    core_min: int = 3           # adın kendi anahtarında kalması için ortak oyuncu (team_identity.core_min)
    takeover_min: int = 4       # başka adın anahtarını devralmak için ortak oyuncu
    max_gap_days: float = 180.0 # devralınan anahtarın son kullanımı (team_identity.max_gap_days)
    min_span_days: float = 14.0 # bundan kısa kullanılan devir geçici (team_identity.min_span_days)
    reclaim_min: int = 2        # geçici devri geri almak için önceki sahibin ortak oyuncusu
    cross_names: bool = True    # (a) ad devri
    split_empty: bool = True    # (b) ortak oyuncusuz kadroyu ayırma


def _ns(t) -> int:
    return int(pd.Timestamp(t).as_unit("ns").value)


class TeamHistory:
    def __init__(self, cfg: HistoryConfig | None = None):
        self.cfg = cfg or HistoryConfig()
        self.keys: dict[tuple, str] = {}                       # (match_id, takım adı) -> anahtar
        self._events: dict[str, tuple[list, list]] = {}        # anahtar -> (zamanlar, (sahip, son kadro, devir))
        self._name_keys: dict[str, dict] = defaultdict(dict)   # ad -> {anahtar: adın ilk kullanımı}
        self._player_keys: dict[int, dict] = defaultdict(dict) # oyuncu -> {anahtar: ilk görüldüğü an}
        self._created: dict[str, dict] = defaultdict(dict)     # ad -> {adın açtığı anahtar: zaman}

    # ------------------------------------------------------------------ #
    def _state(self, key: str, T: int):
        """Anahtarın T'den önceki son durumu: (son kullanım, sahip, son kadro, devir).
        devir: sahip en son ne zaman, kimden, hangi kadrodan aldı (devir yoksa None)."""
        times, vals = self._events[key]
        k = bisect_left(times, T) - 1
        return (times[k], *vals[k]) if k >= 0 else None

    def _options(self, name: str, lineup: frozenset, T: int) -> list[tuple]:
        """Seçilebilir anahtarlar, iyiden kötüye: (adım, -ortak, -son kullanım, anahtar)."""
        cfg = self.cfg
        known = len(lineup) >= cfg.lineup_min
        mine = {k for k, t in self._name_keys.get(name, {}).items() if t < T}
        cand = set(mine)
        if known and cfg.cross_names:
            for p in lineup:
                cand |= {k for k, t in self._player_keys.get(p, {}).items() if t < T}
        out = []
        for key in cand:
            last, holder, roster, taken = self._state(key, T)
            common = len(lineup & roster) if roster else 0
            if (holder != name and taken and taken[1] == name and last - taken[0] < cfg.min_span_days * DAY_NS
                    and (not known or len(lineup & taken[2]) >= cfg.reclaim_min)):
                holder, roster = name, taken[2]          # geçici devir: anahtar hâlâ önceki sahibin
                common = len(lineup & roster)
            if holder == name:
                if not known:
                    out.append((0, 0, -last, key))
                elif common >= cfg.core_min:
                    out.append((1, -common, -last, key))
                elif common or not roster or not cfg.split_empty:
                    out.append((3, -common, -last, key))
            elif known and common >= (cfg.core_min if key in mine else cfg.takeover_min) \
                    and T - last <= cfg.max_gap_days * DAY_NS:
                out.append((2, -common, -last, key))
        n = sum(t < T for t in self._created.get(name, {}).values())
        out.append((4, 0, 0, name if n == 0 else f"{name}{SEP}{n + 1}"))
        return sorted(out)

    def pair(self, team1: str, lineup1, team2: str, lineup2, when) -> tuple[str, str]:
        """T anında oynanan maçta iki tarafın anahtarı. lineup: oyuncu id'leri (bilinmiyorsa None/boş)."""
        T = _ns(when)
        o1 = self._options(team1, frozenset(lineup1 or ()), T)
        o2 = self._options(team2, frozenset(lineup2 or ()), T)
        if o1[0][3] == o2[0][3]:
            if (*o1[0][:2], team1) <= (*o2[0][:2], team2):
                o2 = o2[1:] if len(o2) > 1 else o2
            else:
                o1 = o1[1:] if len(o1) > 1 else o1
        return o1[0][3], o2[0][3]

    # ------------------------------------------------------------------ #
    def _record(self, match_id: int, name: str, lineup, key: str, T: int) -> None:
        lineup = frozenset(lineup)
        times, vals = self._events.setdefault(key, ([], []))
        if not times and (key == name or key.startswith(name + SEP)):
            self._created[name][key] = T
        holder, roster, taken = vals[-1] if vals else (name, None, None)
        if holder != name:
            # geri dönüş yeni bir devir sayılmaz (ödünç alan, geçmişi yeniden sahiplenemesin)
            taken = None if taken and taken[1] == name else (T, holder, roster or frozenset())
        if len(lineup) >= self.cfg.lineup_min:
            roster = lineup
            for p in lineup:
                self._player_keys[p].setdefault(key, T)
        times.append(T)
        vals.append((name, roster, taken))
        self._name_keys[name].setdefault(key, T)
        self.keys[(match_id, name)] = key

    def run(self, matches: pd.DataFrame, lineups: dict) -> "TeamHistory":
        """Geçmişi kronolojik oynatır. matches: matches_summary; lineups: player_rating.lineup_dict."""
        m = matches[["match_id", "datetime", "team1", "team2"]].sort_values(["datetime", "match_id"], kind="mergesort")
        for mid, when, t1, t2 in m.itertuples(index=False):
            mid = int(mid)
            l1, l2 = lineups.get((mid, t1), ()), lineups.get((mid, t2), ())
            k1, k2 = self.pair(t1, l1, t2, l2, when)
            T = _ns(when)
            self._record(mid, t1, l1, k1, T)
            self._record(mid, t2, l2, k2, T)
        return self

    def rename(self, df: pd.DataFrame, cols: tuple = ("team1", "team2")) -> pd.DataFrame:
        """df'in (match_id satırlı) takım adı kolonlarını anahtara çevirir; tabloda olmayan ad aynen kalır."""
        out = df.copy()
        for c in cols:
            out[c] = [self.keys.get((int(m), t), t) for m, t in zip(df["match_id"], df[c])]
        return out


def load_team_history(processed_dir) -> TeamHistory:
    return TeamHistory().run(pd.read_parquet(processed_dir / "matches_summary.parquet"),
                             load_match_lineups(processed_dir / "match_lineups.parquet"))
