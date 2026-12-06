"""
src/team_identity.py
---------------------
Takım kimliği devri: verideki bir takım adı artık kullanılmıyor ve kadrosunun çekirdeği başka bir
adla oynamaya devam ediyorsa, o adla istenen tahmin güncel adla yapılmalı.

Neden: modelin takım düzeyindeki girdileri (form, seri, dinlenme, H2H, harita Elo'su/deneyimi,
varsayılan kadro) takım ADINA bağlı. Veride bir organizasyon ad değiştirince eski ad, eski
kadrosu ve aylar önceki formuyla listede kalıyor. Örnek: "1win Team" (son maç Mart 2026, eski
4'lü kadro) ile "1w Team" (Nisan 2026'dan beri; Ağustos'tan beri başka bir beşli). Eski adla
tahmin, bugün sahada olmayan bir kadroyu puanlıyordu (Major'da olasılıklar 15–25 puan düşük).

Kural (deterministik; yalnız maç tablosu ve kadro tablosu, model ya da özellik kodu kullanılmaz)
    Kadro   data/processed/match_lineups.parquet (pipeline'ın kullandığıyla aynı). N adının "son
            kadrosu" C: N'nin en az 4 oyuncusu bilinen son kadrosu (varsayılan kadro kuralıyla aynı).
            t0: N'nin C'den en az 3 oyuncuyla oynadığı ilk maç (bu çekirdeğin N'deki başlangıcı).
    Halef   Başka bir M adı, N'nin halefidir, eğer
              1) M, N'nin son maçından SONRA C'den en az 3 oyuncuyla (çekirdek) maça çıkmışsa
                 ve bunu en az 3 maçta yapmışsa (tek seferlik mix / showmatch sayılmaz),
              2) N, M'nin bu çekirdekle ilk maçından sonra hiç maç oynamamışsa (N gerçekten bırakmış:
                 çekirdek bölünüp N başka kadroyla devam ediyorsa devir yok),
              3) aradaki süre (N'nin son maçı -> M'nin çekirdekle ilk maçı) en çok 180 gün,
              4) M, bu çekirdeği t0'dan ÖNCE de oynatmamışsa (oyuncuların asıl takımına dönmesi --
                 milli takım, geçici mix, ödünç -- devir değildir),
              5) iki ad da geçici değilse: çekirdek N'de en az 14 gün (t0 -> N'nin son maçı) ve M'de
                 ilk 90 günde en az 14 gün boyunca oynamış (milli takım elemeleri, tek etkinlik mix'leri
                 birkaç gün sürer),
              6) M, geçen oyuncuların asıl takımı olmuşsa: ilk 90 günde bu oyuncuların maçlarının en az
                 yarısı M adıyla (milli takıma ya da yan projeye giden oyuncu kulübünde oynamaya devam eder).
            Birden çok aday varsa çekirdeği İLK alan (eşitlikte ortak oyuncu, sonra maç sayısı, sonra ad).
    Zincir  Halef de devredilmişse izlenir (A -> B -> C); döngüye karşı korunur.

Yazım   Yalnız yazımı değişen adlar ("BetBoom Team" -> "BETBOOM TEAM") veri temizliğinde birleştirilir
(eda_cleaning.unify_team_spellings); eski yazım veride kalmadığı için maç tablosundaki ham adlardan
(team1_raw / team2_raw) devir tablosuna eklenir ve güncel yazıma çözülür.

Eşiklerin gerekçesi ve yanlış pozitif örnekleri: experiments/phase4_names/ (denetim raporu).

Çözümleme yalnızca TAHMİNDE kullanılacak adı değiştirir: halefi olmayan ad aynen döner, tahmin
bit düzeyinde aynı kalır. Eğitim, özellikler ve model bu modülü kullanmaz.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field

import pandas as pd


@dataclass(frozen=True)
class SuccessionConfig:
    lineup_min: int = 4          # "son kadro" en az bu kadar bilinen oyuncu (default_lineup_min ile aynı)
    core_min: int = 3            # çekirdek: son kadronun en az bu kadar oyuncusu (5'in çoğunluğu)
    min_core_matches: int = 3    # halef çekirdekle en az bu kadar maça çıkmış olmalı
    max_gap_days: float = 180.0  # eski adın son maçı -> halefin çekirdekle ilk maçı
    min_span_days: float = 14.0  # geçici ad değil: çekirdek adı en az bu kadar gün kullanmış (iki taraf için)
    window_days: float = 90.0    # halefin ilk dönemi (5. ve 6. koşul bu pencerede ölçülür)
    min_share: float = 0.5       # geçen oyuncuların penceredeki maçlarında halef adının payı


@dataclass(frozen=True)
class Succession:
    """old adının doğrudan halefi new."""
    old: str
    new: str
    old_last_match: pd.Timestamp
    new_first_core_match: pd.Timestamp
    shared_players: int          # son kadrodan halefe geçen en çok oyuncu (tek maçta)
    core_matches: int            # halefin çekirdekle oynadığı maç sayısı
    core: tuple                  # eski adın son kadrosu (oyuncu id'leri); boşsa yalnız yazım farkı


@dataclass(frozen=True)
class Resolution:
    requested: str
    resolved: str
    chain: tuple = ()            # devir zinciri: (Succession, ...); boşsa çözülme yok
    last_match: pd.Timestamp | None = None   # istenen adın son maçı
    resolved_last_match: pd.Timestamp | None = None

    @property
    def changed(self) -> bool:
        return self.resolved != self.requested

    def reason(self) -> str:
        """Kısa Türkçe gerekçe (loglar ve CLI için; arayüz kendi metnini kurar)."""
        if not self.changed:
            return ""
        parts = []
        for s in self.chain:
            if not s.core:
                parts.append(f"'{s.old}' yazımı yerine '{s.new}' kullanılıyor")
                continue
            parts.append(f"'{s.old}' son maçını {s.old_last_match.date()} tarihinde oynadı; son kadrosunun "
                         f"{s.shared_players} oyuncusu {s.new_first_core_match.date()} tarihinden beri "
                         f"'{s.new}' adıyla oynuyor")
        return "; ".join(parts) + "."


@dataclass
class TeamIdentity:
    """Bütün adlar için devir tablosu ve çözümleme. Predictor yüklenirken bir kez kurulur."""
    successions: dict[str, Succession]
    last_match: dict[str, pd.Timestamp]
    cfg: SuccessionConfig = field(default_factory=SuccessionConfig)

    def resolve(self, name: str) -> Resolution:
        chain, seen, cur = [], {name}, name
        while cur in self.successions:
            s = self.successions[cur]
            if s.new in seen:          # döngü (veride olmamalı): zinciri burada kes
                break
            chain.append(s)
            seen.add(s.new)
            cur = s.new
        return Resolution(requested=name, resolved=cur, chain=tuple(chain),
                          last_match=self.last_match.get(name), resolved_last_match=self.last_match.get(cur))

    def redirects(self) -> dict[str, str]:
        """Devredilmiş her ad -> zincirin sonundaki güncel ad."""
        return {n: self.resolve(n).resolved for n in sorted(self.successions)}


def _team_long(matches: pd.DataFrame, lineups: dict) -> pd.DataFrame:
    m = matches[["match_id", "datetime", "team1", "team2"]]
    long = pd.concat([m[["match_id", "datetime", "team1"]].rename(columns={"team1": "team"}),
                      m[["match_id", "datetime", "team2"]].rename(columns={"team2": "team"})], ignore_index=True)
    long = long.sort_values(["datetime", "match_id", "team"], kind="mergesort").reset_index(drop=True)
    long["players"] = [frozenset(lineups.get((int(mid), t), ())) for mid, t in zip(long["match_id"], long["team"])]
    return long


def _spelling_changes(matches: pd.DataFrame) -> list[Succession]:
    """Temizlikte birleştirilen eski yazımlar (ham adı güncel adından farklı olan maçlar)."""
    if "team1_raw" not in matches.columns:
        return []
    long = pd.concat([matches[["datetime", s, f"{s}_raw"]].set_axis(["datetime", "team", "raw"], axis=1)
                      for s in ("team1", "team2")], ignore_index=True)
    out = []
    for (new, old), g in long[long["raw"] != long["team"]].groupby(["team", "raw"]):
        last = g["datetime"].max()
        since = long.loc[(long["raw"] == new) & (long["datetime"] >= last), "datetime"]
        out.append(Succession(old=old, new=new, old_last_match=last, new_first_core_match=since.min(),
                              shared_players=0, core_matches=len(since), core=()))
    return out


def find_successions(matches: pd.DataFrame, lineups: dict,
                     cfg: SuccessionConfig | None = None) -> TeamIdentity:
    """matches: matches_summary (match_id, datetime, team1, team2); lineups: player_rating.lineup_dict."""
    cfg = cfg or SuccessionConfig()
    long = _team_long(matches, lineups)
    last_match = long.groupby("team")["datetime"].max().to_dict()

    # oyuncu -> [(datetime, takım, match_id)], kronolojik
    by_player: dict[int, list] = defaultdict(list)
    by_team: dict[str, list] = defaultdict(list)
    players_of: dict[tuple, frozenset] = {}
    mid_dt: dict[int, pd.Timestamp] = {}
    for dt, team, mid, ps in zip(long["datetime"], long["team"], long["match_id"], long["players"]):
        by_team[team].append((dt, ps))
        players_of[(team, int(mid))] = ps
        mid_dt[int(mid)] = dt
        for p in ps:
            by_player[p].append((dt, team, int(mid)))

    max_gap = pd.Timedelta(days=cfg.max_gap_days)
    min_span = pd.Timedelta(days=cfg.min_span_days)
    window = pd.Timedelta(days=cfg.window_days)
    successions: dict[str, Succession] = {}
    for team in sorted(by_team):
        hist = by_team[team]
        full = [(dt, ps) for dt, ps in hist if len(ps) >= cfg.lineup_min]
        if not full:
            continue
        core = full[-1][1]
        t0 = next(dt for dt, ps in hist if len(ps & core) >= cfg.core_min)
        n_last = last_match[team]
        if n_last - t0 < min_span:                              # 5) N geçici bir ad (çekirdek < 14 gün)
            continue

        # başka adların maçlarında çekirdekten kaç oyuncu: (ad, match_id) -> (datetime, sayı)
        overlap: dict[tuple, list] = {}
        for p in core:
            for dt, other, mid in by_player[p]:
                if other != team:
                    x = overlap.setdefault((other, mid), [dt, 0])
                    x[1] += 1
        per_team: dict[str, list] = defaultdict(list)
        core_mids: dict[str, list] = defaultdict(list)
        for (other, mid), (dt, k) in overlap.items():
            if k >= cfg.core_min:
                per_team[other].append((dt, k))
                core_mids[other].append(mid)

        cands = []
        for other, games in per_team.items():
            if any(dt < t0 for dt, _ in games):                 # 4) çekirdek zaten o adın oyuncularıydı
                continue
            after = sorted(g for g in games if g[0] > n_last)   # 1) eski adın son maçından sonra
            if len(after) < cfg.min_core_matches:
                continue
            first = after[0][0]
            if first - n_last > max_gap:                        # 3)
                continue
            # 2) eski ad, halefin çekirdekle ilk maçından sonra oynamamış: first > n_last ile sağlanıyor
            end = first + window
            in_win = [dt for dt, _ in after if dt < end]
            if in_win[-1] - first < min_span:                   # 5) M geçici bir ad
                continue
            moved = set().union(*(players_of[(other, mid)] & core for mid in core_mids[other]
                                  if first <= mid_dt[mid] < end))
            shares = []
            for p in moved:                                     # 6) M geçen oyuncuların asıl takımı mı
                g = [t for dt, t, _ in by_player[p] if first <= dt < end]
                shares.append(sum(t == other for t in g) / len(g))
            if not shares or sum(shares) / len(shares) < cfg.min_share:
                continue
            shared = max(k for _, k in after)
            cands.append((first, -shared, -len(after), other, len(after), shared))
        if cands:
            first, _, _, other, n_core, shared = min(cands)
            successions[team] = Succession(old=team, new=other, old_last_match=n_last, new_first_core_match=first,
                                           shared_players=shared, core_matches=n_core, core=tuple(sorted(core)))
    for s in _spelling_changes(matches):
        successions[s.old] = s
        last_match[s.old] = s.old_last_match
    return TeamIdentity(successions=successions, last_match=last_match, cfg=cfg)
