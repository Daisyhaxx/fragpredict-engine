"""
src/veto.py
------------
Harita seçimi (veto) modeli: iki takım hangi haritaları oynayacak?

MODEL:
    Her takımın havuzdaki her haritaya bir tercih puanı var: u = w · x. x, takımın o
    haritadaki durumu (bkz. FEATURES; src/map_context.py'den, sadece maç öncesi veriyle).
    Ban ve pick için ayrı ağırlıklar öğreniliyor (w_ban, w_pick).

    Veto, havuzdaki 7 haritanın bir sıralaması olarak simüle ediliyor. Her adımda sırası
    gelen takım kalan haritalar arasından softmax(u) olasılığıyla birini seçiyor:
        Bo1: ban ban ban ban ban ban -> kalan harita oynanır
        Bo3: ban ban pick pick ban ban -> kalan harita decider
        Bo5: ban ban pick pick pick pick -> kalan harita decider
    Takımlar sırayla seçiyor; ilk adımı vetoya başlayan takım atıyor. Bo3/Bo5'te harita
    sırası pick sırası: 1. harita başlayan takımın, 2. harita diğerinin seçimi.

BİLİNMEYENLER:
    Banlar ve vetoya hangi takımın başladığı veride yok (takım sırası bunu söylemiyor).
    Olabilirlik, gözlemle (oynanan haritalar + biliniyorsa decider) tutarlı TÜM sıralamalar
    ve iki başlangıç ihtimali (eşit öncül) üzerinden toplanarak hesaplanıyor. Decider kaydı
    olmayan maçlarda pick'lerden sonraki adımlar zaten 1'e toplandığı için düşüyor.

    Ağırlıklar MLE ile öğreniliyor (scipy L-BFGS-B, analitik gradyan + küçük L2 cezası).

AYNA SİMETRİSİ VE ÇOKLU BAŞLANGIÇ:
    Kimin seçtiği gözlenmediği için olabilirlik bir ayna dönüşümüne karşı TAM simetrik:
    tüm ağırlıklarda "kendi" <-> "rakip" yer değiştirip fark feature'larının işareti
    çevrilirse olabilirlik aynı kalıyor (iki başlangıç ihtimali yer değiştiriyor). Aynı
    sebeple "1. haritayı ilk banlayan mı seçti, ikinci banlayan mı" veriden ayrılamıyor:
    pick ağırlıklarının aynası diğer sıraya denk. Ağırlıklar bu yüzden bir konvansiyona
    sabitleniyor: takım kendi oynadığı haritayı seçer (pick'te kendi payı > rakip payı).

    Karışım olabilirliği çok tepeli: sıfırdan başlayan optimizasyon, banların mantıklı ama
    pick'lerin ters olduğu (takım rakibinin güçlü olduğu haritayı seçiyor) yerel bir
    tepede kalıyordu; o noktada sadece pick ağırlıklarının aynası train olabilirliğini ~6
    puan artırıyor. fit() bu yüzden sıfırdan, sonucun pick-aynasından ve birkaç rastgele
    noktadan başlayıp en iyi olabilirliği seçiyor.

Kullanım:
    python -m src.veto            -> eğit, validation/test'te raporla, models/veto_model.json yaz
    python -m src.veto --skip-test -> aynısı, test dönemi değerlendirilmeden
"""

from __future__ import annotations

import argparse
import itertools
import json
import logging
import math
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.optimize import minimize
from scipy.special import logsumexp

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("veto")

POOL_SIZE = 7
BAN, PICK = 0, 1
# (adımı atan takım, adım tipi) -- takım 0: vetoya başlayan, 1: diğeri
FORMATS: dict[int, tuple[tuple[int, int], ...]] = {
    1: ((0, BAN), (1, BAN), (0, BAN), (1, BAN), (0, BAN), (1, BAN)),
    3: ((0, BAN), (1, BAN), (0, PICK), (1, PICK), (0, BAN), (1, BAN)),
    5: ((0, BAN), (1, BAN), (0, PICK), (1, PICK), (0, PICK), (1, PICK)),
}
N_PICKS = {1: 0, 3: 2, 5: 4}
ALL_PERMS = np.array(list(itertools.permutations(range(POOL_SIZE))), dtype=np.int64)  # 5040 x 7

# Feature'lar, (takım, rakip, harita) için. "_opp" rakibin aynı haritadaki değeri; ortak
# olanlar (h2h, popülerlik, yeni harita) iki takım için aynı.
FEATURES = (
    "log_share_own",    # takımın son 90 günde bu haritayı oynama payı (log, genel payla küçültülmüş)
    "log_share_opp",    # rakibin aynı payı
    "map_elo_diff",     # (takımın harita Elo'su - rakibinki) / 100
    "win_rate_diff",    # kariyer harita galibiyet oranı farkı (küçültülmüş)
    "log_exp_own",      # log(1 + takımın bu haritadaki kariyer maç sayısı)
    "log_exp_opp",
    "h2h_played",       # son 365 günde iki takımın karşılaşmalarının kaçında bu harita oynandı (oran)
    "log_popularity",   # son 90 günde tüm maçlarda haritanın payı (log)
    "is_new",           # harita son NEW_MAP_DAYS günde havuza girdi
)
NEW_MAP_DAYS = 60
# Ayna dönüşümü (bkz. modül notu): çiftler yer değiştirir, farklar işaret değiştirir,
# geri kalanlar (h2h, popülerlik, yeni harita) iki takım için aynı olduğundan değişmez.
MIRROR_PAIRS = (("log_share_own", "log_share_opp"), ("log_exp_own", "log_exp_opp"))
ANTISYMMETRIC = ("map_elo_diff", "win_rate_diff")
FEATURE_SETS = {
    "uniform": (),
    "popularity": ("log_popularity", "is_new"),
    "shares": ("log_share_own", "log_share_opp", "log_popularity", "is_new"),
    "full": FEATURES,
}


# --------------------------------------------------------------------------- #
# Feature'lar
# --------------------------------------------------------------------------- #
def build_feature_tensor(ctx_rows: pd.DataFrame, query_ids: np.ndarray, alpha: float) -> tuple[np.ndarray, np.ndarray]:
    """MapContext.build çıktısını (sorgu x harita satırları) modele girecek tensöre çevirir.

    Döner: X (N, 2 taraf, 7 harita, F), map_names (N, 7) -- harita sırası havuz sırası.
    Taraf 0 = team1'in bakış açısı, taraf 1 = team2'nin.

    alpha: oynama payının genel paya doğru küçültülme gücü (sanal maç sayısı). Az maç
    oynamış takımın payı gürültülü; (sayı + alpha * genel pay) / (toplam + alpha).
    """
    rows = ctx_rows.set_index("query_id").loc[query_ids].reset_index()
    n = len(query_ids)
    if len(rows) != n * POOL_SIZE:
        raise ValueError(f"Her sorgu için {POOL_SIZE} harita bekleniyordu, {len(rows)} / {n} satır geldi")

    g = 0.9 * rows["global_share"].to_numpy() + 0.1 / POOL_SIZE  # sıfır paya karşı tekdüze karışım

    def side(own: str, opp: str) -> np.ndarray:
        def share(s):
            return (rows[f"{s}_share_count"] + alpha * g) / (rows[f"{s}_share_total"] + alpha)

        def wr(s):  # galibiyet oranını (1 galibiyet + 1 mağlubiyet) öncülüyle küçült
            n_s = rows[f"{s}_map_experience"]
            return (rows[f"{s}_map_win_rate"] * n_s + 1.0) / (n_s + 2.0)

        cols = {
            "log_share_own": np.log(share(own)),
            "log_share_opp": np.log(share(opp)),
            "map_elo_diff": (rows[f"{own}_map_elo"] - rows[f"{opp}_map_elo"]) / 100.0,
            "win_rate_diff": wr(own) - wr(opp),
            "log_exp_own": np.log1p(rows[f"{own}_map_experience"]),
            "log_exp_opp": np.log1p(rows[f"{opp}_map_experience"]),
            "h2h_played": rows["h2h_map_played"] / rows["h2h_meetings"].clip(lower=1),
            "log_popularity": np.log(g),
            "is_new": (rows["map_age_days"] < NEW_MAP_DAYS).astype(float),
        }
        return np.column_stack([np.asarray(cols[f], dtype=float) for f in FEATURES])

    X = np.stack([side("team1", "team2"), side("team2", "team1")], axis=1)  # (N*7, 2, F)
    X = X.reshape(n, POOL_SIZE, 2, len(FEATURES)).transpose(0, 2, 1, 3)
    map_names = rows["map_name"].to_numpy().reshape(n, POOL_SIZE)
    return X, map_names


# --------------------------------------------------------------------------- #
# Gözlem tipleri ve şablonlar
# --------------------------------------------------------------------------- #
def observation(best_of: int, map_order: list[str], decider: str | None) -> tuple[tuple, list[str]]:
    """Bir maçın gözlemini (şablon anahtarı, bilinen haritalar) olarak döner.

    Sıralamada konum k = k. adımda seçilen harita; konum 6 = kalan (decider / Bo1'de
    oynanan). Bilinen haritalar slot 0, 1, ...'e konur; şablon "konum -> slot" kısıtları
    ve kaç adımın olabilirliğe girdiği (L) ile tanımlanır."""
    if best_of == 1:
        return (1, ((6, 0),), 6), [map_order[0]]
    picks = map_order[:N_PICKS[best_of]]
    known = list(picks)
    cons = [(2 + i, i) for i in range(len(picks))]
    if decider is not None:
        known.append(decider)
        cons.append((6, len(known) - 1))
        steps = 6
    else:
        # decider yok: son gözlenen pick'ten sonraki adımlar 1'e toplanır. Bo5 4 pick'te
        # kalan 3 haritadan 2'si ban -- decider belirsiz, 6 adım da girer.
        steps = 6 if (best_of == 5 and len(picks) == 4) else 2 + len(picks)
    return (best_of, tuple(cons), steps), known


@dataclass
class Template:
    """Bir gözlem tipinin gözlemle tutarlı tüm adım dizileri (slot uzayında)."""
    best_of: int
    steps: int
    masks: np.ndarray        # (C, 7) bool -- karar anında kalan slotlar
    actor: np.ndarray        # (C,) 0: başlayan takım, 1: diğeri
    phase: np.ndarray        # (C,) BAN / PICK
    path_ctx: np.ndarray     # (P, L) her adımın karar bağlamı
    path_choice: np.ndarray  # (P, L) her adımda seçilen slot
    incidence: sparse.csr_matrix = field(repr=False)  # (P, C*7)


def build_template(best_of: int, constraints: tuple, steps: int) -> Template:
    ok = np.ones(len(ALL_PERMS), dtype=bool)
    for pos, slot in constraints:
        ok &= ALL_PERMS[:, pos] == slot
    paths = np.unique(ALL_PERMS[ok, :steps], axis=0)

    full = (1 << POOL_SIZE) - 1
    ctx_index: dict[int, int] = {}
    path_ctx = np.empty_like(paths)
    for p, path in enumerate(paths):
        mask = full
        for k, slot in enumerate(path):
            path_ctx[p, k] = ctx_index.setdefault(mask, len(ctx_index))
            mask &= ~(1 << int(slot))

    mask_ints = np.array(list(ctx_index.keys()))
    masks = ((mask_ints[:, None] >> np.arange(POOL_SIZE)) & 1).astype(bool)
    k_of_ctx = POOL_SIZE - masks.sum(1)
    sched = np.array(FORMATS[best_of])
    n_ctx = len(mask_ints)
    rows = np.repeat(np.arange(len(paths)), steps)
    cols = (path_ctx * POOL_SIZE + paths).ravel()
    incidence = sparse.csr_matrix((np.ones(len(rows)), (rows, cols)), shape=(len(paths), n_ctx * POOL_SIZE))
    return Template(best_of, steps, masks, sched[k_of_ctx, 0], sched[k_of_ctx, 1], path_ctx, paths, incidence)


def full_template(best_of: int) -> Template:
    """Kısıtsız şablon: tüm 5040 sıralama (tahmin için)."""
    return build_template(best_of, (), POOL_SIZE - 1)


# --------------------------------------------------------------------------- #
# Model
# --------------------------------------------------------------------------- #
@dataclass
class VetoData:
    """Aynı şablonu paylaşan maçlar: X slot sırasında."""
    template: Template
    X: np.ndarray  # (N, 2, 7, F)


class VetoModel:
    def __init__(self, features: tuple = FEATURES, alpha: float = 5.0, l2: float = 1.0):
        self.features = tuple(features)
        self.alpha = alpha
        self.l2 = l2
        self.feat_idx = np.array([FEATURES.index(f) for f in self.features], dtype=int)
        self.W = np.zeros((2, len(self.features)))  # [ban, pick] x F

    # ---------------- olabilirlik ---------------- #
    @staticmethod
    def _log_softmax(U: np.ndarray, tmpl: Template) -> np.ndarray:
        """U (N, 2 tip, 2 taraf, 7) -> LS (N, 2 yön, C, 7). Yön o: o=0 team1 başlıyor."""
        N = U.shape[0]
        LS = np.empty((N, 2, len(tmpl.masks), POOL_SIZE))
        for o in (0, 1):
            side = tmpl.actor ^ o
            Um = np.where(tmpl.masks[None], U[:, tmpl.phase, side, :], -np.inf)
            LS[:, o] = Um - logsumexp(Um, axis=2, keepdims=True)
        return LS

    def _group_loglik(self, W: np.ndarray, data: VetoData, grad: bool):
        tmpl = data.template
        X = data.X[..., self.feat_idx]
        N = X.shape[0]
        U = np.einsum("nsjf,pf->npsj", X, W)
        LS = self._log_softmax(U, tmpl)
        lp = LS[:, :, tmpl.path_ctx, tmpl.path_choice].sum(-1)  # (N, 2, P)
        ll = logsumexp(lp.reshape(N, -1), axis=1) + np.log(0.5)
        if not grad:
            return ll, None

        post = np.exp(lp + np.log(0.5) - ll[:, None, None])  # (N, 2, P)
        count = (tmpl.incidence.T @ post.reshape(N * 2, -1).T).T.reshape(N, 2, len(tmpl.masks), POOL_SIZE)
        G = count - count.sum(-1, keepdims=True) * np.exp(LS)
        H = np.zeros((N, 2, 2, POOL_SIZE))  # (N, tip, taraf, slot)
        for o in (0, 1):
            side = tmpl.actor ^ o
            for ph in (BAN, PICK):
                for s in (0, 1):
                    sel = (tmpl.phase == ph) & (side == s)
                    if sel.any():
                        H[:, ph, s] += G[:, o, sel].sum(1)
        gW = np.einsum("nsjf,npsj->pf", X, H)
        return ll, gW

    def loglik(self, groups: list[VetoData], W: np.ndarray | None = None) -> np.ndarray:
        W = self.W if W is None else W
        return np.concatenate([self._group_loglik(W, g, grad=False)[0] for g in groups])

    def mirror(self, w: np.ndarray) -> np.ndarray:
        """Bir ağırlık vektörünün aynası: kendi <-> rakip, farklar ters işaret."""
        w = w.copy()
        f = list(self.features)
        for a, b in MIRROR_PAIRS:
            if a in f and b in f:
                i, j = f.index(a), f.index(b)
                w[[i, j]] = w[[j, i]]
        for a in ANTISYMMETRIC:
            if a in f:
                w[f.index(a)] *= -1
        return w

    def fit(self, groups: list[VetoData], n_random_starts: int = 3, seed: int = 0) -> "VetoModel":
        F = len(self.features)
        if F == 0:
            return self
        n = sum(len(g.X) for g in groups)

        def objective(theta):
            W = theta.reshape(2, F)
            total, gW = 0.0, np.zeros_like(W)
            for g in groups:
                ll, gg = self._group_loglik(W, g, grad=True)
                total += ll.sum()
                gW += gg
            obj = -total + 0.5 * self.l2 * (theta ** 2).sum()
            return obj / n, (-gW.ravel() + self.l2 * theta) / n

        def solve(theta0):
            res = minimize(objective, theta0, jac=True, method="L-BFGS-B",
                           options={"maxiter": 1000, "gtol": 1e-8})
            if not res.success:
                logger.warning("Optimizasyon tam yakınsamadı: %s", res.message)
            return res

        # Çoklu başlangıç (bkz. modül notu): sıfır, sonucun pick-aynası, rastgele noktalar
        results = [solve(np.zeros(2 * F))]
        W0 = results[0].x.reshape(2, F).copy()
        W0[PICK] = self.mirror(W0[PICK])
        results.append(solve(W0.ravel()))
        rng = np.random.default_rng(seed)
        results += [solve(rng.normal(0.0, 0.5, 2 * F)) for _ in range(n_random_starts)]
        best = min(results, key=lambda r: r.fun)
        self.fit_info = {"objective_per_match": [round(float(r.fun), 5) for r in results],
                         "best_start": int(np.argmin([r.fun for r in results]))}

        W = best.x.reshape(2, F)
        f = list(self.features)
        if "log_share_own" in f and "log_share_opp" in f and \
                W[PICK, f.index("log_share_own")] < W[PICK, f.index("log_share_opp")]:
            W = np.stack([self.mirror(W[BAN]), self.mirror(W[PICK])])  # konvansiyon: tam ayna
        self.W = W
        return self

    # ---------------- tahmin ---------------- #
    def perm_distribution(self, X: np.ndarray, best_of: int, chunk: int = 64) -> np.ndarray:
        """X (N, 2, 7, F_hepsi) havuz sırasında -> P (N, 5040): her sıralamanın olasılığı
        (iki başlangıç ihtimali toplanmış). ALL_PERMS[k] -> konum 6 kalan harita."""
        tmpl = _FULL_TEMPLATES.setdefault(best_of, full_template(best_of))
        order = _perm_order(tmpl)
        out = np.empty((len(X), len(ALL_PERMS)))
        for s in range(0, len(X), chunk):
            Xc = X[s:s + chunk][..., self.feat_idx]
            U = np.einsum("nsjf,pf->npsj", Xc, self.W)
            LS = self._log_softmax(U, tmpl)
            lp = LS[:, :, tmpl.path_ctx, tmpl.path_choice].sum(-1)  # (n, 2, 5040) şablon sırasında
            out[s:s + chunk] = 0.5 * np.exp(lp).sum(1)[:, order]
        return out

    # ---------------- kayıt ---------------- #
    def to_dict(self) -> dict:
        return {"features": list(self.features), "alpha": self.alpha, "l2": self.l2,
                "w_ban": self.W[BAN].tolist(), "w_pick": self.W[PICK].tolist()}

    @classmethod
    def from_dict(cls, d: dict) -> "VetoModel":
        m = cls(tuple(d["features"]), d["alpha"], d["l2"])
        m.W = np.array([d["w_ban"], d["w_pick"]], dtype=float).reshape(2, len(m.features))
        return m


_FULL_TEMPLATES: dict[int, Template] = {}


def _perm_order(tmpl: Template) -> np.ndarray:
    """Kısıtsız şablonun yol sırasını ALL_PERMS sırasına eşler."""
    key = {tuple(p): i for i, p in enumerate(tmpl.path_choice)}
    return np.array([key[tuple(p[:-1])] for p in ALL_PERMS])


def outcome_marginals(P: np.ndarray, best_of: int) -> dict[str, np.ndarray]:
    """Sıralama dağılımından harita başına olasılıklar (havuz sırasında, (N, 7)).
        played_set -> haritanın vetodan çıkan haritalar arasında olması (pick'ler + decider)
        decider    -> kalan harita olması
        pick       -> pick'lerden biri olması"""
    n_picks = N_PICKS[best_of]
    onehot = np.eye(POOL_SIZE)[ALL_PERMS]  # (5040, 7 konum, 7 harita)
    decider = P @ onehot[:, 6, :]
    pick = P @ onehot[:, 2:2 + n_picks, :].sum(1) if n_picks else np.zeros_like(decider)
    return {"played_set": pick + decider, "decider": decider, "pick": pick}


# --------------------------------------------------------------------------- #
# Dizilim: vetodan çıkan haritalar (pick'ler + decider), sırasız. Pick'lerin sırası
# (1. map / 2. map) vetoya kimin başladığına bağlı ve o bilgi veride yok; hangi pick'i
# hangi takımın yaptığı da veriden ayrılamıyor (bkz. modül notu, ayna simetrisi).
# --------------------------------------------------------------------------- #
_LINEUP_MASKS: dict[int, tuple[np.ndarray, np.ndarray]] = {}


def lineup_masks(best_of: int) -> tuple[np.ndarray, np.ndarray]:
    """Her sıralama için (dizilimdeki haritaların bit maskesi, decider indeksi), havuz sırasında."""
    if best_of not in _LINEUP_MASKS:
        dec = ALL_PERMS[:, 6]
        picks = ALL_PERMS[:, 2:2 + N_PICKS[best_of]]
        _LINEUP_MASKS[best_of] = ((1 << picks).sum(1) + (1 << dec), dec)
    return _LINEUP_MASKS[best_of]


def lineup_set_probs(P: np.ndarray, best_of: int) -> np.ndarray:
    """P (N, 5040) -> (N, 128): her harita kümesinin (bit maskesi) dizilim olma olasılığı."""
    mask, _ = lineup_masks(best_of)
    onehot = np.zeros((len(ALL_PERMS), 1 << POOL_SIZE))
    onehot[np.arange(len(ALL_PERMS)), mask] = 1.0
    return P @ onehot


def mask_of(indices) -> int:
    return int(sum(1 << int(j) for j in indices))


def most_likely_lineup(p: np.ndarray, best_of: int) -> tuple[list[int], int, float]:
    """Tek maçın sıralama dağılımı p (5040,) -> (pick indeksleri, decider indeksi, küme olasılığı).
    Önce en olası harita kümesi, sonra o kümenin içinde en olası decider."""
    mask, dec = lineup_masks(best_of)
    set_prob = lineup_set_probs(p[None], best_of)[0]
    top = int(set_prob.argmax())
    inside = mask == top
    decider = int(np.bincount(dec[inside], weights=p[inside], minlength=POOL_SIZE).argmax())
    picks = [j for j in range(POOL_SIZE) if top >> j & 1 and j != decider]
    return picks, decider, float(set_prob[top])


# --------------------------------------------------------------------------- #
# Veri hazırlama: match_veto + MapContext -> şablon grupları
# --------------------------------------------------------------------------- #
def prepare(veto: pd.DataFrame, ctx_rows: pd.DataFrame, alpha: float) -> tuple[list[VetoData], pd.DataFrame, np.ndarray, np.ndarray]:
    """Döner: (şablon grupları, maç tablosu [şablon anahtarlı], X havuz sırasında, harita adları)."""
    X, names = build_feature_tensor(ctx_rows, veto["match_id"].to_numpy(), alpha)
    keys, slot_orders = [], []
    for i, r in enumerate(veto.itertuples(index=False)):
        key, known = observation(int(r.best_of), list(r.map_order), r.decider)
        pool = list(names[i])
        order = [pool.index(m) for m in known] + [j for j, m in enumerate(pool) if m not in known]
        keys.append(key)
        slot_orders.append(order)
    veto = veto.assign(obs_key=keys)
    slot_orders = np.array(slot_orders)

    groups = []
    for key, idx in veto.groupby("obs_key").indices.items():
        tmpl = _TEMPLATES.setdefault(key, build_template(*key))
        Xs = np.take_along_axis(X[idx], slot_orders[idx][:, None, :, None], axis=2)
        groups.append(VetoData(tmpl, Xs))
    return groups, veto, X, names


_TEMPLATES: dict[tuple, Template] = {}


# --------------------------------------------------------------------------- #
# Değerlendirme
# --------------------------------------------------------------------------- #
def topk_hits(score: np.ndarray, names: np.ndarray, truth: list[list[str]], k: int) -> np.ndarray:
    """Her maç için: gerçek haritaların kaçı skorun ilk k'sında (oran)."""
    top = np.argsort(-score, axis=1)[:, :k]
    out = np.empty(len(truth))
    for i, t in enumerate(truth):
        chosen = set(names[i, top[i]])
        out[i] = np.mean([m in chosen for m in t])
    return out


def share_sum_score(ctx_rows: pd.DataFrame, query_ids: np.ndarray) -> np.ndarray:
    """Önceki ölçümdeki basit baz çizgi: iki takımın 90 günlük oynama paylarının toplamı."""
    rows = ctx_rows.set_index("query_id").loc[query_ids]
    s = 0.0
    for side in ("team1", "team2"):
        total = rows[f"{side}_share_total"].to_numpy()
        s = s + np.where(total > 0, rows[f"{side}_share_count"].to_numpy() / np.maximum(total, 1), 0.0)
    return s.reshape(len(query_ids), POOL_SIZE)


def bootstrap_ci(values: np.ndarray, n_boot: int = 2000, seed: int = 0) -> tuple[float, float, float]:
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(values), size=(n_boot, len(values)))
    means = values[idx].mean(1)
    return float(values.mean()), float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def evaluate(models: dict[str, VetoModel], veto: pd.DataFrame, ctx_rows: pd.DataFrame,
             split: str) -> dict:
    """Bir bölümde (val/test) olabilirlik ve isabet ölçütleri. LL farkları 'full' modele
    göre, maç bazında bootstrap güven aralığıyla."""
    report: dict = {"n_matches": int(len(veto))}
    ll = {}
    for name, m in models.items():
        groups, _, _, _ = prepare(veto, ctx_rows, m.alpha)
        ll[name] = np.concatenate([m._group_loglik(m.W, g, grad=False)[0] for g in groups])
    # prepare grupları obs_key sırasında döndürüyor; her model için aynı sıra -> farklar maç bazında eşleşik
    report["mean_loglik"] = {k: round(float(v.mean()), 4) for k, v in ll.items()}
    ref = ll["full"]
    report["loglik_gain_of_full_vs"] = {}
    for k, v in ll.items():
        if k == "full":
            continue
        mean, lo, hi = bootstrap_ci(ref - v)
        report["loglik_gain_of_full_vs"][k] = {"mean": round(mean, 4), "ci95": [round(lo, 4), round(hi, 4)]}

    # İsabet: format başına
    for bo, k in ((3, 3), (1, 1)):
        sub = veto[veto["best_of"] == bo]
        if sub.empty:
            continue
        qids = sub["match_id"].to_numpy()
        res: dict = {"n": int(len(sub))}
        played = [list(o) for o in sub["map_order"]]
        scores = {}
        for name in ("full", "shares", "popularity"):
            m = models[name]
            X, names = build_feature_tensor(ctx_rows, qids, m.alpha)
            marg = outcome_marginals(m.perm_distribution(X, bo), bo)
            scores[name] = (marg, names)
        names = scores["full"][1]
        scores_heur = share_sum_score(ctx_rows, qids)
        pop = scores["popularity"][0]["played_set"]

        hit_full = topk_hits(scores["full"][0]["played_set"], names, played, k)
        hit_heur = topk_hits(scores_heur, names, played, k)
        hit_pop = topk_hits(pop, names, played, k)
        res[f"played_in_top{k}"] = {
            "full": round(float(hit_full.mean()), 4),
            "shares_model": round(float(topk_hits(scores["shares"][0]["played_set"], names, played, k).mean()), 4),
            "share_sum_heuristic": round(float(hit_heur.mean()), 4),
            "popularity": round(float(hit_pop.mean()), 4),
            "random": round(k / POOL_SIZE, 4),
        }
        mean, lo, hi = bootstrap_ci(hit_full - hit_heur)
        res["full_minus_heuristic"] = {"mean": round(mean, 4), "ci95": [round(lo, 4), round(hi, 4)]}

        # Dizilim: modelin en olası harita kümesi (sırasız; Bo3'te 2 pick + decider) tam tuttu mu,
        # verdiği olasılık gerçekleşmeyle uyumlu mu. Bo3'te decider bilinen maçlarda.
        lk = sub["decider_known"].to_numpy()  # Bo1: her zaman bilinir (oynanan tek harita)
        P_known = models["full"].perm_distribution(build_feature_tensor(ctx_rows, qids[lk], models["full"].alpha)[0], bo)
        S = lineup_set_probs(P_known, bo)
        truth = [list(o[:N_PICKS[bo]]) + [d] for o, d in zip(sub.loc[lk, "map_order"], sub.loc[lk, "decider"])]
        truth_mask = np.array([mask_of(list(names[lk][i]).index(m) for m in t) for i, t in enumerate(truth)])
        p_top = S.max(1)
        hit = (S.argmax(1) == truth_mask).astype(float)
        mean, lo, hi = bootstrap_ci(hit - p_top)
        edges = np.quantile(p_top, np.linspace(0, 1, 5))
        b = np.clip(np.searchsorted(edges, p_top, side="right") - 1, 0, 3)
        res["top_lineup"] = {
            "n": int(lk.sum()),
            "mean_predicted": round(float(p_top.mean()), 4),
            "hit_rate": round(float(hit.mean()), 4),
            "hit_minus_predicted": {"mean": round(mean, 4), "ci95": [round(lo, 4), round(hi, 4)]},
            "random": round(1 / math.comb(POOL_SIZE, N_PICKS[bo] + 1), 4),
            "calibration": [{"mean_pred": round(float(p_top[b == j].mean()), 3),
                             "observed": round(float(hit[b == j].mean()), 3),
                             "n": int((b == j).sum())} for j in range(4)],
        }

        if bo == 3:
            # Kalibrasyon: "harita iki pick'ten biri mi" olasılığı (pick'ler her maçta gözleniyor).
            # Seri tahmini bu olasılıkları doğrudan kullanacak.
            is_pick = np.array([[m in o[:2] for m in row] for row, o in zip(names, played)], dtype=float)
            res["pick_brier"] = {}
            for name in ("full", "shares", "popularity"):
                p = scores[name][0]["pick"]
                res["pick_brier"][name] = round(float(((p - is_pick) ** 2).mean()), 5)
            p = scores["full"][0]["pick"].ravel()
            bins = np.quantile(p, np.linspace(0, 1, 6))
            which = np.clip(np.searchsorted(bins, p, side="right") - 1, 0, 4)
            res["pick_calibration_full"] = [
                {"mean_pred": round(float(p[which == b].mean()), 3),
                 "observed": round(float(is_pick.ravel()[which == b].mean()), 3),
                 "n": int((which == b).sum())} for b in range(5)]

            known = sub["decider_known"].to_numpy()
            if known.any():
                dec_true = sub.loc[known, "decider"].to_numpy()
                pd_full = scores["full"][0]["decider"][known]
                acc = names[known][np.arange(known.sum()), pd_full.argmax(1)] == dec_true
                pd_pop = scores["popularity"][0]["decider"][known]
                acc_pop = names[known][np.arange(known.sum()), pd_pop.argmax(1)] == dec_true
                res["decider_accuracy"] = {"n": int(known.sum()), "full": round(float(acc.mean()), 4),
                                           "popularity": round(float(acc_pop.mean()), 4),
                                           "random": round(1 / POOL_SIZE, 4)}
                veto_set = [list(o[:2]) + [d] for o, d in zip(sub.loc[known, "map_order"], dec_true)]
                res["veto_set_overlap_top3"] = {
                    "full": round(float(topk_hits(scores["full"][0]["played_set"][known], names[known], veto_set, 3).mean()), 4),
                    "share_sum_heuristic": round(float(topk_hits(scores_heur[known], names[known], veto_set, 3).mean()), 4),
                }
        report[f"bo{bo}"] = res
    logger.info("[%s] %s", split, json.dumps(report, ensure_ascii=False, indent=2))
    return report


# --------------------------------------------------------------------------- #
# Ana akış
# --------------------------------------------------------------------------- #
@dataclass
class VetoConfig:
    processed_dir: Path = Path("data/processed")
    models_dir: Path = Path("models")
    warmup_days: int = 90  # ilk 90 gün: oynama payı penceresi henüz dolmamış
    alphas: tuple = (1.0, 2.0, 5.0, 10.0)
    # False: test dönemi değerlendirilmez (alpha seçimi zaten validation'da); final fit yine tüm veriyle.
    evaluate_test: bool = True


def load_split_bounds(models_dir: Path) -> tuple[pd.Timestamp, pd.Timestamp]:
    """Kazanma modelinin kronolojik bölmesiyle aynı sınırlar (train.py metadata'sı) -- seri
    tahmini değerlendirmesinde iki model de test dönemini görmemiş olsun diye."""
    with open(models_dir / "model_metadata.json", encoding="utf-8") as f:
        md = json.load(f)
    return pd.Timestamp(md["val_date_range"][0]), pd.Timestamp(md["test_date_range"][0])


def load_veto_dataset(cfg: VetoConfig):
    from src.map_context import MapContext
    from src.team_history import load_team_history

    maps = pd.read_parquet(cfg.processed_dir / "maps_clean.parquet")
    veto = pd.read_parquet(cfg.processed_dir / "match_veto.parquet")
    veto = veto[veto["veto_status"] == "ok"].copy()
    veto = veto[veto["datetime"] >= veto["datetime"].min() + pd.Timedelta(days=cfg.warmup_days)]
    veto["best_of"] = veto["best_of"].astype(int)
    veto["map_order"] = veto["map_order"].map(list)
    veto["map_pool"] = veto["map_pool"].map(list)

    history = load_team_history(cfg.processed_dir)  # takım adı yerine geçmiş anahtarı
    ctx = MapContext(history.rename(maps))
    ctx_rows = ctx.build(history.rename(veto)[["match_id", "datetime", "team1", "team2", "map_pool"]]
                         .rename(columns={"match_id": "query_id"}))
    return veto.reset_index(drop=True), ctx_rows, ctx


def run(cfg: VetoConfig) -> dict:
    veto, ctx_rows, _ = load_veto_dataset(cfg)
    val_start, test_start = load_split_bounds(cfg.models_dir)
    train = veto[veto["datetime"] < val_start]
    val = veto[(veto["datetime"] >= val_start) & (veto["datetime"] < test_start)]
    test = veto[veto["datetime"] >= test_start]
    logger.info("Veto bölmesi -> train: %d | val: %d | test: %d maç", len(train), len(val), len(test))

    # alpha (pay küçültme gücü) validation'da seçiliyor
    best = None
    for alpha in cfg.alphas:
        m = VetoModel(FEATURES, alpha=alpha).fit(prepare(train, ctx_rows, alpha)[0])
        ll_val = m.loglik(prepare(val, ctx_rows, alpha)[0]).mean()
        logger.info("alpha=%.0f -> validation ort. log-olabilirlik %.4f (başlangıçlar: %s)",
                    alpha, ll_val, m.fit_info["objective_per_match"])
        if best is None or ll_val > best[0]:
            best = (ll_val, alpha, m)
    alpha = best[1]
    logger.info("Seçilen alpha: %.0f", alpha)

    # Baz çizgiler aynı modelin feature alt kümeleri (aynı alpha ile)
    models = {name: VetoModel(feats, alpha=alpha) for name, feats in FEATURE_SETS.items() if name != "full"}
    for m in models.values():
        m.fit(prepare(train, ctx_rows, alpha)[0])
    models["full"] = best[2]
    for f, wb, wp in zip(FEATURES, models["full"].W[BAN], models["full"].W[PICK]):
        logger.info("  %-16s ban: %+.3f  pick: %+.3f", f, wb, wp)

    report_val = evaluate(models, val, ctx_rows, "VALIDATION")
    report_test = None
    if cfg.evaluate_test:
        report_test = evaluate(models, test, ctx_rows, "TEST")
    else:
        logger.warning("--skip-test: veto modeli test döneminde değerlendirilmedi.")

    # Dağıtılacak model: aynı ayarlarla tüm veri
    final = VetoModel(FEATURES, alpha=alpha).fit(prepare(veto, ctx_rows, alpha)[0])
    out = {
        "model": final.to_dict(),
        "eval_model": models["full"].to_dict(),
        "formats": {str(k): [["start" if a == 0 else "other", "ban" if p == BAN else "pick"] for a, p in v]
                    for k, v in FORMATS.items()},
        "train_range": [str(train["datetime"].min()), str(train["datetime"].max())],
        "val_range": [str(val["datetime"].min()), str(val["datetime"].max())],
        "test_range": [str(test["datetime"].min()), str(test["datetime"].max())],
        "final_fit_matches": int(len(veto)),
        "validation": report_val,
        "test_evaluation": "yapıldı" if cfg.evaluate_test else "atlandı (--skip-test)",
        "test": report_test,
    }
    cfg.models_dir.mkdir(parents=True, exist_ok=True)
    with open(cfg.models_dir / "veto_model.json", "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2, ensure_ascii=False)
    logger.info("Kaydedildi -> %s", cfg.models_dir / "veto_model.json")
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Harita seçimi (veto) modeli eğitimi ve değerlendirmesi.")
    parser.add_argument("--processed-dir", type=Path, default=Path("data/processed"))
    parser.add_argument("--models-dir", type=Path, default=Path("models"))
    parser.add_argument("--skip-test", action="store_true", help="Test dönemini değerlendirme (yalnız validation)")
    args = parser.parse_args()
    run(VetoConfig(processed_dir=args.processed_dir, models_dir=args.models_dir, evaluate_test=not args.skip_test))


if __name__ == "__main__":
    main()
