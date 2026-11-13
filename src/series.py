"""
src/series.py
--------------
Seri tahmini: maçı (Bo1/Bo3/Bo5) kim kazanır?

Maçtan önce hangi haritaların oynanacağı belli değil. Seri olasılığı iki modelin
birleşimi:
    - veto modeli (src/veto.py): havuzdaki 7 haritanın her sıralamasının olasılığı
    - harita modeli (şampiyon, src/train.py): her harita için team1'in kazanma olasılığı q_m

Her sıralama haritaların oynanma sırasını belirler (Bo3: pick1, pick2, decider). Haritalar,
takım güçleri verildiğinde birbirinden bağımsız varsayılıyor; seri, bir takım gereken
haritayı alınca bitiyor. Sonuç, sıralamalar üzerinden olasılık ağırlıklı ortalama.

Harita modeli sadece oynanan haritalarla eğitildi; burada OYNANMAYAN haritalar için de
q_m gerekiyor. Maç seviyesi feature'lar (form, Elo, kadro...) haritadan bağımsız; haritaya
özel olanlar (map_elo, map_win_rate, map_experience) src/map_context.py'den, maç anındaki
hâliyle geliyor -- oynanan haritalarda features_engineered.parquet ile birebir aynı.

Kullanım:
    python -m src.series    -> validation ve test döneminde seri tahminini değerlendirir (models/series_eval.json)
    python -m src.series --skip-test   -> yalnız validation
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from src.symmetry import symmetric_proba
from src.veto import ALL_PERMS, POOL_SIZE, VetoModel, bootstrap_ci, build_feature_tensor

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("series")

# Sıralamada haritaların oynanma sırasındaki konumları (bkz. src/veto.py FORMATS)
PLAY_POSITIONS = {1: (6,), 3: (2, 3, 6), 5: (2, 3, 4, 5, 6)}
WINS_NEEDED = {1: 1, 3: 2, 5: 3}

# Kazanma modelinde haritaya bağlı kolonlar; geri kalan her şey maç seviyesinde
MAP_STATE_COLS = ("map_win_rate", "map_experience", "map_elo")


# --------------------------------------------------------------------------- #
# Seri olasılığı
# --------------------------------------------------------------------------- #
def series_from_maps(q: np.ndarray, P: np.ndarray, best_of: int) -> dict:
    """q (N, 7): team1'in her havuz haritasını kazanma olasılığı (havuz sırasında).
    P (N, 5040): veto sıralamalarının olasılığı (VetoModel.perm_distribution).

    Döner:
        team1_win      (N,)       seriyi team1'in kazanma olasılığı
        scores         {(w, l): (N,)} skor dağılımı, team1 açısından (ör. (2, 1))
        map_played     (N, 7)     haritanın gerçekten oynanma olasılığı
        map_in_veto    (N, 7)     haritanın vetodan çıkması (pick ya da decider; Bo3'te
                                  decider seri 1-1 olmazsa oynanmaz)
    """
    pos = PLAY_POSITIONS[best_of]
    need = WINS_NEEDED[best_of]
    order = ALL_PERMS[:, pos]                    # (5040, k) harita indeksleri, oynanma sırasıyla
    finished, reach = _series_dp(q[:, order], need)  # qs (N, 5040, k)

    scores = {s: (P * v).sum(1) for s, v in sorted(finished.items())}
    team1_win = sum(v for (w, _), v in scores.items() if w == need)

    onehot = np.eye(POOL_SIZE)[order]            # (5040, k, 7)
    map_played = np.einsum("np,npk,pkm->nm", P, reach, onehot)
    map_in_veto = P @ onehot.sum(1)
    return {"team1_win": team1_win, "scores": scores, "map_played": map_played, "map_in_veto": map_in_veto}


def series_for_lineup(q_seq: np.ndarray, best_of: int) -> dict:
    """Haritalar belliyken: q_seq (N, k) oynanma sırasında (pick'ler, en sonda decider).
    Kazanan pick sırasından bağımsız; skor dağılımı (ör. 2-0 ile 2-1) decider'a bağlı."""
    need = WINS_NEEDED[best_of]
    if q_seq.shape[1] != len(PLAY_POSITIONS[best_of]):
        raise ValueError(f"Bo{best_of} için {len(PLAY_POSITIONS[best_of])} harita gerekli.")
    finished, _ = _series_dp(q_seq, need)
    scores = dict(sorted(finished.items()))
    team1_win = sum(v for (w, _), v in scores.items() if w == need)
    return {"team1_win": team1_win, "scores": scores}


def _series_dp(qs: np.ndarray, need: int) -> tuple[dict[tuple[int, int], np.ndarray], np.ndarray]:
    """qs (..., k): sıradaki k haritada team1'in kazanma olasılığı. Seri, bir takım `need`
    haritaya ulaşınca biter. Döner: bitiş skoru -> olasılık (...), k. haritaya gelinme olasılığı (..., k)."""
    k_maps = qs.shape[-1]
    states = {(0, 0): np.ones(qs.shape[:-1])}
    finished: dict[tuple[int, int], np.ndarray] = {}
    reach = np.zeros(qs.shape)
    for k in range(k_maps):
        nxt: dict[tuple[int, int], np.ndarray] = {}
        for (w, l), p in states.items():
            reach[..., k] += p
            for (dw, dl), pk in (((1, 0), qs[..., k]), ((0, 1), 1 - qs[..., k])):
                s = (w + dw, l + dl)
                target = finished if need in s else nxt
                target[s] = target.get(s, 0) + p * pk
        states = nxt
    return finished, reach


def map_feature_rows(base: pd.DataFrame, ctx_rows: pd.DataFrame, feature_cols: list[str],
                     category_levels: dict) -> pd.DataFrame:
    """Her maçın tek satırlık maç seviyesi feature'larını (base, index = query_id) havuzdaki
    her harita için çoğaltıp haritaya özel kolonları MapContext değerleriyle değiştirir.
    ctx_rows sırası korunur (sorgu x havuz sırası)."""
    rows = base.loc[ctx_rows["query_id"].to_numpy()].reset_index(drop=True).copy()
    rows["map_name"] = ctx_rows["map_name"].to_numpy()
    for side in ("team1", "team2"):
        for c in MAP_STATE_COLS:
            rows[f"{side}_{c}"] = ctx_rows[f"{side}_{c}"].to_numpy()
    rows["diff_map_win_rate"] = rows["team1_map_win_rate"] - rows["team2_map_win_rate"]
    rows["diff_map_elo"] = rows["team1_map_elo"] - rows["team2_map_elo"]
    X = rows[feature_cols].copy()
    for c, levels in category_levels.items():
        if c in X.columns:
            X[c] = pd.Categorical(X[c].astype(str), categories=levels)
    return X


# --------------------------------------------------------------------------- #
# Değerlendirme
# --------------------------------------------------------------------------- #
def _metrics(y: np.ndarray, p: np.ndarray) -> dict:
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return {
        "log_loss": round(float(-(y * np.log(p) + (1 - y) * np.log(1 - p)).mean()), 4),
        "brier": round(float(((p - y) ** 2).mean()), 4),
        "roc_auc": round(float(roc_auc_score(y, p)), 4),
        "accuracy": round(float(((p >= 0.5) == y).mean()), 4),
    }


def _nll(y: np.ndarray, p: np.ndarray) -> np.ndarray:
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return -(y * np.log(p) + (1 - y) * np.log(1 - p))


def oracle_series(q: np.ndarray, P: np.ndarray, names: np.ndarray, veto: pd.DataFrame) -> np.ndarray:
    """Oynanan haritaları bilen 'kâhin' (üst sınır). Bo3: gerçek pick'ler; decider biliniyorsa
    gerçek decider, bilinmiyorsa (2-0) modelin pick'lere koşullu decider dağılımı."""
    out = np.empty(len(veto))
    for i, r in enumerate(veto.itertuples(index=False)):
        pool = list(names[i])
        p1, p2 = pool.index(r.map_order[0]), pool.index(r.map_order[1])
        a, b = q[i, p1], q[i, p2]
        if r.decider is not None:
            c = q[i, pool.index(r.decider)]
        else:
            ok = (ALL_PERMS[:, 2] == p1) & (ALL_PERMS[:, 3] == p2)
            w = P[i, ok]
            c = float((w * q[i, ALL_PERMS[ok, 6]]).sum() / w.sum())
        out[i] = a * b + (a * (1 - b) + (1 - a) * b) * c
    return out


def evaluate_series(processed_dir: Path, models_dir: Path, evaluate_test: bool = True) -> dict:
    """Validation ve test dönemlerinde ayrı ayrı. Karar (ör. haritaları veto olasılığıyla mı
    eşit mi ağırlıklandırmak) validation'a göre verilir, test sadece rapor. evaluate_test=False:
    test dönemi hiç değerlendirilmez (yeni model kilitli testten önce)."""
    with open(models_dir / "model_metadata.json", encoding="utf-8") as f:
        md = json.load(f)
    periods = {
        "validation": (pd.Timestamp(md["val_date_range"][0]), pd.Timestamp(md["test_date_range"][0])),
    }
    if evaluate_test:
        periods["test"] = (pd.Timestamp(md["test_date_range"][0]), pd.Timestamp.max)
    report = {name: _evaluate_period(processed_dir, models_dir, md, *bounds) for name, bounds in periods.items()}
    if not evaluate_test:
        report["test"] = None
        report["test_evaluation"] = "atlandı (--skip-test)"
    report["model_version"] = md.get("model_version")
    logger.info("Seri tahmini değerlendirmesi:\n%s", json.dumps(report, ensure_ascii=False, indent=2))
    with open(models_dir / "series_eval.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
    logger.info("Kaydedildi -> %s", models_dir / "series_eval.json")
    return report


def _evaluate_period(processed_dir: Path, models_dir: Path, md: dict,
                     start: pd.Timestamp, end: pd.Timestamp) -> dict:
    from src.map_context import MapContext

    with open(models_dir / "veto_model.json", encoding="utf-8") as f:
        vmd = json.load(f)
    # İkisi de sadece train dönemiyle eğitilmiş. (Harita modelinin sigmoid kalibrasyonu
    # validation'da öğrenildi -- iki parametrelik monoton bir dönüşüm, validation sonuçlarını
    # çok az iyimser yapabilir.)
    win_model = joblib.load(models_dir / "champion_model_eval.pkl")
    veto_model = VetoModel.from_dict(vmd["eval_model"])

    maps = pd.read_parquet(processed_dir / "maps_clean.parquet")
    feats = pd.read_parquet(processed_dir / "features_engineered.parquet")
    veto = pd.read_parquet(processed_dir / "match_veto.parquet")
    feats["bestOf"] = feats["bestOf"].fillna(-1).astype(int).astype(str)
    feats["tier"] = feats["tier"].astype(str)

    # Test dönemindeki tüm maçlar: seri skoru geçerli, harita havuzu belli, en az bir harita
    # satırı var (maç seviyesi feature'lar oradan). Veto verisi eksik maçlar da dahil --
    # seri sonucu biliniyor; 'kâhin' karşılaştırması sadece veto verisi tam olanlarda.
    base = feats.sort_values("game_id").drop_duplicates("match_id").set_index("match_id")
    veto = veto[(veto["datetime"] >= start) & (veto["datetime"] < end) & veto["match_id"].isin(base.index)
                & (veto["map_pool"].map(len) == POOL_SIZE)].copy()
    veto["best_of"] = veto["best_of"].astype(float)
    need = veto["best_of"].map(WINS_NEEDED)
    valid = veto["veto_status"].isin(["ok", "missing_maps"]) & \
        (veto[["score1", "score2"]].max(axis=1) == need) & (veto[["score1", "score2"]].min(axis=1) < need)
    veto = veto[valid].copy()
    veto["map_order"] = veto["map_order"].map(list)
    veto["map_pool"] = veto["map_pool"].map(list)
    veto["best_of"] = veto["best_of"].astype(int)
    y_all = (veto["score1"] > veto["score2"]).astype(float).to_numpy()

    ctx = MapContext(maps)
    ctx_rows = ctx.build(veto[["match_id", "datetime", "team1", "team2", "map_pool"]]
                         .rename(columns={"match_id": "query_id"}))
    X_win = map_feature_rows(base, ctx_rows, md["feature_cols"], md.get("category_levels", {}))
    q_all = symmetric_proba(win_model, X_win).reshape(len(veto), POOL_SIZE)
    Xv, names_all = build_feature_tensor(ctx_rows, veto["match_id"].to_numpy(), veto_model.alpha)

    report: dict = {"from": str(veto["datetime"].min()), "to": str(veto["datetime"].max()),
                    "win_model": md["champion_model_name"]}
    for bo in (3, 1):
        sel = (veto["best_of"] == bo).to_numpy()
        if sel.sum() < 30:
            continue
        sub, y, q, names = veto[sel], y_all[sel], q_all[sel], names_all[sel]
        P = veto_model.perm_distribution(Xv[sel], bo)
        P_uniform = np.full_like(P, 1.0 / P.shape[1])
        model = series_from_maps(q, P, bo)
        equal = series_from_maps(q, P_uniform, bo)
        elo_diff = base.loc[sub["match_id"], "team1_elo"].to_numpy() - base.loc[sub["match_id"], "team2_elo"].to_numpy()
        elo = 1.0 / (1.0 + 10 ** (-elo_diff / 400.0))

        preds = {"veto_x_map_model": model["team1_win"], "equal_map_weights": equal["team1_win"], "elo_only": elo}
        res: dict = {"n": int(sel.sum()), "team1_win_rate": round(float(y.mean()), 4),
                     "metrics": {k: _metrics(y, p) for k, p in preds.items()}}
        res["log_loss_diff_vs_model"] = {}
        for k, p in preds.items():
            if k == "veto_x_map_model":
                continue
            mean, lo, hi = bootstrap_ci(_nll(y, p) - _nll(y, model["team1_win"]))
            res["log_loss_diff_vs_model"][k] = {"mean": round(mean, 4), "ci95": [round(lo, 4), round(hi, 4)],
                                                "note": "pozitif = model daha iyi"}

        # Harita bilgisinin etkisi (önceki ölçümle aynı soru): gerçek haritaları bilmek
        # seri olasılığını ne kadar değiştiriyor? Sadece veto verisi tam olan maçlarda.
        if bo == 3:
            full = (sub["veto_status"] == "ok").to_numpy()
            if full.sum() >= 30:
                orc = oracle_series(q[full], P[full], names[full], sub[full])
                mdl = model["team1_win"][full]
                res["oracle_subset"] = {
                    "n": int(full.sum()),
                    "metrics": {"veto_x_map_model": _metrics(y[full], mdl),
                                "oracle_known_maps": _metrics(y[full], orc),
                                "equal_map_weights": _metrics(y[full], equal["team1_win"][full])},
                    "median_abs_shift_pp": round(float(np.median(np.abs(orc - mdl)) * 100), 2),
                    "favorite_flips_pct": round(float(((orc >= 0.5) != (mdl >= 0.5)).mean() * 100), 2),
                }

            # Skor dağılımı (2-0 / 2-1 / 1-2 / 0-2) ve kalibrasyon
            score_true = list(zip(sub["score1"].astype(int), sub["score2"].astype(int)))
            p_true = np.array([model["scores"][s][i] for i, s in enumerate(score_true)])
            p_true_eq = np.array([equal["scores"][s][i] for i, s in enumerate(score_true)])
            res["score_log_loss"] = {"veto_x_map_model": round(float(-np.log(p_true).mean()), 4),
                                     "equal_map_weights": round(float(-np.log(p_true_eq).mean()), 4)}
            res["score_predicted_vs_observed"] = {
                f"{w}-{l}": {"predicted": round(float(model["scores"][(w, l)].mean()), 4),
                             "observed": round(float(np.mean([s == (w, l) for s in score_true])), 4)}
                for (w, l) in sorted(model["scores"])}

        p = model["team1_win"]
        bins = np.quantile(p, np.linspace(0, 1, 6))
        which = np.clip(np.searchsorted(bins, p, side="right") - 1, 0, 4)
        res["calibration"] = [{"mean_pred": round(float(p[which == b].mean()), 3),
                               "observed": round(float(y[which == b].mean()), 3),
                               "n": int((which == b).sum())} for b in range(5)]
        report[f"bo{bo}"] = res
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Seri tahmininin validation / test dönemi değerlendirmesi.")
    parser.add_argument("--processed-dir", type=Path, default=Path("data/processed"))
    parser.add_argument("--models-dir", type=Path, default=Path("models"))
    parser.add_argument("--skip-test", action="store_true", help="Test dönemini değerlendirme (yalnız validation)")
    args = parser.parse_args()
    evaluate_series(args.processed_dir, args.models_dir, evaluate_test=not args.skip_test)


if __name__ == "__main__":
    main()
