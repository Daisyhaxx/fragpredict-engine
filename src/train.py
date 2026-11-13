"""
src/train.py
-------------
data/processed/features_engineered.parquet dosyasını kullanarak CS2 harita-kazanan
tahmin modelini eğitir.

Adımlar:
    1. KRONOLOJİK split (asla rastgele split değil — geçmişle geleceği eğit/test
       arasında karıştırmak, zaman serisi verisinde en klasik leakage kaynağıdır)
    2. Logistic Regression, XGBoost, LightGBM ve CatBoost'u aynı split üzerinde
       karşılaştırır. Şampiyon VALIDATION log-loss'una göre seçilir; test seti sadece
       seçimden sonra rapor için kullanılır.
    3. Kazanan modeli isotonic regression ile KALİBRE eder (ham ağaç modeli olasılıkları
       genelde aşırı-güvenli/az-güvenli olur; API'de "win probability" göstereceğimiz
       için kalibrasyon şart)
    4. Feature importance çıkarır ve görselleştirir
    5. Modeli + metadata'yı models/ klasörüne kaydeder (predict.py ve api/main.py
       bunları doğrudan yükleyecek)

Sıradan bağımsızlık (bkz. src/symmetry.py): her split bölümü KENDİ İÇİNDE ayna
satırlarla (takımlar yer değiştirmiş, etiket ters) genişletilir ve TÜM tahminler/
değerlendirmeler iki sıranın ortalamasıyla (symmetric_proba) yapılır -- predict.py
ile aynı fonksiyon, yani raporlanan metrikler servisin gerçekte ürettiği tahmini ölçer.

Kullanım:
    python -m src.train --features-path data/processed/features_engineered.parquet --output-dir models
    python -m src.train --skip-test   # test dönemini hiç değerlendirmeden (bkz. TrainConfig.evaluate_test)
"""

from __future__ import annotations

import argparse
import json
import logging
from dataclasses import dataclass
from pathlib import Path

import catboost as cb
import joblib
import lightgbm as lgb
import matplotlib
import numpy as np
import optuna
import pandas as pd
import xgboost as xgb

matplotlib.use("Agg")  # PyCharm/headless ortamda güvenli backend
import matplotlib.pyplot as plt
from sklearn.base import clone
from sklearn.calibration import CalibratedClassifierCV, calibration_curve
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score
from sklearn.model_selection import TimeSeriesSplit
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import StandardScaler

from src.pipeline import PERF_FORM_SUFFIXES
from src.symmetry import augment_with_mirror, order_asymmetry, symmetric_proba

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("train")

# Özellik seti / güç puanı sürümü: metadata'ya ve API yanıtlarına yazılır, canlı tahmin
# kayıtlarında hangi modelin çalıştığı ayırt edilsin diye. Özellik seti ya da puan sistemi
# değişince artırılır. "elo-43": takım adı Elo'su + 43 özellik (Faz 3 öncesi).
MODEL_VERSION = "pg-28"


# --------------------------------------------------------------------------- #
# Konfigürasyon
# --------------------------------------------------------------------------- #
@dataclass
class TrainConfig:
    features_path: Path
    output_dir: Path
    # Kronolojik bölme SABİT TARİH sınırlarıyla: train < val_start <= val < test_start <= test.
    # Yeni veri geldikçe bölümler kaymaz; yeni haftalar testin sonuna eklenir. Sınırlar,
    # 24 Ekim 2026 verisindeki eski %70/%15/%15 satır bölmesinin ilk validation ve ilk test
    # satırı (test_start = experiments/harness TEST_START). Bölme maç bazındadır: maç,
    # haritalarının en erken datetime'ına göre tek bir bölüme düşer (eski satır bölmesi
    # 5457835 numaralı maçı train ile validation arasında bölüyordu).
    val_start: str = "2025-11-07 13:10:00"
    test_start: str = "2026-05-28 20:00:00"

    target_col: str = "team1_map_win"
    tune_hyperparams: bool = True
    optuna_n_trials: int = 40
    optuna_n_splits: int = 4
    final_fit: bool = True  # değerlendirme sonrası dağıtılacak modeli tüm veriyle yeniden eğit
    seed: int = 42  # tüm modellerin ve Optuna'nın seed'i -- seçimin şansa duyarlılığını ölçmek için değiştirilebilir
    # False: test dönemi HİÇ değerlendirilmez (metrik, kalibrasyon eğrisi, sınıf dengesi yok);
    # seçim ve kalibrasyon zaten validation'da. Yeni bir model, kilitli test bir kez ve ayrıca
    # çalıştırılana kadar bu kipte eğitilir (CLI: --skip-test). Final fit yine tüm veriyle.
    evaluate_test: bool = True

    # 28 sayısal özellik (Faz 3, experiments/phase2 `ph2_4a_dropL1`). Sıra deneydekiyle aynı:
    # eski 43 kolonun kalanları eski sırasıyla, en sonda diff_pg. Çıkarılanlar: takım adı
    # Elo'su (yerine oyuncu puanı diff_pg), form_last10 / form_career / map_win_rate /
    # team_kddiff_form üçlüleri (L1 her walk-forward bloğunda attı) ve team1_h2h_matches_played
    # (ayna eğitimli LR'da ağırlığı tam sıfır).
    numeric_features: tuple = (
        "team1_form_last5", "team2_form_last5",
        "team1_h2h_win_rate",
        "team1_map_experience", "team1_map_elo",
        "team2_map_experience", "team2_map_elo",
        "team1_team_adr_form", "team1_team_kast_form",
        "team2_team_adr_form", "team2_team_kast_form",
        "team1_roster_avg_experience", "team2_roster_avg_experience",
        "team1_rest_days", "team2_rest_days",
        "team1_streak", "team2_streak",
        "team1_roster_overlap_prev", "team2_roster_overlap_prev",
        "diff_form_last5", "diff_map_elo", "diff_h2h_win_rate",
        "diff_team_adr_form", "diff_team_kast_form",
        "diff_rest_days", "diff_streak", "diff_roster_overlap_prev",
        "diff_pg",
    )
    categorical_features: tuple = ("map_name", "tier", "bestOf")


# --------------------------------------------------------------------------- #
# Veri hazırlama
# --------------------------------------------------------------------------- #
def load_and_prepare(cfg: TrainConfig) -> pd.DataFrame:
    df = pd.read_parquet(cfg.features_path)
    df = df.sort_values("datetime").reset_index(drop=True)

    # Sadece pipeline.py'de gerçekten üretilen kolonları kullan (savunmacı kontrol)
    missing_num = [c for c in cfg.numeric_features if c not in df.columns]
    if missing_num:
        logger.warning("Beklenen numeric feature'lar eksik, atlanacak: %s", missing_num)

    df["bestOf"] = df["bestOf"].fillna(-1).astype(int).astype(str)
    df["tier"] = df["tier"].astype(str)
    df["map_name"] = df["map_name"].astype(str)

    return df


def chronological_split(df: pd.DataFrame, cfg: TrainConfig):
    val_start, test_start = pd.Timestamp(cfg.val_start), pd.Timestamp(cfg.test_start)
    if not val_start < test_start:
        raise ValueError(f"val_start ({val_start}) test_start'tan ({test_start}) önce olmalı")

    # Maç bazında: bir maçın tüm haritaları, maçın en erken harita zamanına göre aynı bölüme
    match_time = df.groupby("match_id")["datetime"].transform("min")
    in_train = match_time < val_start
    in_test = match_time >= test_start
    train_df = df[in_train]
    val_df = df[~in_train & ~in_test]
    test_df = df[in_test]

    if min(len(train_df), len(val_df), len(test_df)) == 0:
        raise ValueError("Bölümlerden biri boş -- tarih sınırlarını ve verinin tarih aralığını kontrol et")

    logger.info("Bölme sınırları (sabit) -> val_start: %s | test_start: %s", val_start, test_start)
    for name, part in (("train", train_df), ("val", val_df), ("test", test_df)):
        logger.info("Split -> %-5s: %5d satır, %4d maç (%s -> %s)", name, len(part), part["match_id"].nunique(),
                    part["datetime"].min(), part["datetime"].max())
    return train_df, val_df, test_df


def firepower_fill_from_table(df: pd.DataFrame) -> dict[str, float]:
    """Tahminde oyuncu verisi olmayan kadronun ADR/KAST formu: eğitim tablosundaki team1 ve team2
    doldurma değerlerinin (kolon medyanı; medyanla doldurmak medyanı değiştirmez) ortalaması, iki
    tarafa da aynı değer. Kaynakta team1 çoğunlukla güçlü taraf olduğu için iki medyan farklı
    (ör. ADR 73,25 / 72,78); tahminde taraf başına değer kullanmak takım sırasını sonuca sokardı."""
    fill = {}
    for suffix in PERF_FORM_SUFFIXES:
        a, b = f"team1_team{suffix}", f"team2_team{suffix}"
        fill[a] = fill[b] = (float(df[a].median()) + float(df[b].median())) / 2
    return fill


def carried_series_dependence(meta_path: Path) -> dict | None:
    """Seri etkisi σ (src/series.py, `series_dependence`) eğitimle değil, harita modelinin
    walk-forward tahminleriyle ayrıca uydurulur ve model metadata'sına yazılır (`python -m src.series
    --set-sigma`). Yeniden eğitimde AYNI model sürümü için korunur; sürüm değişince düşer (seri
    tahmini bağımsız haritalara döner, σ yeni modelle yeniden uydurulmalı)."""
    if not meta_path.exists():
        return None
    try:
        with open(meta_path, encoding="utf-8") as f:
            dep = json.load(f).get("series_dependence")
    except (OSError, json.JSONDecodeError):
        return None
    if not dep:
        return None
    if dep.get("map_model_version") == MODEL_VERSION:
        logger.info("Seri etkisi korunuyor: σ=%s (harita modeli %s)", dep.get("sigma"), MODEL_VERSION)
        return dep
    logger.warning("Önceki metadata'daki seri etkisi (σ=%s) '%s' modeli için uydurulmuş; yeni sürüm '%s' -> "
                   "düşürüldü, seri tahmini bağımsız haritalarla. σ yeniden uydurulmalı.",
                   dep.get("sigma"), dep.get("map_model_version"), MODEL_VERSION)
    return None


def build_category_levels(df: pd.DataFrame, cfg: TrainConfig) -> dict[str, list[str]]:
    """Kategorik kolonların (map_name, tier, bestOf) TÜM veri setindeki değer listesi.

    Neden: her split kendi içinde astype('category') yapılırsa, sadece test döneminde
    görülen bir değer (ör. 2026'da havuza giren Cache) eğitimde hiç tanımlanmamış olur
    ve XGBoost 'Found a category not in the training set' hatası verir. Ortak liste
    sadece değer İSİMLERİNİ içerir, etiket bilgisi taşımaz -- leakage değildir. Modelin
    o harita hakkında eğitimden öğrendiği bir şey yine olmaz (soğuk başlangıç)."""
    return {c: sorted(df[c].astype(str).unique()) for c in cfg.categorical_features if c in df.columns}


def get_xy(df: pd.DataFrame, cfg: TrainConfig, feature_cols: list, category_levels: dict):
    X = df[feature_cols].copy()
    for c, levels in category_levels.items():
        if c in X.columns:
            X[c] = pd.Categorical(X[c].astype(str), categories=levels)
    y = df[cfg.target_col].astype(int)
    return X, y


# --------------------------------------------------------------------------- #
# Hiperparametre optimizasyonu (Optuna, ZAMAN-SERİSİ uyumlu CV)
# --------------------------------------------------------------------------- #
def tune_xgboost_optuna(X_train: pd.DataFrame, y_train: pd.Series, n_trials: int, n_splits: int,
                        seed: int = 42) -> dict:
    """XGBoost hiperparametrelerini Optuna ile arar.

    KRİTİK: sklearn'ün varsayılan KFold'u RASTGELE böler -- zaman serisi verisinde bu,
    geleceğin geçmişi tahmin etmek için kullanılmasına (leakage) yol açar. Bunun yerine
    TimeSeriesSplit kullanıyoruz: her fold'da eğitim seti SADECE validasyon setinden
    KRONOLOJİK OLARAK ÖNCEKİ verilerden oluşur (expanding window).

    X_train ayna satırsız verilmeli: ayna satırlar fold'a bölündükten SONRA, sadece
    fold'un eğitim kısmına eklenir (önceden eklense TimeSeriesSplit bir haritayı ve
    aynasını farklı fold'lara düşürüp leakage yaratırdı).
    """
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    tscv = TimeSeriesSplit(n_splits=n_splits)

    def objective(trial: optuna.Trial) -> float:
        params = {
            "n_estimators": trial.suggest_int("n_estimators", 100, 600),
            "max_depth": trial.suggest_int("max_depth", 2, 6),
            "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.15, log=True),
            "subsample": trial.suggest_float("subsample", 0.5, 1.0),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.5, 1.0),
            "reg_lambda": trial.suggest_float("reg_lambda", 0.1, 10.0, log=True),
            "reg_alpha": trial.suggest_float("reg_alpha", 1e-3, 5.0, log=True),
            "min_child_weight": trial.suggest_int("min_child_weight", 1, 20),
        }
        fold_losses = []
        for fold_train_idx, fold_val_idx in tscv.split(X_train):
            X_tr, y_tr = augment_with_mirror(X_train.iloc[fold_train_idx], y_train.iloc[fold_train_idx])
            X_va, y_va = X_train.iloc[fold_val_idx], y_train.iloc[fold_val_idx]
            model = xgb.XGBClassifier(
                **params, eval_metric="logloss", enable_categorical=True,
                tree_method="hist", random_state=seed,
            )
            model.fit(X_tr, y_tr)
            proba = symmetric_proba(model, X_va)
            fold_losses.append(log_loss(y_va, proba))
        return float(np.mean(fold_losses))

    # Sabit seed: aynı veriyle her çalıştırma aynı ayarları bulsun (yoksa sonuçlar
    # çalıştırmadan çalıştırmaya ±0.005 AUC oynuyor ve gerçek iyileşmeyle karışıyor)
    study = optuna.create_study(direction="minimize", study_name="xgboost_cs2",
                                sampler=optuna.samplers.TPESampler(seed=seed))
    study.optimize(objective, n_trials=n_trials, show_progress_bar=False)

    logger.info("Optuna tamamlandı -> %d deneme, en iyi ortalama fold LogLoss: %.4f",
                n_trials, study.best_value)
    logger.info("En iyi hiperparametreler: %s", study.best_params)
    return study.best_params


# --------------------------------------------------------------------------- #
# Model eğitimi
# --------------------------------------------------------------------------- #
def train_xgboost(X_train, y_train, X_val, y_val, params: dict | None = None, seed: int = 42) -> xgb.XGBClassifier:
    default_params = dict(
        n_estimators=500, max_depth=4, learning_rate=0.03,
        subsample=0.8, colsample_bytree=0.8, reg_lambda=1.0,
    )
    final_params = {**default_params, **(params or {})}
    model = xgb.XGBClassifier(
        **final_params,
        eval_metric="logloss",
        enable_categorical=True,
        tree_method="hist",
        early_stopping_rounds=30,
        random_state=seed,
    )
    model.fit(X_train, y_train, eval_set=[(X_val, y_val)], verbose=False)
    logger.info("XGBoost eğitildi -> best_iteration: %s", model.best_iteration)
    return model


def train_lightgbm(X_train, y_train, X_val, y_val, cat_cols, seed: int = 42) -> lgb.LGBMClassifier:
    model = lgb.LGBMClassifier(
        n_estimators=500,
        max_depth=4,
        learning_rate=0.03,
        subsample=0.8,
        colsample_bytree=0.8,
        reg_lambda=1.0,
        random_state=seed,
        verbosity=-1,
    )
    model.fit(
        X_train, y_train,
        eval_set=[(X_val, y_val)],
        eval_metric="binary_logloss",
        categorical_feature=[c for c in cat_cols if c in X_train.columns],
        callbacks=[lgb.early_stopping(30, verbose=False)],
    )
    logger.info("LightGBM eğitildi -> best_iteration: %s", model.best_iteration_)
    return model


def train_catboost(X_train, y_train, X_val, y_val, cat_cols, seed: int = 42) -> cb.CatBoostClassifier:
    """CatBoost, XGBoost/LightGBM'den farklı olarak kategori kolonlarını (map_name,
    tier, bestOf) 'category' dtype'a çevirmeye gerek duymadan, cat_features listesiyle
    doğrudan işleyebiliyor -- kendi içinde farklı bir kategori kodlama stratejisi
    (ordered target statistics) kullanıyor."""
    model = cb.CatBoostClassifier(
        iterations=500,
        depth=4,
        learning_rate=0.03,
        l2_leaf_reg=3.0,
        cat_features=[c for c in cat_cols if c in X_train.columns],
        eval_metric="Logloss",
        random_state=seed,
        early_stopping_rounds=30,
        verbose=False,
    )
    model.fit(X_train, y_train, eval_set=(X_val, y_val), verbose=False)
    logger.info("CatBoost eğitildi -> best_iteration: %s", model.get_best_iteration())
    return model


def make_logistic_regression(numeric_cols) -> Pipeline:
    """Eğitilmemiş LR pipeline'ı (deney düzeneği de walk-forward ölçümünde bunu kullanabilsin)."""
    return make_pipeline(
        ColumnTransformer(
            [("num", SimpleImputer(strategy="constant", fill_value=0.5), list(numeric_cols))],
            remainder="drop", verbose_feature_names_out=False,
        ),
        StandardScaler(),
        LogisticRegression(max_iter=1000),
    )


def train_logistic_regression(X_train, y_train, numeric_cols) -> Pipeline:
    """Sadece numerik feature'larla doğrusal model. Hem ağaç modellerinin gerçekten
    ekstra sinyal yakalayıp yakalamadığının sağlaması, hem de tam bir şampiyon adayı.

    Tek bir pipeline olarak döner ki symmetric_proba ve predict.py diğer modellerle aynı
    şekilde (ham feature tablosu üzerinden) çağırabilsin. Sadece sklearn bileşenleri
    kullanılıyor: özel bir fonksiyon (ör. lambda) pickle edilemez ya da yüklenirken
    train.py'yi -- ve eğitim bağımlılıklarını -- servis imajına import ettirirdi."""
    model = make_logistic_regression(numeric_cols)
    model.fit(X_train, y_train)
    return model


# --------------------------------------------------------------------------- #
# Değerlendirme
# --------------------------------------------------------------------------- #
def evaluate(name: str, y_true, y_proba) -> dict:
    metrics = {
        "model": name,
        "roc_auc": roc_auc_score(y_true, y_proba),
        "log_loss": log_loss(y_true, y_proba),
        "brier_score": brier_score_loss(y_true, y_proba),
        "accuracy_at_0.5": float(((y_proba >= 0.5).astype(int) == y_true).mean()),
    }
    logger.info(
        "[%s] ROC-AUC: %.4f | LogLoss: %.4f | Brier: %.4f | Acc@0.5: %.4f",
        name, metrics["roc_auc"], metrics["log_loss"], metrics["brier_score"], metrics["accuracy_at_0.5"],
    )
    return metrics


def compare_models(models: dict, X, y, split_name: str) -> pd.DataFrame:
    """Modelleri tek bir bölümde, servisle aynı symmetric_proba ile ölçüp tabloyu loglar."""
    table = pd.DataFrame([evaluate(name, y, symmetric_proba(m, X)) for name, m in models.items()])
    table = table.set_index("model")
    logger.info("\n--- Model karşılaştırma tablosu (%s) ---\n%s", split_name, table.round(4).to_string())
    return table


# --------------------------------------------------------------------------- #
# Final fit: seçilen modeli TÜM veriye yeniden eğitmek
# --------------------------------------------------------------------------- #
def refit_on_all_data(model, X_all: pd.DataFrame, y_all: pd.Series, cat_cols: list):
    """Değerlendirmede seçilen modeli AYNI hiperparametrelerle tüm veriye (train+val+test)
    yeniden eğitir.

    Neden: değerlendirme modeli, test ve validation dönemlerini (son ~1 yıl) hiç
    görmüyor. Ölçüm için doğru olan bu; ama canlı tahminde en güncel dinamikleri
    (kadrolar, harita havuzu) öğrenmemiş bir model kullanmak demek. Değerlendirme
    bir kere yapıldıktan sonra, dağıtılacak model tüm veriyle eğitilir.

    Early stopping için ayrılacak veri kalmadığından ağaç sayısı, değerlendirme
    çalışmasında early stopping'in bulduğu en iyi iterasyona sabitlenir.

    Döner: (model, boyut açıklaması -- ör. "347 ağaç")
    """
    if isinstance(model, Pipeline):
        # Logistic Regression: early stopping yok, aynı pipeline sıfırdan eğitilir
        final = clone(model).fit(X_all, y_all)
        logger.info("Final fit tamamlandı -> %s, %d satır", type(model[-1]).__name__, len(X_all))
        return final, "doğrusal model"

    if isinstance(model, xgb.XGBClassifier):
        params = model.get_params()
        params.pop("early_stopping_rounds", None)
        best_it = getattr(model, "best_iteration", None)
        if best_it is not None:
            params["n_estimators"] = best_it + 1
        final = xgb.XGBClassifier(**params)
        final.fit(X_all, y_all, verbose=False)
        n_trees = params["n_estimators"]
    elif isinstance(model, lgb.LGBMClassifier):
        params = model.get_params()
        params["n_estimators"] = getattr(model, "best_iteration_", None) or params["n_estimators"]
        final = lgb.LGBMClassifier(**params)
        final.fit(X_all, y_all, categorical_feature=[c for c in cat_cols if c in X_all.columns])
        n_trees = params["n_estimators"]
    elif isinstance(model, cb.CatBoostClassifier):
        params = model.get_params()
        params.pop("early_stopping_rounds", None)
        params["iterations"] = model.get_best_iteration() + 1
        final = cb.CatBoostClassifier(**params)
        final.fit(X_all, y_all, verbose=False)
        n_trees = params["iterations"]
    else:
        raise TypeError(f"Final fit desteklenmeyen model tipi: {type(model).__name__}")

    logger.info("Final fit tamamlandı -> %s, %d satır, %d ağaç", type(model).__name__, len(X_all), n_trees)
    return final, f"{n_trees} ağaç"


# --------------------------------------------------------------------------- #
# Kalibrasyon
# --------------------------------------------------------------------------- #
def calibrate_model(model, method: str, X_val, y_val):
    """sklearn >=1.6 'cv=prefit' parametresini kaldırıp yerine FrozenEstimator sarmalayıcısını
    getirdi. Eski sürümlerle de çalışması için iki yolu da deniyoruz."""
    try:
        from sklearn.frozen import FrozenEstimator
        calibrated = CalibratedClassifierCV(FrozenEstimator(model), method=method)
        calibrated.fit(X_val, y_val)
    except ImportError:
        calibrated = CalibratedClassifierCV(model, method=method, cv="prefit")
        calibrated.fit(X_val, y_val)
    return calibrated


def select_best_calibration(model, X_val, y_val, min_isotonic_samples: int = 5000):
    """Isotonic ve sigmoid (Platt) kalibrasyonunu VALİDASYON setinde karşılaştırıp
    en iyisini seçer -- test setine bu karar aşamasında hiç dokunulmaz.

    ÖNEMLİ: isotonic regression, küçük validation setlerinde (kabaca <5000 satır)
    "basamaklı" (piecewise-constant/step) bir eğriye yakınsama eğilimindedir. Bu,
    validation log-loss'ta iyi görünse bile, üretimde çok farklı maçların aynı
    olasılık değerine yuvarlanmasına (çözünürlük kaybı) yol açar -- bu da API
    kullanıcısına anlamsız/güvensiz görünür. Bu yüzden validation seti yeterince
    büyük değilse isotonic aday listesinden tamamen çıkarılır.

    X_val ayna satırsız verilir: kalibratörler ayna satırlarla genişletilmiş val'de
    öğrenilir (yoksa sigmoid'in sabit terimi kaynak sıradaki 'team1 bonusunu' geri
    öğrenirdi), seçim ise servisin ürettiği simetrik tahmin üzerinden yapılır. Isotonic
    eşiği bağımsız harita sayısına (ayna kopyalar hariç) bakar.
    """
    X_val_aug, y_val_aug = augment_with_mirror(X_val, y_val)
    candidates = {"raw": (model, log_loss(y_val, symmetric_proba(model, X_val)))}

    methods = ["sigmoid"]
    if len(y_val) >= min_isotonic_samples:
        methods.append("isotonic")
    else:
        logger.warning(
            "Validation seti çok küçük (%d < %d) -> isotonic kalibrasyon degenerate "
            "(basamaklı) sonuç riski taşıdığı için aday listesinden çıkarıldı.",
            len(y_val), min_isotonic_samples,
        )

    for method in methods:
        cal_model = calibrate_model(model, method, X_val_aug, y_val_aug)
        candidates[method] = (cal_model, log_loss(y_val, symmetric_proba(cal_model, X_val)))

    for name, (_, ll) in candidates.items():
        logger.info("  [Validation] %-10s -> LogLoss: %.4f", name, ll)

    best_name = min(candidates, key=lambda k: candidates[k][1])
    logger.info("Validation setinde en iyi kalibrasyon stratejisi: '%s'", best_name)
    return best_name, candidates[best_name][0]


def plot_calibration_curve(y_true, proba_raw, proba_calibrated, output_path: Path, split_name: str = "Test Seti"):
    fig, ax = plt.subplots(figsize=(6, 6))
    for label, proba in (("Kalibrasyon öncesi", proba_raw), ("Kalibrasyon sonrası", proba_calibrated)):
        frac_pos, mean_pred = calibration_curve(y_true, proba, n_bins=10, strategy="quantile")
        ax.plot(mean_pred, frac_pos, marker="o", label=label)
    ax.plot([0, 1], [0, 1], linestyle="--", color="gray", label="Mükemmel kalibrasyon")
    ax.set_xlabel("Tahmin edilen olasılık")
    ax.set_ylabel("Gerçekleşen galibiyet oranı")
    ax.set_title(f"Kalibrasyon Eğrisi ({split_name})")
    ax.legend()
    fig.tight_layout()
    fig.savefig(output_path, dpi=120)
    plt.close(fig)
    logger.info("Kalibrasyon grafiği kaydedildi -> %s", output_path)


def plot_feature_importance(model, feature_names, output_path: Path, top_n: int = 20):
    """Ağaç modellerinde feature_importances_, Logistic Regression'da standartlaştırılmış
    katsayılar (işaretli: + team1 lehine). Katsayıları tek tek okurken dikkat: team1_x,
    team2_x ve diff_x aynı bilgiyi paylaşıyor (diff = team1 - team2), bu yüzden bir
    büyüklüğün etkisi bu üçüne bölünür -- grup olarak okunmalı."""
    if isinstance(model, Pipeline):
        importances = model[-1].coef_[0]
        feature_names = list(model[:-1].get_feature_names_out())
        xlabel = "Standartlaştırılmış katsayı (+: team1 lehine)"
    else:
        importances = model.feature_importances_
        xlabel = "Önem (gain)"
    order = np.argsort(np.abs(importances))[::-1][:top_n]

    fig, ax = plt.subplots(figsize=(8, 7))
    ax.barh([feature_names[i] for i in order][::-1], importances[order][::-1])
    ax.set_xlabel(xlabel)
    ax.set_title("Feature Importance (İlk %d)" % top_n)
    fig.tight_layout()
    fig.savefig(output_path, dpi=120)
    plt.close(fig)
    logger.info("Feature importance grafiği kaydedildi -> %s", output_path)


# --------------------------------------------------------------------------- #
# Ana pipeline
# --------------------------------------------------------------------------- #
def run(cfg: TrainConfig) -> None:
    df = load_and_prepare(cfg)
    train_df, val_df, test_df = chronological_split(df, cfg)

    feature_cols = [c for c in cfg.numeric_features if c in df.columns] + list(cfg.categorical_features)

    category_levels = build_category_levels(df, cfg)
    X_train, y_train = get_xy(train_df, cfg, feature_cols, category_levels)
    X_val, y_val = get_xy(val_df, cfg, feature_cols, category_levels)
    X_test, y_test = get_xy(test_df, cfg, feature_cols, category_levels)

    if cfg.evaluate_test:
        logger.info("Sınıf dengesi (kaynak sırası) -> train: %.3f | val: %.3f | test: %.3f",
                    y_train.mean(), y_val.mean(), y_test.mean())
    else:
        logger.warning("--skip-test: test dönemi (%d harita) DEĞERLENDİRİLMEYECEK; sadece final fit'e girer.",
                       len(test_df))
        logger.info("Sınıf dengesi (kaynak sırası) -> train: %.3f | val: %.3f", y_train.mean(), y_val.mean())

    # Ayna satırlar her bölüme KENDİ İÇİNDE eklenir (bkz. src/symmetry.py). Test seti
    # genişletilmez: değerlendirme symmetric_proba ile, kaynak sıradaki etiketlerle yapılır.
    X_train_aug, y_train_aug = augment_with_mirror(X_train, y_train)
    X_val_aug, y_val_aug = augment_with_mirror(X_val, y_val)

    cat_cols = list(cfg.categorical_features)

    # ---- Şampiyon adayları ----
    # Model ismi ve kaydedilen model aynı sözlük girdisinden geliyor -- ikisi birbirinden
    # sapamaz (yaşanmış bir bug: isim 'Logistic Regression' derken kullanılan model
    # sessizce XGBoost'a düşüyordu). Her aday predict.py ile uyumlu olmalı.
    numeric_cols = [c for c in cfg.numeric_features if c in df.columns]
    candidate_models = {
        # Deterministik (seed'e bağlı değil); ağaç modelleri bunu geçemiyorsa,
        # mevcut feature'larda doğrusal olmayan ek bir sinyal yok demektir.
        "Logistic Regression": train_logistic_regression(X_train_aug, y_train_aug, numeric_cols),
        "XGBoost (varsayılan)": train_xgboost(X_train_aug, y_train_aug, X_val_aug, y_val_aug, seed=cfg.seed),
    }
    if cfg.tune_hyperparams:
        logger.info("--- Optuna hiperparametre araması başlıyor (%d deneme, %d fold, zaman-serisi CV) ---",
                    cfg.optuna_n_trials, cfg.optuna_n_splits)
        # ayna satırsız veriliyor -- fold'lara bölündükten sonra içeride ekleniyor
        best_params = tune_xgboost_optuna(X_train, y_train, cfg.optuna_n_trials, cfg.optuna_n_splits, cfg.seed)
        candidate_models["XGBoost (Optuna-tuned)"] = train_xgboost(
            X_train_aug, y_train_aug, X_val_aug, y_val_aug, params=best_params, seed=cfg.seed)
    candidate_models["LightGBM"] = train_lightgbm(X_train_aug, y_train_aug, X_val_aug, y_val_aug, cat_cols, cfg.seed)
    candidate_models["CatBoost"] = train_catboost(X_train_aug, y_train_aug, X_val_aug, y_val_aug, cat_cols, cfg.seed)

    # ---- Şampiyon seçimi: VALIDATION log_loss'a göre ----
    # Seçim test setinde yapılırsa raporlanan test metriği iyimser olur: adaylar
    # arasından testte en iyi görüneni seçmek, o adayın test dönemindeki şansını da
    # seçer. Test seti bu yüzden sadece seçimden SONRA, rapor için kullanılır.
    # (Boosting modelleri early stopping için de val'i kullanıyor; bu her adayın val
    # skorunu biraz iyimser yapar ama test setine bilgi taşımaz.)
    val_table = compare_models(candidate_models, X_val, y_val, "VALIDATION seti -- şampiyon buna göre seçilir")
    best_name = val_table["log_loss"].idxmin()
    best_raw_model = candidate_models[best_name]
    logger.info("Kazanan model (validation log_loss): %s", best_name)

    test_table = None
    if cfg.evaluate_test:
        test_table = compare_models(candidate_models, X_test, y_test, "TEST seti -- sadece rapor, seçimde kullanılmadı")

    # ---- Kalibrasyon (seçim validation'da yapılır, test setine dokunulmaz) ----
    logger.info("--- Kalibrasyon stratejisi seçiliyor (isotonic vs sigmoid vs ham) ---")
    calib_strategy, calibrated_model = select_best_calibration(best_raw_model, X_val, y_val)

    test_metrics, calib_gain = None, None
    if cfg.evaluate_test:
        calibrated_proba = symmetric_proba(calibrated_model, X_test)
        raw_best_proba = symmetric_proba(best_raw_model, X_test)
        logger.info("Sıra tutarsızlığı, ortalamadan ÖNCE (test, ort. |f(A,B)+f(B,A)-1|): %.4f "
                    "-> symmetric_proba sonrası tanım gereği 0", order_asymmetry(calibrated_model, X_test))

        logger.info("--- Final karşılaştırma (%s, TEST seti, kalibrasyon kararı görmeden) ---", best_name)
        evaluate(f"{best_name} (ham)", y_test, raw_best_proba)
        evaluate(f"{best_name} (final, strateji={calib_strategy})", y_test, calibrated_proba)
        test_metrics = evaluate(f"{best_name} (final)", y_test, calibrated_proba)
        calib_gain = log_loss(y_test, raw_best_proba) - test_metrics["log_loss"]
    else:
        logger.info("Sıra tutarsızlığı, ortalamadan ÖNCE (validation, ort. |f(A,B)+f(B,A)-1|): %.4f "
                    "-> symmetric_proba sonrası tanım gereği 0", order_asymmetry(calibrated_model, X_val))

    # ---- Kayıt ----
    cfg.output_dir.mkdir(parents=True, exist_ok=True)

    # Değerlendirilen (sadece train ile eğitilmiş) modeller -- tekrar üretilebilirlik için saklanıyor
    joblib.dump(calibrated_model, cfg.output_dir / "champion_model_eval.pkl")
    joblib.dump(best_raw_model, cfg.output_dir / "champion_model_raw.pkl")

    # ---- Final fit: dağıtılacak model TÜM veriyle eğitilir ----
    if cfg.final_fit:
        logger.info("--- Final fit: %s, aynı ayarlarla TÜM veriye yeniden eğitiliyor ---", best_name)
        X_all, y_all = augment_with_mirror(pd.concat([X_train, X_val, X_test]), pd.concat([y_train, y_val, y_test]))
        deployed_model, model_size = refit_on_all_data(best_raw_model, X_all, y_all, list(cfg.categorical_features))
        # Tüm veri kullanıldığı için kalibrasyonu öğrenecek ayrı bir dönem kalmıyor; model
        # kalibrasyonsuz dağıtılıyor. Değerlendirmede kalibrasyonun katkısı ölçülüp
        # metadata'ya yazılıyor -- belirgin çıkarsa bu karar yeniden düşünülmeli.
        if calib_gain is not None and calib_gain > 0.005:
            logger.warning("Kalibrasyon testte LogLoss'u %.4f iyileştirmişti; final model kalibrasyonsuz. "
                           "Bu fark büyük, yakından bak.", calib_gain)
        deployed_desc = (f"final fit (tüm veri, {len(df)} harita + aynaları = {len(X_all)} satır, "
                         f"{model_size}, kalibrasyonsuz)")
        final_range = [str(df["datetime"].min()), str(df["datetime"].max())]
    else:
        deployed_model = calibrated_model
        deployed_desc = "değerlendirme modeli (sadece train, kalibre)"
        final_range = [str(train_df["datetime"].min()), str(train_df["datetime"].max())]

    joblib.dump(deployed_model, cfg.output_dir / "champion_model.pkl")
    logger.info("Dağıtılan model (champion_model.pkl): %s", deployed_desc)

    metadata = {
        "champion_model_name": best_name,
        "model_version": MODEL_VERSION,
        "champion_selection": "validation log_loss (test seti seçimde kullanılmadı)",
        "seed": cfg.seed,
        "deployed_model": deployed_desc,
        "deployed_train_date_range": final_range,
        "calibration_strategy": calib_strategy,
        "calibration_logloss_gain_on_test": None if calib_gain is None else round(float(calib_gain), 4),
        "feature_cols": feature_cols,
        "numeric_features": numeric_cols,
        "categorical_features": list(cfg.categorical_features),
        "category_levels": category_levels,
        "target_col": cfg.target_col,
        "order_invariance": "ayna satırlarla eğitim + tahminde iki sıranın ortalaması (src/symmetry.py)",
        # Oyuncu verisi olmayan kadronun ADR/KAST formu (predict.py). Eğitim tablosu her kolonu kendi
        # medyanıyla dolduruyor (pipeline.fill_missing_features); team1 ve team2 medyanları farklı
        # olduğu için tahminde iki tarafa ikisinin ortalaması verilir -- yoksa takım sırası sonucu
        # değiştirirdi (P(A,B) + P(B,A) != 1).
        "firepower_fill": firepower_fill_from_table(df),
        "split_boundaries": {"val_start": str(pd.Timestamp(cfg.val_start)),
                             "test_start": str(pd.Timestamp(cfg.test_start)),
                             "unit": "maç (haritalarının en erken datetime'ı)"},
        "eval_train_date_range": [str(train_df["datetime"].min()), str(train_df["datetime"].max())],
        "val_date_range": [str(val_df["datetime"].min()), str(val_df["datetime"].max())],
        "test_date_range": [str(test_df["datetime"].min()), str(test_df["datetime"].max())],
        "test_evaluation": ("yapıldı" if cfg.evaluate_test else
                            "atlandı (--skip-test): test dönemi değerlendirilmedi, sadece final fit'e girdi"),
        "test_metrics_calibrated": test_metrics,
        # Ham (kalibrasyonsuz) aday metrikleri; şampiyon 'validation' tablosuna göre seçildi
        "candidate_metrics": {
            "validation": val_table.round(4).to_dict(orient="index"),
            "test": None if test_table is None else test_table.round(4).to_dict(orient="index"),
        },
    }
    series_dependence = carried_series_dependence(cfg.output_dir / "model_metadata.json")
    if series_dependence is not None:
        metadata["series_dependence"] = series_dependence
    with open(cfg.output_dir / "model_metadata.json", "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2, ensure_ascii=False)
    logger.info("Metadata kaydedildi -> %s", cfg.output_dir / "model_metadata.json")

    if cfg.evaluate_test:
        plot_calibration_curve(y_test, raw_best_proba, calibrated_proba, cfg.output_dir / "calibration_curve.png")
    else:
        plot_calibration_curve(y_val, symmetric_proba(best_raw_model, X_val), symmetric_proba(calibrated_model, X_val),
                               cfg.output_dir / "calibration_curve.png", split_name="Validation Seti")

    plot_feature_importance(best_raw_model, feature_cols, cfg.output_dir / "feature_importance.png")

    logger.info("Eğitim tamamlandı. Tüm çıktılar -> %s", cfg.output_dir)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="CS2 harita-kazanan tahmin modeli eğitimi.")
    parser.add_argument("--features-path", type=Path, default=Path("data/processed/features_engineered.parquet"))
    parser.add_argument("--output-dir", type=Path, default=Path("models"))
    parser.add_argument("--no-final-fit", action="store_true",
                        help="Dağıtılacak modeli tüm veriyle yeniden eğitme (sadece değerlendirme modeli kaydedilir)")
    parser.add_argument("--seed", type=int, default=42, help="Tüm modellerin ve Optuna'nın seed'i")
    parser.add_argument("--skip-test", action="store_true",
                        help="Test dönemini hiç değerlendirme (metrik, kalibrasyon eğrisi yok); seçim ve "
                             "kalibrasyon validation'da, final fit yine tüm veriyle")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = TrainConfig(features_path=args.features_path, output_dir=args.output_dir,
                      final_fit=not args.no_final_fit, seed=args.seed, evaluate_test=not args.skip_test)
    run(cfg)


if __name__ == "__main__":
    main()