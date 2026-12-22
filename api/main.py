"""
api/main.py
------------
CS2 Maç Tahmin Motoru -- FastAPI servis katmanı.

Sorumluluklar:
    - Uygulama ayağa kalkarken Predictor'ı BİR KEZ yükler (her istekte değil --
      geçmiş veriyi okuyup takım/oyuncu/harita geçmiş tablolarını kurmak birkaç saniye sürüyor).
    - POST /api/v1/predict: bir maç için, verilen haritada galibiyet olasılığı üretir.
    - POST /api/v1/predict-series: hangi haritaların geleceği (veto modeli, ya da elle
      girilen dizilim), her haritayı kimin kazanacağı, bu haritalarla seri olasılığı ve
      skor dağılımı (bkz. src/veto.py, src/series.py).
    - Her tahmini Supabase'e loglar ('predictions' ve 'series_predictions' tabloları).
    - Supabase kapalı/yanlış yapılandırılmışsa bile API ÇÖKMEZ -- sadece loglama
      atlanır ve uyarı basılır. Tahmin üretmek, loglamaya bağımlı olmamalı.

Ortam değişkenleri (.env dosyasından okunur, bkz. .env.example):
    SUPABASE_URL, SUPABASE_KEY
    SUPABASE_KEY, publishable (sb_publishable_) anahtar olmalı: 'predictions' tablosunda
    sadece INSERT'e izin veren RLS kuralıyla (bkz. deploy/supabase/predictions_rls.sql)
    anahtar sızsa bile tek yapılabilecek şey satır eklemek olur.

Çalıştırma:
    uvicorn api.main:app --reload --port 8000
    Sonra: http://localhost:8000/docs (API dokümantasyonu, web/docs.html)

API dokümantasyonu FastAPI'nin hazır Swagger/ReDoc sayfaları değil, sitenin tasarımındaki
web/docs.html: alanları ve açıklamaları /openapi.json'dan okur. Bu yüzden aşağıdaki
şemalardaki description'lar ve endpoint açıklamaları herkese açık dokümanın metnidir.
"""

from __future__ import annotations

import logging
import math
import os
import threading
import time
from collections import deque
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Literal, Optional

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, PlainTextResponse, Response
from pydantic import BaseModel, Field

from api import openapi_en as openapi_en_module
from src.predict import Predictor, PredictConfig

load_dotenv()

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("api")

# --------------------------------------------------------------------------- #
# Global durum (uygulama ayağa kalkarken bir kez doldurulur)
# --------------------------------------------------------------------------- #
state: dict = {"predictor": None, "supabase": None}

WEB_DIR = Path(__file__).resolve().parent.parent / "web"


def _init_supabase():
    url = os.getenv("SUPABASE_URL")
    key = os.getenv("SUPABASE_KEY")
    if not url or not key:
        logger.warning(
            "SUPABASE_URL / SUPABASE_KEY tanımlı değil (.env dosyasını kontrol et) -> "
            "tahmin loglama DEVRE DIŞI, API yine de çalışmaya devam edecek."
        )
        return None
    try:
        from supabase import create_client
        client = create_client(url, key)
        logger.info("Supabase bağlantısı kuruldu.")
        return client
    except Exception:
        logger.exception("Supabase bağlantısı kurulamadı -> loglama devre dışı, API çalışmaya devam ediyor.")
        return None


@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info("Predictor yükleniyor (geçmiş veri işleniyor)...")
    state["predictor"] = Predictor(PredictConfig())
    state["supabase"] = _init_supabase()
    logger.info("API hazır.")
    yield
    logger.info("API kapanıyor.")
    state.clear()


app = FastAPI(
    title="FragPredict API",
    description="Profesyonel CS2 maçlarında harita dizilimi, harita ve seri tahmini.",
    version="1.0.0",
    lifespan=lifespan,
    # Hazır Swagger UI / ReDoc yerine /docs'ta kendi sayfamız (web/docs.html) var.
    docs_url=None,
    redoc_url=None,
    openapi_tags=[
        {"name": "Tahmin", "description": "Maç ve seri tahminleri."},
        {"name": "Veri", "description": "Tahmin isteklerinde kullanılacak takım ve harita adları, model bilgisi."},
        {"name": "Durum", "description": "Servisin çalışıp çalışmadığı."},
    ],
)

# React Native / web dashboard'un farklı origin'lerden erişebilmesi için.
# Üretimde allow_origins'i gerçek domain'lerinle sınırlandırmayı unutma.
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


# --------------------------------------------------------------------------- #
# Şemalar
# --------------------------------------------------------------------------- #
# Açıklamalar herkese açık API dokümanında (/docs) aynen görünür.
TEAM_HINT = ("`GET /api/v1/teams` listesindeki yazımla aynı olmalı. Artık kullanılmayan bir ad verilirse "
             "(listedeki `redirects`) tahmin takımın güncel adıyla yapılır, bkz. `resolved_teams`.")
TEAM_USED = ("Tahminde kullanılan {n} takım: istekteki ad; ad artık kullanılmıyorsa güncel adı "
             "(bkz. `resolved_teams`).")
RESOLVED_TEAMS = ("İstekteki adı artık kullanılmayan takımlar: kadrosunun çekirdeği (son kadrosunun en az 3 "
                  "oyuncusu) başka bir adla oynamaya devam ediyor; tahmin o güncel adla yapıldı. Çözülme yoksa boş liste.")
INACTIVE_TEAMS = ("Tahminde kullanılan adıyla verideki son maçtan geriye 120 gün içinde maça çıkmamış takımlar: "
                  "tahmin son bilinen kadrosuyla ve eski verisiyle yapıldı, güncel olmayabilir. Yoksa boş liste.")
P1 = "team1'in kazanma olasılığı (0–1)."
MODEL_VERSION_HINT = "Harita modelinin sürümü (özellik seti ve güç puanı); model değişince değişir."
# Seri etkisi (src/series.py): aynı serinin haritaları bağımsız değil; haritaya gösterilen olasılık
# seri öncesi tahmin, decider'ın 1-1'den sonraki koşullu olasılığı ondan farklı.
MAP_IN_SERIES = (f"Bu haritada {P1} Seri başlamadan önceki tahmin; tek harita tahminiyle (`/api/v1/predict`) "
                 "aynı. Aynı serinin haritaları birbirinden bağımsız değil (iki takımın o günkü durumu her "
                 "haritaya yansır): decider ancak seri 1-1'e gelirse oynanır ve o durumda decider'ı kazanma "
                 "olasılığı bu değerden farklıdır. Seri ve skor olasılıkları bunu hesaba katar.")
SERIES_DEPENDENCE_NOTE = ("Seri olasılığı, haritalar arasındaki bağımlılığı hesaba katar: iki takımın o günkü "
                          "durumu bütün haritalara ortak yansır, bu yüzden 2-0 / 0-2 skorları haritalar "
                          "bağımsız olsaydı olacağından daha olasıdır.")


class ResolvedTeam(BaseModel):
    side: Literal["team1", "team2"] = Field(description="İstekte hangi takım.")
    requested: str = Field(description="İstekteki ad.")
    resolved: str = Field(description="Tahminde kullanılan güncel ad.")
    chain: list[str] = Field(description="Ad zinciri, istekteki addan güncel ada; örneğin `[\"TDK\", \"1w Team\"]`.")
    requested_last_match: str = Field(description="İstekteki adın verideki son maçı, YYYY-AA-GG.")
    resolved_since: str = Field(description="Çekirdeğin güncel adla ilk maçı, YYYY-AA-GG.")


class InactiveTeam(BaseModel):
    side: Literal["team1", "team2"] = Field(description="İstekte hangi takım.")
    team: str = Field(description="Takım.")
    last_match: str = Field(description="Verideki son maçı, YYYY-AA-GG.")


class PredictRequest(BaseModel):
    team1: str = Field(..., examples=["Team Vitality"], description=f"Birinci takım. {TEAM_HINT}")
    team2: str = Field(..., examples=["Natus Vincere"], description=f"İkinci takım. {TEAM_HINT}")
    map_name: str = Field(..., examples=["Mirage"], alias="map",
                          description="Harita. `GET /api/v1/maps` listesindeki aktif havuzdan olmalı.")
    tier: str = Field(default="tier1", examples=["tier1"], description="Maçın seviyesi: `tier1`, `tier2` ya da `tier3`.")
    best_of: int = Field(default=3, examples=[3], description="Seri formatı: 1, 3 ya da 5.")

    model_config = {"populate_by_name": True}


class PredictResponse(BaseModel):
    team1: str = Field(description=TEAM_USED.format(n="birinci"))
    team2: str = Field(description=TEAM_USED.format(n="ikinci"))
    map: str = Field(description="Harita.")
    tier: str = Field(description="İstekteki seviye.")
    best_of: int = Field(description="İstekteki format.")
    team1_win_probability: float = Field(description=f"Bu haritada {P1}")
    team2_win_probability: float = Field(description="1 − team1_win_probability.")
    predicted_winner: str = Field(description="Kazanma olasılığı yüksek olan takım.")
    model: str = Field(description="Tahmini üreten model.")
    model_version: str = Field(description=MODEL_VERSION_HINT)
    resolved_teams: list[ResolvedTeam] = Field(default=[], description=RESOLVED_TEAMS)
    inactive_teams: list[InactiveTeam] = Field(default=[], description=INACTIVE_TEAMS)
    logged_to_db: bool = Field(description="Tahmin, modelin başarısını ölçmek için kaydedildi mi. IP ya da "
                                           "kişisel bilgi tutulmaz; aynı maç kısa sürede tekrar sorulursa kayıt atlanır.")


class SeriesRequest(BaseModel):
    team1: str = Field(..., examples=["Team Vitality"], description=f"Birinci takım. {TEAM_HINT}")
    team2: str = Field(..., examples=["Natus Vincere"], description=f"İkinci takım. {TEAM_HINT}")
    best_of: int = Field(default=3, examples=[3], description="Seri formatı: 1, 3 ya da 5.")
    maps: Optional[list[str]] = Field(
        default=None, examples=[None, ["Mirage", "Inferno", "Nuke"]],
        description="İsteğe bağlı. Verilmezse haritaları model seçer. Elle dizilim için Bo1'de 1, Bo3'te 3, "
                    "Bo5'te 5 farklı harita: önce pick'ler, en sonda decider; örneğin "
                    "`[\"Mirage\", \"Inferno\", \"Nuke\"]`. Haritalar aktif havuzdan olmalı.")


class ScoreProbability(BaseModel):
    score: str = Field(description="Seri skoru, team1–team2 sırasıyla; örneğin `2-1`.")
    probability: float = Field(description="Bu skorla bitme olasılığı.")


class LineupMap(BaseModel):
    map: str = Field(description="Harita.")
    role: Literal["pick", "decider"] = Field(
        description="`pick` ya da `decider`. Bo1'deki tek harita banlardan kalan haritadır ve `decider` sayılır.")
    in_veto_probability: Optional[float] = Field(
        description="Haritanın vetodan çıkma (seçilme ya da decider kalma) olasılığı; Bo1'de banlardan sonra "
                    "kalma olasılığı. Harita veto havuzunda değilse `null`.")
    team1_win_probability: float = Field(description=MAP_IN_SERIES)


class SeriesOutcome(BaseModel):
    team1_win_probability: float = Field(description=f"Seride {P1} {SERIES_DEPENDENCE_NOTE}")
    team2_win_probability: float = Field(description="1 − team1_win_probability.")
    predicted_winner: str = Field(description="Seriyi kazanma olasılığı yüksek olan takım.")
    score_probabilities: list[ScoreProbability] = Field(
        description="Olası seri skorları; haritalar arasındaki bağımlılık hesaba katılarak.")


class MapProbability(BaseModel):
    map: str = Field(description="Harita.")
    played_probability: float = Field(
        description="Haritanın bu seride oynanma olasılığı. Decider ancak seri son haritaya kalırsa oynanır.")
    in_veto_probability: float = Field(description="Haritanın vetodan çıkma (seçilme ya da decider kalma) olasılığı.")
    team1_win_probability: float = Field(description=MAP_IN_SERIES)


class SeriesResponse(BaseModel):
    team1: str = Field(description=TEAM_USED.format(n="birinci"))
    team2: str = Field(description=TEAM_USED.format(n="ikinci"))
    best_of: int = Field(description="İstekteki format.")
    lineup_source: Literal["model", "manual"] = Field(
        description="`model`: haritaları model seçti. `manual`: istekteki `maps` kullanıldı.")
    lineup: list[LineupMap] = Field(
        description="Gelecek haritalar: önce pick'ler, en sonda decider. Pick'lerin oynanma sırası tahmin edilmez.")
    lineup_probability: Optional[float] = Field(
        description="Bu harita kümesinin (sırası önemsiz) birlikte gelme olasılığı. Elle verilen haritalardan "
                    "biri veto havuzunda değilse `null`.")
    series: SeriesOutcome = Field(description="`lineup`'taki haritalar oynanırsa seri sonucu.")
    series_overall: SeriesOutcome = Field(
        description="Haritalar henüz belli değilken seri sonucu: olası bütün dizilimlerin olasılıklarıyla ağırlıklı ortalama.")
    maps: list[MapProbability] = Field(description="Veto havuzundaki her harita, gelme olasılığına göre sıralı.")
    model: str = Field(description="Tahmini üreten modeller.")
    model_version: str = Field(description=MODEL_VERSION_HINT)
    resolved_teams: list[ResolvedTeam] = Field(default=[], description=RESOLVED_TEAMS)
    inactive_teams: list[InactiveTeam] = Field(default=[], description=INACTIVE_TEAMS)
    logged_to_db: bool = Field(description="Tahmin, modelin başarısını ölçmek için kaydedildi mi. IP ya da "
                                           "kişisel bilgi tutulmaz; aynı maç kısa sürede tekrar sorulursa kayıt atlanır.")


class TeamsResponse(BaseModel):
    count: int = Field(description="Takım sayısı.")
    teams: list[str] = Field(description="Verideki son maçtan geriye 120 gün içinde maça çıkmış takımlar, alfabetik. "
                                         "Tahmin uç noktaları verideki daha eski takımları da kabul eder.")
    redirects: dict[str, str] = Field(
        default={}, description="Artık kullanılmayan adlar ve tahminde yerlerine kullanılan güncel ad (eski ad → güncel "
                                "ad): kadronun çekirdeği başka bir adla oynamaya devam ediyor. Bu adlar `teams` "
                                "listesinde yok; tahmin uç noktaları kabul eder ve güncel adla tahmin eder.")


class MapsResponse(BaseModel):
    count: int = Field(description="Harita sayısı.")
    maps: list[str] = Field(description="Aktif harita havuzu: son 60 günde oynanmış haritalar, alfabetik.")
    as_of: str = Field(description="Havuzun hesaplandığı tarih (verideki son maç), YYYY-AA-GG.")


class ModelInfoResponse(BaseModel):
    model: str = Field(description="Harita tahmin modeli.")
    model_version: str = Field(description=MODEL_VERSION_HINT)
    data_from: str = Field(description="Eğitim verisinin başlangıç tarihi.")
    data_to: str = Field(description="Eğitim verisinin bitiş tarihi.")
    test_from: str = Field(description="Değerlendirme döneminin başlangıcı.")
    test_to: str = Field(description="Değerlendirme döneminin bitişi.")
    test_metrics: dict[str, float] = Field(
        description="Modelin eğitimde görmediği değerlendirme döneminde harita başına ölçülen metrikler "
                    "(`roc_auc`, `log_loss`, `brier_score`, `accuracy_at_0.5`).")


class HealthResponse(BaseModel):
    status: str = Field(description="Servis çalışıyorsa `ok`.")
    predictor_loaded: bool = Field(description="Model yüklü mü.")
    supabase_connected: bool = Field(description="Tahmin kaydı açık mı.")


# --------------------------------------------------------------------------- #
# Loglama kapısı: herkese açık API'de spam tabloyu doldurmasın / kirletmesin
# --------------------------------------------------------------------------- #
class LogGate:
    """Supabase'e yazmadan önce iki kontrol -- IP'ye bakılmaz, hiçbir şey kalıcı tutulmaz:
        - tekrar: aynı maç (takım sırası fark etmez) + harita, dedup_seconds içinde
          ikinci kez yazılmaz (ör. ⇄ ile sırayı çevirip yeniden sormak)
        - bütçe: dakikada / UTC gününde en fazla N satır; spam olsa bile tablonun
          büyümesi sınırlı kalır
    Neden IP başına sınır değil: Space bir proxy arkasında, istemci IP'si sadece
    X-Forwarded-For'dan okunabiliyor ve o başlığı istemci sahte doldurabilir.
    Kapı kapalıyken tahmin yine döner, sadece kayıt atlanır."""

    def __init__(self, per_minute: int, per_day: int, dedup_seconds: float):
        self.per_minute, self.per_day, self.dedup_seconds = per_minute, per_day, dedup_seconds
        self._lock = threading.Lock()  # sync endpoint'ler thread havuzunda, eşzamanlı çalışır
        self._recent_writes: deque[float] = deque()  # son 60 sn'deki yazma zamanları
        self._day, self._day_count = None, 0
        self._last_written: dict[tuple, float] = {}

    def allow(self, key: tuple) -> bool:
        now = time.monotonic()
        today = datetime.now(timezone.utc).date()
        with self._lock:
            if now - self._last_written.get(key, -math.inf) < self.dedup_seconds:
                return False
            while self._recent_writes and now - self._recent_writes[0] >= 60:
                self._recent_writes.popleft()
            if today != self._day:
                self._day, self._day_count = today, 0
            if len(self._recent_writes) >= self.per_minute or self._day_count >= self.per_day:
                return False

            self._recent_writes.append(now)
            self._day_count += 1
            self._last_written[key] = now
            if len(self._last_written) > 10_000:  # bellek sınırı: süresi dolanları at
                self._last_written = {k: t for k, t in self._last_written.items()
                                      if now - t < self.dedup_seconds}
            return True


log_gate = LogGate(per_minute=30, per_day=3000, dedup_seconds=600)
series_log_gate = LogGate(per_minute=30, per_day=3000, dedup_seconds=600)


def _match_key(result: dict, detail) -> tuple:
    """Tekrar kontrolü anahtarı: takım sırası fark etmez."""
    return (*sorted((result["team1"], result["team2"])), detail)


def _logged_model_name(result: dict) -> str:
    """Tablolarda ayrı bir sürüm kolonu yok: sürüm model adına eklenir (ör. "Logistic Regression
    [pg-28]"), canlı tahminler sonuçlarla eşleştirilirken hangi modelin ürettiği ayırt edilsin diye.
    Faz 3 öncesi kayıtlarda yalnız model adı var (takım adı Elo'su, 43 özellik)."""
    version = result.get("model_version")
    return f"{result['model']} [{version}]" if version else result["model"]


# --------------------------------------------------------------------------- #
# Yardımcı: Supabase'e loglama (asla ana akışı bozmamalı)
# --------------------------------------------------------------------------- #
def _log_prediction_to_supabase(result: dict) -> bool:
    supabase = state.get("supabase")
    if supabase is None or not log_gate.allow(_match_key(result, result["map"])):
        return False
    try:
        from postgrest.types import ReturnMethod
        row = {
            "created_at": datetime.now(timezone.utc).isoformat(),
            "team1": result["team1"],
            "team2": result["team2"],
            "map_name": result["map"],
            "tier": result["tier"],
            "best_of": result["best_of"],
            "team1_win_probability": result["team1_win_probability"],
            "team2_win_probability": result["team2_win_probability"],
            "predicted_winner": result["predicted_winner"],
            "model_name": _logged_model_name(result),
        }
        # minimal: anahtarın okuma izni yok (sadece INSERT); varsayılan 'representation'
        # eklenen satırı geri okumaya çalışır ve RLS'e takılır.
        supabase.table("predictions").insert(row, returning=ReturnMethod.minimal).execute()
        return True
    except Exception:
        logger.exception("Tahmin Supabase'e loglanamadı -> tahmin sonucu yine de döndürülüyor.")
        return False


def _log_series_to_supabase(result: dict) -> bool:
    """Seri tahminleri ayrı tabloda (bkz. deploy/supabase/series_predictions.sql)."""
    supabase = state.get("supabase")
    lineup_key = (result["best_of"], tuple(m["map"] for m in result["lineup"]))
    if supabase is None or not series_log_gate.allow(_match_key(result, lineup_key)):
        return False
    try:
        from postgrest.types import ReturnMethod
        series = result["series"]
        row = {
            "created_at": datetime.now(timezone.utc).isoformat(),
            "team1": result["team1"],
            "team2": result["team2"],
            "best_of": result["best_of"],
            "lineup_source": result["lineup_source"],
            "lineup": result["lineup"],
            "lineup_probability": result["lineup_probability"],
            # bu dizilimle seri (ekranda gösterilen)
            "team1_win_probability": series["team1_win_probability"],
            "team2_win_probability": series["team2_win_probability"],
            "predicted_winner": series["predicted_winner"],
            "score_probabilities": series["score_probabilities"],
            "overall_team1_win_probability": result["series_overall"]["team1_win_probability"],
            "map_probabilities": result["maps"],
            "model_name": _logged_model_name(result),
        }
        supabase.table("series_predictions").insert(row, returning=ReturnMethod.minimal).execute()
        return True
    except Exception:
        logger.exception("Seri tahmini Supabase'e loglanamadı -> sonuç yine de döndürülüyor.")
        return False


# --------------------------------------------------------------------------- #
# Takım adı çözümleme (src/team_identity.py): artık kullanılmayan ad -> güncel ad
# --------------------------------------------------------------------------- #
def _resolve_teams(predictor: Predictor, team1: str, team2: str) -> tuple[str, str, dict]:
    """İstekteki adlar -> tahminde kullanılacak adlar ve yanıta eklenecek notlar. Bilinmeyen ad 400.
    Halefi olmayan ad aynen döner (tahmin, çözümleme yokken olduğuyla aynı)."""
    team1, team2 = team1.strip(), team2.strip()
    # Eski yazımlar veride (known_teams) yok ama çözülüyor.
    unknown = [t for t in (team1, team2) if t not in predictor.known_teams and not predictor.resolve_team(t).changed]
    if unknown:
        raise HTTPException(status_code=400, detail=f"Bilinmeyen takım: {', '.join(unknown)}. Takımlar listeden seçilmeli.")
    if team1 == team2:
        raise HTTPException(status_code=400, detail="team1 ve team2 aynı takım olamaz.")
    resolved, inactive, used = [], [], {}
    for side, name in (("team1", team1), ("team2", team2)):
        r = predictor.resolve_team(name)
        used[side] = r.resolved
        if r.changed:
            resolved.append(ResolvedTeam(side=side, requested=name, resolved=r.resolved,
                                         chain=[name] + [s.new for s in r.chain],
                                         requested_last_match=str(r.last_match.date()),
                                         resolved_since=str(r.chain[-1].new_first_core_match.date())))
            logger.info("Takım adı çözüldü: %s", r.reason())
        if r.resolved not in predictor.active_teams:
            inactive.append(InactiveTeam(side=side, team=r.resolved,
                                         last_match=str(predictor.team_last_match[r.resolved].date())))
    if used["team1"] == used["team2"]:
        raise HTTPException(status_code=400, detail=f"{team1} ve {team2} aynı takım: ikisi de bugün "
                                                    f"{used['team1']} adıyla oynuyor.")
    return used["team1"], used["team2"], {"resolved_teams": resolved, "inactive_teams": inactive}


# --------------------------------------------------------------------------- #
# Endpoint'ler
# --------------------------------------------------------------------------- #
@app.get("/", include_in_schema=False)
def web_ui():
    """Test edenler için tek sayfalık arayüz (web/index.html) -- aşağıdaki API'yi kullanır."""
    return FileResponse(WEB_DIR / "index.html")


_ICONS = {"favicon.ico": "image/x-icon", "favicon.svg": "image/svg+xml", "apple-touch-icon.png": "image/png"}


@app.get("/favicon.ico", include_in_schema=False)
@app.get("/favicon.svg", include_in_schema=False)
@app.get("/apple-touch-icon.png", include_in_schema=False)
def site_icon(request: Request):
    """Site ikonu (web/ altında; kaynağı FragPredict logosu)."""
    name = request.url.path.lstrip("/")
    return FileResponse(WEB_DIR / name, media_type=_ICONS[name], headers={"Cache-Control": "public, max-age=86400"})


@app.get("/og.png", include_in_schema=False)
def og_image():
    """Bağlantı önizleme görseli (kaynağı web/og.html)."""
    return FileResponse(WEB_DIR / "og.png", media_type="image/png", headers={"Cache-Control": "public, max-age=86400"})


@app.get("/robots.txt", include_in_schema=False)
def robots():
    return PlainTextResponse("User-agent: *\nAllow: /\nSitemap: https://fragpredict.org/sitemap.xml\n")


@app.get("/sitemap.xml", include_in_schema=False)
def sitemap():
    urls = "".join(f"<url><loc>https://fragpredict.org{p}</loc></url>" for p in ("/", "/track-record", "/docs"))
    return Response(f'<?xml version="1.0" encoding="UTF-8"?><urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">{urls}</urlset>',
                    media_type="application/xml")


@app.get("/openapi.en.json", include_in_schema=False)
def openapi_en():
    """Şemanın İngilizce açıklamalı sürümü (/docs sayfasının İngilizce görünümü; çeviriler api/openapi_en.py)."""
    return JSONResponse(openapi_en_module.translate(app.openapi()))


@app.get("/docs", include_in_schema=False)
def api_docs():
    """API dokümantasyonu (web/docs.html): /openapi.json'u okuyup sitenin tasarımında gösterir."""
    return FileResponse(WEB_DIR / "docs.html")


def _local_track_record() -> tuple[str, list, dict] | None:
    """Yerel ortamda marketing/track_record mevcutsa veritabanını salt-okunur okuyup
    (HTML, JSON listesi, ana sayfa verisi) üretir. Canlıda Caddy /track-record* yollarını doğrudan panele
    yönlendirir; Docker imajında marketing/ bulunmadığından None döner."""
    try:
        import json
        import sqlite3
        from marketing.track_record import site, store
        pkg_dir = Path(store.__file__).resolve().parent
        aliases_path = pkg_dir / "aliases.json"
        aliases = json.loads(aliases_path.read_text(encoding="utf-8")) if aliases_path.is_file() else {}
        db_path = Path(os.environ.get("TRACK_RECORD_DB") or store.DB_PATH)
        records = []
        if db_path.is_file():
            con = sqlite3.connect(f"{db_path.resolve().as_uri()}?mode=ro", uri=True)
            con.row_factory = sqlite3.Row
            try:
                records = store.all_records(con)
            finally:
                con.close()

        def display(rec: dict) -> dict:
            r = dict(rec)
            r["team1"] = aliases.get(rec["team1"], rec["team1"])
            r["team2"] = aliases.get(rec["team2"], rec["team2"])
            return r

        html, raw_js = site.render_page(records, display)
        return html, json.loads(raw_js), site.home_data(records, display)
    except Exception:
        logger.debug("Yerel track record sayfası okunamadı.", exc_info=True)
        return None


@app.get("/track-record", include_in_schema=False)
def track_record_page():
    """Canlıda Caddy /track-record* yollarını panele geçirir; yerel geliştirmede port 8000
    üzerinden gezintinin kesintisiz çalışması için salt-okunur sayfa üretir."""
    res = _local_track_record()
    if res is None:
        raise HTTPException(status_code=404, detail="Track record servisi ayrı çalışıyor.")
    return HTMLResponse(res[0])


@app.get("/track-record.json", include_in_schema=False)
def track_record_json():
    """Canlıda Caddy /track-record* yollarını panele geçirir; yalnız API çalışırken ana
    sayfanın özet kartı 404 almasın diye yerel DB varsa salt-okunur okur, yoksa [] döner."""
    res = _local_track_record()
    return JSONResponse(res[1] if res is not None else [])


@app.get("/track-record/home.json", include_in_schema=False)
def track_record_home():
    """Ana sayfanın maç listesi. Canlıda panel üretir; yerelde veritabanı yoksa boş döner."""
    res = _local_track_record()
    return JSONResponse(res[2] if res is not None else {})


@app.get("/health", response_model=HealthResponse, tags=["Durum"], summary="Servis durumu")
def health():
    return HealthResponse(
        status="ok",
        predictor_loaded=state.get("predictor") is not None,
        supabase_connected=state.get("supabase") is not None,
    )


# Takım listesi: src/predict.py active_team_window_days (son 120 gün). Tahmin endpoint'leri
# verideki her takımı kabul ediyor.
@app.get("/api/v1/teams", response_model=TeamsResponse, tags=["Veri"], summary="Takımlar",
         description="Takım seçimi için güncel takım listesi. Tahmin isteklerindeki takım adları buradaki yazımla aynı olmalı.")
def list_teams():
    predictor: Predictor = state["predictor"]
    # Devredilmiş adlar listede yok (aynı takım iki adla görünmesin); yazılırsa redirects ile güncel ada gider.
    redirects = predictor.identity.redirects()
    teams = sorted(t for t in predictor.active_teams if t not in redirects)
    return TeamsResponse(count=len(teams), teams=teams, redirects=redirects)


# Sadece AKTİF harita havuzu: src/predict.py compute_active_map_pool. Havuzdan çıkanlar listelenmez.
@app.get("/api/v1/maps", response_model=MapsResponse, tags=["Veri"], summary="Haritalar",
         description="Aktif harita havuzu. Harita adları tahmin isteklerinde buradaki yazımla verilmeli.")
def list_maps():
    predictor: Predictor = state["predictor"]
    maps = sorted(predictor.active_maps)
    return MapsResponse(count=len(maps), maps=maps, as_of=str(predictor.map_pool_as_of.date()))


# Arayüzün altındaki model/veri özeti (model_metadata.json'dan).
@app.get("/api/v1/model", response_model=ModelInfoResponse, tags=["Veri"], summary="Model bilgisi",
         description="Modelin eğitildiği veri aralığı ve eğitimde görmediği dönemde ölçülen başarısı.")
def model_info():
    meta = state["predictor"].metadata
    # Kilitli test henüz çalıştırılmadıysa (train.py --skip-test) metrik yok: boş sözlük döner,
    # uç nokta çökmez. Yayına alınacak model test metrikleriyle eğitilmiş olmalı.
    metrics = meta.get("test_metrics_calibrated") or {}
    return ModelInfoResponse(
        model=meta["champion_model_name"],
        model_version=meta.get("model_version", ""),
        data_from=meta["deployed_train_date_range"][0][:10],
        data_to=meta["deployed_train_date_range"][1][:10],
        test_from=meta["test_date_range"][0][:10],
        test_to=meta["test_date_range"][1][:10],
        test_metrics={k: v for k, v in metrics.items() if isinstance(v, (int, float))},
    )


# Veto modeli hangi haritaların geleceğini (maps verilmezse), harita modeli her haritayı kimin
# kazanacağını tahmin eder (bkz. src/veto.py, src/series.py).
@app.post("/api/v1/predict-series", response_model=SeriesResponse, tags=["Tahmin"],
          summary="Seri ve harita dizilimi",
          description="İki takım ve format verildiğinde hangi haritaların geleceğini, her haritayı hangi takımın "
                      "kazanacağını ve seriyi kimin alacağını tahmin eder. `maps` verilirse modelin dizilimi "
                      "yerine o haritalar kullanılır. " + SERIES_DEPENDENCE_NOTE + " Takımların sırası sonucu "
                      "değiştirmez.")
def predict_series(request: SeriesRequest):
    predictor: Optional[Predictor] = state.get("predictor")
    if predictor is None:
        raise HTTPException(status_code=503, detail="Model henüz yüklenmedi; birazdan tekrar denenebilir.")
    if predictor.veto_model is None:
        raise HTTPException(status_code=503, detail="Seri tahmini şu an kullanılamıyor (veto modeli yüklü değil).")

    if request.best_of not in (1, 3, 5):
        raise HTTPException(status_code=400, detail="best_of yalnızca 1, 3 veya 5 olabilir.")
    team1, team2, notes = _resolve_teams(predictor, request.team1, request.team2)

    try:
        result = predictor.predict_series(team1=team1, team2=team2,
                                          best_of=request.best_of, maps=request.maps)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        logger.exception("Seri tahmini üretilirken hata oluştu.")
        raise HTTPException(status_code=500, detail="Tahmin üretilemedi, sunucu hatası.") from exc

    logged = _log_series_to_supabase(result)
    return SeriesResponse(**result, **notes, logged_to_db=logged)


@app.post("/api/v1/predict", response_model=PredictResponse, tags=["Tahmin"], summary="Tek harita",
          description="Haritası belli bir maçta iki takımın kazanma olasılığı. Takımların sırası sonucu değiştirmez.")
def predict_match(request: PredictRequest):
    predictor: Optional[Predictor] = state.get("predictor")
    if predictor is None:
        raise HTTPException(status_code=503, detail="Model henüz yüklenmedi; birazdan tekrar denenebilir.")

    if request.best_of not in (1, 3, 5):
        raise HTTPException(status_code=400, detail="best_of yalnızca 1, 3 veya 5 olabilir.")
    # Eğitimde görülmemiş tier modele NaN kategori olarak gider -> sessizce saçma tahmin.
    valid_tiers = predictor.metadata.get("category_levels", {}).get("tier", ["tier1", "tier2", "tier3"])
    if request.tier not in valid_tiers:
        raise HTTPException(status_code=400, detail=f"tier yalnızca {', '.join(valid_tiers)} olabilir.")
    # CLI bilinmeyen takımı lig ortalamasıyla (soğuk başlangıç) tahmin eder; herkese açık
    # API'de yazım hatası sessizce anlamsız bir tahmine dönüşmesin diye reddediyoruz (_resolve_teams).
    team1, team2, notes = _resolve_teams(predictor, request.team1, request.team2)

    try:
        result = predictor.predict(
            team1=team1,
            team2=team2,
            map_name=request.map_name,
            tier=request.tier,
            best_of=request.best_of,
        )
    except ValueError as exc:
        # Kullanıcı kaynaklı hata (ör. havuz dışı harita) -> 400
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        # Ayrıntı sadece sunucu logunda -- herkese açık yanıtta iç hata metni dönmüyoruz.
        logger.exception("Tahmin üretilirken hata oluştu.")
        raise HTTPException(status_code=500, detail="Tahmin üretilemedi, sunucu hatası.") from exc

    logged = _log_prediction_to_supabase(result)

    return PredictResponse(**result, **notes, logged_to_db=logged)
