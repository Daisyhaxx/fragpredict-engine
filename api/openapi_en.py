"""API şemasının (OpenAPI) İngilizce sürümü: /openapi.en.json, /docs sayfasının İngilizce görünümü için.

Şemadaki açıklamalar api/main.py'de Türkçe yazılı; buradaki sözlük her metnin İngilizcesini tutar.
Bir açıklama eklenir ya da değişirse buraya da eklenmeli: tests/test_openapi_en.py çevirisi eksik
metni yakalar. Çevirisi olmayan metin Türkçe kalır (sayfa bozulmaz).
"""
from __future__ import annotations

import copy

EN: dict[str, str] = {
    # --- genel, etiketler
    "Profesyonel CS2 maçlarında harita dizilimi, harita ve seri tahmini.":
        "Map lineup, map and series predictions for professional CS2 matches.",
    "Tahmin": "Prediction",
    "Veri": "Data",
    "Durum": "Status",
    "Maç ve seri tahminleri.": "Match and series predictions.",
    "Tahmin isteklerinde kullanılacak takım ve harita adları, model bilgisi.":
        "Team and map names to use in prediction requests, and model information.",
    "Servisin çalışıp çalışmadığı.": "Whether the service is up.",
    "Successful Response": "Successful Response",
    "Validation Error": "Validation Error",

    # --- uç noktalar
    "Servis durumu": "Service status",
    "Takımlar": "Teams",
    "Haritalar": "Maps",
    "Model bilgisi": "Model information",
    "Seri ve harita dizilimi": "Series and map lineup",
    "Tek harita": "Single map",
    "Takım seçimi için güncel takım listesi. Tahmin isteklerindeki takım adları buradaki yazımla aynı olmalı.":
        "Current team list for team selection. Team names in prediction requests must match the spelling here.",
    "Aktif harita havuzu. Harita adları tahmin isteklerinde buradaki yazımla verilmeli.":
        "Active map pool. Map names in prediction requests must use the spelling here.",
    "Modelin eğitildiği veri aralığı ve eğitimde görmediği dönemde ölçülen başarısı.":
        "The data range the model was trained on and its performance measured on a period it never saw in training.",
    "İki takım ve format verildiğinde hangi haritaların geleceğini, her haritayı hangi takımın kazanacağını ve "
    "seriyi kimin alacağını tahmin eder. `maps` verilirse modelin dizilimi yerine o haritalar kullanılır. Seri "
    "olasılığı, haritalar arasındaki bağımlılığı hesaba katar: iki takımın o günkü durumu bütün haritalara ortak "
    "yansır, bu yüzden 2-0 / 0-2 skorları haritalar bağımsız olsaydı olacağından daha olasıdır. Takımların sırası "
    "sonucu değiştirmez.":
        "Given two teams and a format, predicts which maps will be played, which team wins each map and who takes "
        "the series. If `maps` is given, those maps are used instead of the model's lineup. The series probability "
        "accounts for the dependence between maps: both teams' form on the day carries over to every map, so 2-0 / "
        "0-2 scores are more likely than they would be if maps were independent. Team order doesn't change the result.",
    "Haritası belli bir maçta iki takımın kazanma olasılığı. Takımların sırası sonucu değiştirmez.":
        "Win probabilities of two teams on a known map. Team order doesn't change the result.",

    # --- istek alanları
    "Birinci takım. `GET /api/v1/teams` listesindeki yazımla aynı olmalı. Artık kullanılmayan bir ad verilirse "
    "(listedeki `redirects`) tahmin takımın güncel adıyla yapılır, bkz. `resolved_teams`.":
        "First team. Must match the spelling in the `GET /api/v1/teams` list. If a name that is no longer in use is "
        "given (`redirects` in the list), the prediction uses the team's current name, see `resolved_teams`.",
    "İkinci takım. `GET /api/v1/teams` listesindeki yazımla aynı olmalı. Artık kullanılmayan bir ad verilirse "
    "(listedeki `redirects`) tahmin takımın güncel adıyla yapılır, bkz. `resolved_teams`.":
        "Second team. Must match the spelling in the `GET /api/v1/teams` list. If a name that is no longer in use is "
        "given (`redirects` in the list), the prediction uses the team's current name, see `resolved_teams`.",
    "Seri formatı: 1, 3 ya da 5.": "Series format: 1, 3 or 5.",
    "Harita. `GET /api/v1/maps` listesindeki aktif havuzdan olmalı.":
        "Map. Must be from the active pool in the `GET /api/v1/maps` list.",
    "Maçın seviyesi: `tier1`, `tier2` ya da `tier3`.": "Match tier: `tier1`, `tier2` or `tier3`.",
    "İsteğe bağlı. Verilmezse haritaları model seçer. Elle dizilim için Bo1'de 1, Bo3'te 3, Bo5'te 5 farklı "
    "harita: önce pick'ler, en sonda decider; örneğin `[\"Mirage\", \"Inferno\", \"Nuke\"]`. Haritalar aktif "
    "havuzdan olmalı.":
        "Optional. If omitted, the model picks the maps. For a manual lineup: 1 map in Bo1, 3 different maps in "
        "Bo3, 5 in Bo5; picks first, decider last, e.g. `[\"Mirage\", \"Inferno\", \"Nuke\"]`. Maps must be from "
        "the active pool.",

    # --- yanıt alanları
    "Servis çalışıyorsa `ok`.": "`ok` if the service is running.",
    "Model yüklü mü.": "Whether the model is loaded.",
    "Tahmin kaydı açık mı.": "Whether prediction logging is on.",
    "Takım sayısı.": "Number of teams.",
    "Verideki son maçtan geriye 120 gün içinde maça çıkmış takımlar, alfabetik. Tahmin uç noktaları verideki "
    "daha eski takımları da kabul eder.":
        "Teams that played within 120 days before the last match in the data, alphabetical. The prediction "
        "endpoints also accept older teams from the data.",
    "Harita sayısı.": "Number of maps.",
    "Aktif harita havuzu: son 60 günde oynanmış haritalar, alfabetik.":
        "Active map pool: maps played in the last 60 days, alphabetical.",
    "Havuzun hesaplandığı tarih (verideki son maç), YYYY-AA-GG.":
        "Date the pool was computed (last match in the data), YYYY-MM-DD.",
    "Harita tahmin modeli.": "Map prediction model.",
    "Harita modelinin sürümü (özellik seti ve güç puanı); model değişince değişir.":
        "Version of the map model (feature set and rating); changes when the model changes.",
    "Eğitim verisinin başlangıç tarihi.": "Start date of the training data.",
    "Eğitim verisinin bitiş tarihi.": "End date of the training data.",
    "Değerlendirme döneminin başlangıcı.": "Start of the evaluation period.",
    "Değerlendirme döneminin bitişi.": "End of the evaluation period.",
    "Modelin eğitimde görmediği değerlendirme döneminde harita başına ölçülen metrikler (`roc_auc`, `log_loss`, "
    "`brier_score`, `accuracy_at_0.5`).":
        "Per-map metrics measured on an evaluation period the model never saw in training (`roc_auc`, `log_loss`, "
        "`brier_score`, `accuracy_at_0.5`).",
    "Tahminde kullanılan birinci takım: istekteki ad; ad artık kullanılmıyorsa güncel adı (bkz. `resolved_teams`).":
        "First team used for the prediction: the name from the request, or its current name if that name is no "
        "longer in use (see `resolved_teams`).",
    "Tahminde kullanılan ikinci takım: istekteki ad; ad artık kullanılmıyorsa güncel adı (bkz. `resolved_teams`).":
        "Second team used for the prediction: the name from the request, or its current name if that name is no "
        "longer in use (see `resolved_teams`).",
    "İstekteki adı artık kullanılmayan takımlar: kadrosunun çekirdeği (son kadrosunun en az 3 oyuncusu) başka bir "
    "adla oynamaya devam ediyor; tahmin o güncel adla yapıldı. Çözülme yoksa boş liste.":
        "Teams whose requested name is no longer in use: the core of their roster (at least 3 players of the last "
        "lineup) plays on under another name, and the prediction used that current name. Empty list if none.",
    "Tahminde kullanılan adıyla verideki son maçtan geriye 120 gün içinde maça çıkmamış takımlar: tahmin son "
    "bilinen kadrosuyla ve eski verisiyle yapıldı, güncel olmayabilir. Yoksa boş liste.":
        "Teams that, under the name used for the prediction, haven't played within 120 days before the last match "
        "in the data: the prediction uses their last known lineup and old data and may be out of date. Empty list if none.",
    "İstekte hangi takım.": "Which team in the request.",
    "İstekteki ad.": "Name from the request.",
    "Tahminde kullanılan güncel ad.": "Current name used for the prediction.",
    "Ad zinciri, istekteki addan güncel ada; örneğin `[\"TDK\", \"1w Team\"]`.":
        "Chain of names from the requested name to the current one, e.g. `[\"TDK\", \"1w Team\"]`.",
    "İstekteki adın verideki son maçı, YYYY-AA-GG.": "Last match of the requested name in the data, YYYY-MM-DD.",
    "Çekirdeğin güncel adla ilk maçı, YYYY-AA-GG.": "First match of the core under the current name, YYYY-MM-DD.",
    "Takım.": "Team.",
    "Verideki son maçı, YYYY-AA-GG.": "Its last match in the data, YYYY-MM-DD.",
    "Artık kullanılmayan adlar ve tahminde yerlerine kullanılan güncel ad (eski ad → güncel ad): kadronun çekirdeği "
    "başka bir adla oynamaya devam ediyor. Bu adlar `teams` listesinde yok; tahmin uç noktaları kabul eder ve güncel "
    "adla tahmin eder.":
        "Names no longer in use and the current name used in their place for predictions (old name → current name): "
        "the core of the roster plays on under another name. These names aren't in `teams`; the prediction "
        "endpoints accept them and predict with the current name.",
    "İstekteki format.": "Format from the request.",
    "İstekteki seviye.": "Tier from the request.",
    "Harita.": "Map.",
    "Bu haritada team1'in kazanma olasılığı (0–1).": "team1's win probability on this map (0–1).",
    "1 − team1_win_probability.": "1 − team1_win_probability.",
    "Kazanma olasılığı yüksek olan takım.": "The team with the higher win probability.",
    "Seriyi kazanma olasılığı yüksek olan takım.": "The team more likely to win the series.",
    "Tahmini üreten model.": "The model that produced the prediction.",
    "Tahmini üreten modeller.": "The models that produced the prediction.",
    "Tahmin, modelin başarısını ölçmek için kaydedildi mi. IP ya da kişisel bilgi tutulmaz; aynı maç kısa sürede "
    "tekrar sorulursa kayıt atlanır.":
        "Whether the prediction was logged to measure the model's performance. No IP or personal data is stored; "
        "a repeat request for the same match shortly after is not logged.",
    "`model`: haritaları model seçti. `manual`: istekteki `maps` kullanıldı.":
        "`model`: the model picked the maps. `manual`: the request's `maps` were used.",
    "Gelecek haritalar: önce pick'ler, en sonda decider. Pick'lerin oynanma sırası tahmin edilmez.":
        "Maps to be played: picks first, decider last. The order in which picks are played isn't predicted.",
    "`pick` ya da `decider`. Bo1'deki tek harita banlardan kalan haritadır ve `decider` sayılır.":
        "`pick` or `decider`. The single map in a Bo1 is the one left after bans and counts as `decider`.",
    "Haritanın vetodan çıkma (seçilme ya da decider kalma) olasılığı; Bo1'de banlardan sonra kalma olasılığı. "
    "Harita veto havuzunda değilse `null`.":
        "Chance the map comes out of the veto (picked or left as decider); in Bo1, the chance it's left after the "
        "bans. `null` if the map isn't in the veto pool.",
    "Haritanın vetodan çıkma (seçilme ya da decider kalma) olasılığı.":
        "Chance the map comes out of the veto (picked or left as decider).",
    "Haritanın bu seride oynanma olasılığı. Decider ancak seri son haritaya kalırsa oynanır.":
        "Chance the map is actually played in this series. The decider is played only if the series goes to the "
        "last map.",
    "Bu haritada team1'in kazanma olasılığı (0–1). Seri başlamadan önceki tahmin; tek harita tahminiyle "
    "(`/api/v1/predict`) aynı. Aynı serinin haritaları birbirinden bağımsız değil (iki takımın o günkü durumu her "
    "haritaya yansır): decider ancak seri 1-1'e gelirse oynanır ve o durumda decider'ı kazanma olasılığı bu "
    "değerden farklıdır. Seri ve skor olasılıkları bunu hesaba katar.":
        "team1's win probability on this map (0–1). The pre-series prediction; same as the single-map prediction "
        "(`/api/v1/predict`). Maps in the same series aren't independent (both teams' form on the day carries over "
        "to every map): the decider is played only if the series reaches 1-1, and then the chance of winning it "
        "differs from this value. Series and score probabilities account for this.",
    "Bu harita kümesinin (sırası önemsiz) birlikte gelme olasılığı. Elle verilen haritalardan biri veto "
    "havuzunda değilse `null`.":
        "Chance this set of maps (in any order) is played together. `null` if one of the manually given maps "
        "isn't in the veto pool.",
    "Veto havuzundaki her harita, gelme olasılığına göre sıralı.":
        "Every map in the veto pool, sorted by the chance it's played.",
    "`lineup`'taki haritalar oynanırsa seri sonucu.": "Series result if the maps in `lineup` are played.",
    "Haritalar henüz belli değilken seri sonucu: olası bütün dizilimlerin olasılıklarıyla ağırlıklı ortalama.":
        "Series result while the maps aren't known yet: average over all possible lineups, weighted by their "
        "probabilities.",
    "Seride team1'in kazanma olasılığı (0–1). Seri olasılığı, haritalar arasındaki bağımlılığı hesaba katar: iki "
    "takımın o günkü durumu bütün haritalara ortak yansır, bu yüzden 2-0 / 0-2 skorları haritalar bağımsız "
    "olsaydı olacağından daha olasıdır.":
        "team1's probability of winning the series (0–1). The series probability accounts for the dependence "
        "between maps: both teams' form on the day carries over to every map, so 2-0 / 0-2 scores are more likely "
        "than they would be if maps were independent.",
    "Olası seri skorları; haritalar arasındaki bağımlılık hesaba katılarak.":
        "Possible series scores, accounting for the dependence between maps.",
    "Seri skoru, team1–team2 sırasıyla; örneğin `2-1`.": "Series score in team1–team2 order, e.g. `2-1`.",
    "Bu skorla bitme olasılığı.": "Chance the series ends with this score.",
}


def translatable_strings(spec: dict) -> set[str]:
    """Şemada /docs'ta görünen metinler: summary, description, etiket adları."""
    found: set[str] = set()

    def walk(o):
        if isinstance(o, dict):
            for k, v in o.items():
                if k in ("summary", "description") and isinstance(v, str):
                    found.add(v)
                elif k == "tags" and isinstance(v, list):
                    for t in v:
                        found.add(t if isinstance(t, str) else t.get("name", ""))
                        walk(t)
                else:
                    walk(v)
        elif isinstance(o, list):
            for v in o:
                walk(v)

    walk(spec)
    found.discard("")
    return found


def translate(spec: dict) -> dict:
    """Şemanın derin kopyası, metinler İngilizce (çevirisi olmayan metin olduğu gibi kalır)."""
    out = copy.deepcopy(spec)

    def walk(o):
        if isinstance(o, dict):
            for k, v in list(o.items()):
                if k in ("summary", "description") and isinstance(v, str):
                    o[k] = EN.get(v, v)
                elif k == "tags" and isinstance(v, list):
                    for i, t in enumerate(v):
                        if isinstance(t, str):
                            v[i] = EN.get(t, t)
                        else:
                            t["name"] = EN.get(t.get("name", ""), t.get("name", ""))
                            walk(t)
                else:
                    walk(v)
        elif isinstance(o, list):
            for v in o:
                walk(v)

    walk(out)
    return out
