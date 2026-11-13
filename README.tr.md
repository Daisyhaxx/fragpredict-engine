# CS2 Maç Tahmin Motoru

Bu proje profesyonel Counter-Strike 2 maçlarını tahmin ediyor: hangi haritaların
oynanacağını, her haritayı hangi takımın kazanacağını ve seriyi kimin alacağını. Tek bir Jupyter notebook'ta kalmayıp, gerçek bir ML
sisteminin nasıl kurulacağını denemek için başladı — tek uzun bir script yerine,
veri temizliği, feature engineering, model eğitimi ve API üzerinden tahmin
sunumu için ayrı ayrı aşamalar.

**Canlı demo:** [fragpredict.duckdns.org](https://fragpredict.duckdns.org): iki takım ve bir
format (Bo1/Bo3/Bo5) seç; muhtemel haritaları, her haritanın galibiyet olasılığını ve seri
olasılığını gör. Haritaları kendin de seçebilirsin.

> 🇬🇧 For the English README, see [README.md](README.md).

## Genel Bakış

İki takım ve bir harita ver — mesela Team Vitality vs Natus Vincere, Mirage'da —
her iki taraf için kalibre edilmiş bir galibiyet olasılığı dönsün. Haritalar henüz
belli değilse ikinci bir model harita vetosunu tahmin ediyor: hangi haritaların
gelebileceğini, bunlarla da seri olasılığını ve skor dağılımını. Harita modeli, ~3
yıllık profesyonel maç geçmişiyle eğitilmiş bir logistic regression (ayrı tutulan bir
validation döneminde XGBoost, LightGBM ve CatBoost'a denk ya da onlardan iyi çıktı),
bir FastAPI endpoint'i üzerinden sunuluyor, tahminler de daha sonra incelenebilsin
diye bir Postgres veritabanına (Supabase) kaydediliyor.

```
ham CSV'ler (profesyonel maç geçmişi)
   │
   ▼
src/eda_cleaning.py   →  temizlik, şema doğrulama, sızıntı-güvenli hedef türetme
   │
   ▼
src/pipeline.py       →  sızıntısız feature engineering (oyuncu puanları, form, H2H,
   │                      kadro istikrarı, oyuncu performansı, harita-özel Elo...)
   ▼
src/train.py          →  kronolojik train/val/test split, logistic regression /
   │                      XGBoost / LightGBM / CatBoost karşılaştırması (şampiyon
   │                      validation'da seçilir), Optuna tuning, olasılık kalibrasyonu
   ▼
src/predict.py         → inference katmanı (train/serve tutarsızlığını önlemek için
   │                      pipeline.py'nin aynı feature fonksiyonlarını yeniden kullanır)
   ▼
api/main.py             → FastAPI servisi, /api/v1/predict, Supabase loglama
```

Harita vetosu modeli bunun yanında duruyor: `src/eda_cleaning.py` her maçın harita
sırasını ve o tarihteki harita havuzunu da yazıyor (`match_veto.parquet`), `src/veto.py`
vetoyu bundan öğreniyor, `src/series.py` de harita modeliyle birleştirip seri olasılığını
çıkarıyor.

## Sonuçlar

Mevcut şampiyon model (logistic regression, sigmoid ile kalibre edilmiş), **kesinlikle
kronolojik, hiç görülmemiş bir test döneminde** (28 Mayıs – 7 Kasım 2026: 1.027 maçtan
2.080 harita) değerlendirildi. Şampiyon validation döneminde seçiliyor; test dönemi
seçimde hiç kullanılmadı:

| Metrik | Değer | %95 GA |
|---|---|---|
| ROC-AUC | 0.651 | 0.626 – 0.674 |
| Log Loss | 0.654 | 0.641 – 0.666 |
| Brier Score | 0.231 | 0.225 – 0.237 |
| Doğruluk (@0.5) | %60.6 | %58.4 – %62.8 |

Güven aralıkları, 1.027 test maçı üzerinden bootstrap ile hesaplandı (aynı maçın
haritaları birlikte örneklenir).

Aynı test döneminde modelin önceki sürümünün (takım adı Elo'su etrafında kurulu 43
feature) log loss'u 0.6588'di; yenisi 0.0053 daha düşük (eşli bootstrap %95 GA 0.0007 –
0.0098). Canlı site maçta oynayacak kadroları önceden bilmiyor, bu da kazancı kabaca
yarıya indiriyor; bkz. [Sınırlamalar](#sınırlamalar-ve-çıkarılan-dersler).

Tahminler **takım sırasından bağımsız**: "A vs B" ile "B vs A" her zaman birbirinin
tam tümleyeni olan olasılıklar alır (bkz. [takım sırası yanlılığı](#sınırlamalar-ve-çıkarılan-dersler)).

### Harita vetosu ve seri

Veto modeli bir Bo3 vetosunu havuzdaki 7 haritanın sıralaması olarak ele alıyor (ban,
ban, pick, pick, ban, ban, decider). Her adım kalan haritalar arasından bir seçim. Seçimi
iki takımın her haritadaki son dönem oynama payı, harita Elo'su, galibiyet oranı ve
deneyimi belirliyor. Veride hangi haritaların oynandığı var, ama banlar ve vetoya hangi
takımın başladığı yok. Bu yüzden model, oynananlarla uyumlu tüm vetoların toplamını
kullanıyor. Dönemler harita modeliyle aynı (validation Kasım 2025 – Mayıs 2026, test
Mayıs – Kasım 2026), Bo3 maçları:

| Validation / test | Model | Rastgele |
|---|---|---|
| Modelin en olası 3 haritaya verdiği olasılık | %14,4 / %15,0 | – |
| Bu 3 haritanın tam olarak gelme oranı (sıra önemsiz) | %17,5 / %14,0 | %2,9 |
| Oynanan haritaların modelin ilk 3'ünde olma oranı | %64,5 / %60,5 | %42,9 |
| Decider isabeti (bilinen maçlarda) | %26,5 / %24,9 | %14,3 |

Seriyi kim kazanır (Bo3, 630 / 851 maç):

| Validation / test | Log loss | Doğruluk |
|---|---|---|
| Veto modeli × harita modeli | 0.605 / 0.622 | %67,0 / %63,3 |
| 7 harita eşit ağırlıklı × harita modeli | 0.605 / 0.620 | %66,5 / %63,8 |
| Sadece Elo | 0.623 / 0.657 | %64,0 / %61,2 |

Seri olasılığı sadece Elo'yu geçiyor (test log loss −0.035, %95 GA −0.050 ile −0.021
arası), ama veto modelinin harita ağırlıkları onu iyileştirmiyor; bkz.
[Sınırlamalar](#sınırlamalar-ve-çıkarılan-dersler). Veto modeli ürün için var: hangi
haritaların gelebileceğini, görülmemiş veride tutan olasılıklarla söylüyor.

**Bir serinin haritaları birbirinden bağımsız değil.** İki takımın o günkü oyunu bütün
haritalara yansıyor, bu yüzden 2-0'lar bağımsız haritaların gerektirdiğinden daha sık.
Yukarıdaki tablo haritaları bağımsız sayıyor; sitedeki seri olasılığı ise seri başına
ortak bir etki ekliyor (logit ölçeğinde σ = 0,657, test döneminden önceki veriyle
uyduruldu). Her haritanın kendi olasılığı aynı kalıyor ve seri kazananı pratikte
değişmiyor (test log loss 0.622 → 0.621, doğruluk aynı), ama skor dağılımı düzeliyor:
testte 3. haritaya giden Bo3 serilerinin tahmini oranı %46,3'ten %42,4'e iniyor;
gerçekleşen oran da %42,4.

Bağlam için: CS2 yüksek varyanslı bir oyun ve neredeyse-mükemmel tahmin
gerçekçi bir hedef değil. Bu modelin neleri yapıp
neleri yapamadığına dair dürüst bir tartışma için aşağıdaki
[Sınırlamalar ve Çıkarılan Dersler](#sınırlamalar-ve-çıkarılan-dersler) bölümüne bakın.

## Veri

Kaynak: profesyonel CS2 maç geçmişi (tier 1-3), **6.008 maç / 12.479 oynanan
harita**, **488 takım** ve **1.569 oyuncu**, **25 Ekim 2023 – 7 Kasım 2026**
aralığında. Çok daha fazla maçın seri sonucu (ve çoğunlukla kadroları) var ama harita
satırları yok; bunlarla birlikte 11.426 maç ediyor (Ocak 2023'ten itibaren) ve oyuncu
puanları hepsini kullanıyor.

Ham CSV'ler repoda, `data/raw/` altında bulunuyor (CC BY-SA 4.0, bkz.
[Veri Kaynağı](#veri-kaynağı)). Veriyi güncellemek için Kaggle'dan son sürümü indirip bu
dosyaların yerine koy:
- `cs2_all_tiers_games.csv`, `cs2_tier1_games.csv`, `cs2_tier2_games.csv`, `cs2_tier3_games.csv`
- `teams.csv`, `players.csv`, `tournaments.csv`

## Feature Engineering

Tüm feature'lar **kesinlikle sızıntısız (leakage-free)** hesaplanacak şekilde
tasarlandı: herhangi bir maç için hesaplanan rolling/expanding istatistik,
SADECE o maçtan *kesinlikle önceki* maçların verisini kullanır. Bu, özel bir
dikkat gerektirdi çünkü kaynak veride aynı seriye (best-of) ait tüm haritalar
birebir aynı zaman damgasını paylaşıyor — saf kronolojik sıralama tek başına,
aynı serinin haritaları arasındaki sızıntıyı önlemeye yetmiyor.

| Grup | Açıklama |
|---|---|
| Oyuncu Puanı | Her oyuncunun kendi güç puanı; takım gücü = kadronun ortalaması (aşağıda) |
| Team Form | Son 5 maçtaki galibiyet oranı |
| Head-to-Head | İki takımın birbirine karşı tarihsel galibiyet oranı |
| Player Firepower | Başlangıç kadrosunun rolling ADR / KAST'ı ve kadronun ortalama deneyimi |
| Harita-özel Elo | Her (takım, harita) çifti için ayrı Elo rating ve takımın o haritadaki deneyimi |
| Rest Days | Takımın önceki maçından bu yana geçen gün sayısı |
| Win/Loss Streak | Anlık, işaretli momentum serisi |
| Roster Stability | Bir önceki maça göre kadro örtüşmesi |

Model bu gruplardan kurulan 28 sayısal feature kullanıyor (çoğu her takımın değeri ve
iki takım arasındaki fark). Önceki sürümlerde takım Elo'su, son 10 / tüm maçlardaki form,
haritadaki galibiyet oranı ve K–D farkı formu da vardı; oyuncu puanı varken ölçülebilir
bir katkıları kalmadı ve çıkarıldılar.

**Oyuncu puanı.** Takım adı zayıf bir kimlik: başka bir organizasyona geçen kadro sıfırdan
başlar, oyuncularının çoğunu değiştirip adını koruyan takım ise eski puanını taşır. Bu
yüzden takım Elo'su yerine her oyuncunun bir Glicko puanı var. Puanın belirsizliği oyuncu
oynadıkça azalıyor, oynamadığı sürede artıyor (yeni ve uzun aradan dönen oyuncuların
puanı daha hızlı değişiyor); takımın gücü de kadrodaki oyuncuların puan ortalaması. Her
harita ayrı bir sonuç ve round farkıyla ağırlıklandırılıyor (13-2, 13-11'den daha çok
sayılıyor); harita satırı olmayan maçlar seri skoruyla sayılıyor. Kadrolar harita
satırlarından, harita satırı yoksa maçın toplam istatistik satırından geliyor. Takımın
hiçbir oyuncusu bilinmiyorsa onun yerine takım adının Elo'su kullanılıyor.

## Proje Yapısı

```
├── data/
│   ├── raw/                  # Kaggle'dan gelen girdi CSV'leri
│   └── processed/            # temizlenmiş parquet dosyaları (API üçünü okur)
├── src/
│   ├── eda_cleaning.py       # adım 1: temizlik ve doğrulama
│   ├── pipeline.py           # adım 2: feature engineering
│   ├── player_rating.py      # oyuncu puanları (takım gücü = kadro ortalaması)
│   ├── train.py              # adım 3: model eğitimi ve kalibrasyon
│   ├── map_context.py        # her takımın belli bir andaki havuz haritalarındaki durumu
│   ├── veto.py               # harita vetosu modeli (hangi haritalar gelir)
│   ├── series.py             # seri olasılığı + değerlendirmesi
│   ├── predict.py            # adım 4: inference
│   └── symmetry.py           # takım sırasından bağımsızlık (train ve predict ortak)
├── api/
│   └── main.py                # FastAPI servisi
├── web/
│   ├── index.html             # / adresinde sunulan tek sayfalık arayüz
│   └── docs.html              # /docs adresinde sunulan API dokümantasyonu
├── tests/
│   └── test_train_serve_parity.py  # canlı feature'lar == eğitimdeki feature'lar
├── deploy/
│   ├── huggingface/
│   │   └── README.md          # Hugging Face Space ayarları (front matter)
│   └── supabase/
│       ├── predictions_rls.sql        # predictions tablosuna yalnızca ekleme izni
│       └── series_predictions.sql     # series_predictions tablosu + yalnızca ekleme izni
├── models/                    # eğitilmiş model dosyaları + metadata
├── Dockerfile                 # API + arayüz imajı (sadece servis bağımlılıkları)
├── requirements.txt           # tam liste: pipeline + eğitim + API
├── requirements-serve.txt     # sadece API
└── env.example
```

## Kurulum

```bash
pip install -r requirements.txt
```

`env.example` dosyasını `.env` olarak kopyala ve Supabase proje URL'ini ve publishable
anahtarını gir (Project Settings → API). Tahmin kaydı isteğe bağlı; bkz.
[Tahmin Kaydı](#tahmin-kaydı).

## Pipeline'ı Çalıştırma

Her aşama sırayla çalıştırılmalı — her aşama bir öncekinin çıktısını okuyor:

```bash
# 1. Ham CSV'leri temizle -> data/processed/{maps_clean,matches_summary,match_veto,match_lineups}.parquet
python -m src.eda_cleaning --raw-dir data/raw --output-dir data/processed

# 2. Feature engineering -> data/processed/features_engineered.parquet
python -m src.pipeline --processed-dir data/processed --output-dir data/processed

# 3. Eğit + kalibre et + ayarla -> models/champion_model.pkl
#    (--skip-test: test dönemini hiç puanlama; final model yine tüm veriyle eğitilir)
python -m src.train --features-path data/processed/features_engineered.parquet --output-dir models

# 4. Harita vetosu modeli -> models/veto_model.json (~5 dk; 3. adımın bölme tarihlerini kullanır)
python -m src.veto

# 5. Seri tahminini değerlendir -> models/series_eval.json
python -m src.series

# 6. Komut satırından tahmin al: tek harita, muhtemel haritalar ya da senin seçtiğin haritalar
python -m src.predict --team1 "Team Vitality" --team2 "Natus Vincere" --map Mirage
python -m src.predict --team1 "Team Vitality" --team2 "Natus Vincere" --bestof 3
python -m src.predict --team1 "Team Vitality" --team2 "Natus Vincere" --bestof 3 --maps Nuke,Mirage,Inferno
```

`--maps` ile önce pick'leri, en sonda decider'ı yaz.

`src.veto` ve `src.series` de `--skip-test` alıyor. Seri etkisi σ, harita modelinin
sürümüyle birlikte `models/model_metadata.json`'da saklanıyor ve aynı model sürümü yeniden
eğitilince korunuyor; yenisini `python -m src.series --set-sigma <değer>` yazar.

## API'yi Çalıştırma

```bash
uvicorn api.main:app --reload --port 8000
```

Web arayüzü: `http://localhost:8000/`, deneme kutulu API dokümantasyonu: `http://localhost:8000/docs` (`web/docs.html`, `/openapi.json`'dan oluşturuluyor).

| Endpoint | Açıklama |
|---|---|
| `GET /` | Web arayüzü (`web/index.html`) |
| `GET /docs` | API dokümantasyonu (`web/docs.html`) |
| `GET /health` | Servis sağlık kontrolü |
| `GET /api/v1/teams` | Verinin son 120 gününde maça çıkmış takımlar (tahmin yine verideki her takım için yapılabilir) |
| `GET /api/v1/maps` | Aktif harita havuzu (son 60 günde oynanan haritalar) |
| `GET /api/v1/model` | Model adı, veri aralığı ve görülmemiş test metrikleri |
| `POST /api/v1/predict` | Tek harita tahmini üretir; yapılandırılmışsa Supabase'e loglar |
| `POST /api/v1/predict-series` | Muhtemel haritalar (ya da verdiğin `maps`: pick'ler, en sonda decider), her haritanın galibiyet olasılığı, seri olasılığı ve skor dağılımı |

İki tahmin endpoint'i de `model_version` döndürüyor (şu an `pg-28`); feature seti ya da
puan sistemi değişince değişir. Kaydedilen tahminlerde `model_name` içinde yer alıyor
(örneğin `Logistic Regression [pg-28]`), böylece her kayıt onu üreten modelle
eşleştirilebiliyor.

Supabase yapılandırılmamışsa API sorunsuz şekilde çalışmaya devam eder —
tahminler yine döner, sadece loglanmaz (`logged_to_db: false`). Bilinmeyen takım
ve tier değerleri `400` ile reddedilir (CLI, görülmemiş takımlar için soğuk başlangıç
tahminine hâlâ izin veriyor).

## Yayınlama

`Dockerfile` sadece servis için gereken imajı kurar: champion modeli, veto modelini ve
predictor'ın okuduğu üç parquet dosyasını (`maps_clean`, `matches_summary`,
`match_lineups`) kopyalar. Açılış, geçmiş tabloları ve oyuncu puanları kurulurken ~3 sn
sürer.

### Canlı Demo (VPS)

[Canlı demo](https://fragpredict.duckdns.org) küçük bir VPS'te (2 vCPU, 4 GB RAM) Docker
Compose servisi olarak çalışıyor. Container dışarıya hiç port açmıyor. Aynı Docker
ağındaki bir Caddy reverse proxy alan adını container'a yönlendiriyor ve HTTPS
sertifikasını Let's Encrypt'ten otomatik alıyor.

```yaml
# docker-compose.yml, sunucuda Dockerfile ile aynı klasörde
services:
  fragpredict:
    build: .
    restart: unless-stopped
    env_file: .env
    networks:
      - proxy

networks:
  proxy:
    external: true
    name: <caddy-agi>   # Caddy'nin çalıştığı Docker ağı
```

```
# Caddyfile
fragpredict.duckdns.org {
	reverse_proxy fragpredict:7860
}
```

Yeni bir sürümü yayınlamak için (örneğin yeniden eğitimden sonra) değişiklikleri
`main`'e push'la ve sunucuda şunu çalıştır:

```bash
cd /opt/fragpredict && git pull && docker compose up -d --build
```

### Hugging Face Spaces

Aynı imaj Docker Space olarak da çalışır:

```bash
pip install -U huggingface_hub
hf auth login
hf repos create <kullanici>/fragpredict --type space --sdk docker

hf upload <kullanici>/fragpredict . . --repo-type space \
  --include "Dockerfile" --include "requirements-serve.txt" \
  --include "api/*.py" --include "src/*.py" --include "web/*" \
  --include "models/champion_model.pkl" --include "models/model_metadata.json" \
  --include "models/veto_model.json" \
  --include "data/processed/maps_clean.parquet" --include "data/processed/matches_summary.parquet" \
  --include "data/processed/match_lineups.parquet"
hf upload <kullanici>/fragpredict deploy/huggingface/README.md README.md --repo-type space
```

Yeniden eğitimden sonra ilk `hf upload` komutunu tekrar çalıştırman yeterli.

### Tahmin Kaydı

Tahmin kaydı isteğe bağlı. Açmak için önce Supabase SQL Editor'de
`deploy/supabase/predictions_rls.sql` ve `deploy/supabase/series_predictions.sql`
dosyalarını çalıştır. Bu dosyalar publishable anahtara (`sb_publishable_…`)
`predictions` ve `series_predictions` tablolarında yalnızca satır ekleme izni verir;
okuma, güncelleme ve silme izni yoktur. Sonra `SUPABASE_URL` ve `SUPABASE_KEY`
(publishable anahtar) değerlerini gir: sunucuda `docker-compose.yml` ile aynı klasördeki
`.env` dosyasına, Hugging Face'te Space ayarlarına **Secret** olarak. Space Variable'ı
olarak ekleme, çünkü Variable'lar herkese açıktır. Anahtar sızsa bile yapılabilecek tek
şey satır eklemek olur; bunu herkese açık API zaten yapıyor.

API'de tabloyu koruyan iki önlem var, ikisi de IP adresi kullanmıyor:
- **Yazma bütçesi:** Dakikada en fazla 30, günde en fazla 3.000 satır.
- **Tekrar kontrolü:** Aynı maç ve harita (seride: aynı format ve haritalar), takım
  sırası ne olursa olsun, 10 dakika içinde tekrar kaydedilmez.

Bir kayıt atlandığında tahmin yine döner, yalnızca o kayıt yazılmaz.

## Sınırlamalar ve Çıkarılan Dersler

Modelin ne yapamadığını da açıkça söylemekte fayda var, sadece ne yaptığını değil.

- **CS2 yüksek varyanslı bir oyun.** ~0.65 ROC-AUC, bu problem için gerçekçi bir
  tavan — modelleme yaklaşımının bir eksikliği değil.
- **Canlı site maçta kimin oynayacağını bilmiyor.** Oyuncu puanı kadroya ihtiyaç duyuyor,
  oynanmamış bir maçın kadrosu ise veride yok. Site her takımın en az dört oyuncusu
  bilinen son kadrosunu varsayıyor; böyle bir kadrosu olmayan takımlarda (takım
  listesindeki 365 takımın 172'si) takım adının Elo'suna düşüyor. Bunun bir bedeli var:
  test döneminde log loss, gerçekte oynayan kadrolarla 0.6536, varsayılan kadrolarla
  0.6562; önceki modelde 0.6588. Yani canlı koşulda iyileşme ölçülenin yaklaşık yarısı ve
  tek başına önceki modelden ayırt edilemiyor (−0.0026, %95 GA −0.0072 ile +0.0020 arası).
- **Kalibrasyon zamanla kayıyor (concept drift).** Sahne evrimleşiyor — kadrolar
  değişiyor, yeni takımlar yükseliyor. Bir dönemde öğrenilen kalibrasyon eğrisi,
  sonraki bir dönemde mükemmel diyagonal olmayacaktır. Bu varsayılmadı, açıkça
  ölçüldü ve olası bir çözüm olarak cross-fitted kalibrasyon denendi — işe
  yaramadı, bu da nedenin bir kalibrasyon yöntemi sorunu değil, gerçek bir
  dağılım kayması olduğunu doğruladı. Pratik çözüm: veri biriktikçe periyodik
  olarak yeniden eğitmek.
- **Sahne değişse de eski veri hâlâ işe yarıyor.** Farklı eğitim pencerelerini
  (6/12/18 ay vs. tüm geçmiş) karşılaştıran ampirik bir test, tüm ~2.5 yıllık
  geçmişin, yakınlığa göre kırpılmış herhangi bir alt kümeden daha iyi performans
  gösterdiğini ortaya çıkardı — bu veri seti büyüklüğünde örneklem büyüklüğü,
  eskimenin önüne geçti. Veri biriktikçe bu değişebilir.
- **Geliştirme sırasında 2 gerçek veri sızıntısı bug'ı yakalandı** (bunları
  isimlendirmeye değer, çünkü yakalanmaları da mühendislik sürecinin bir
  parçasıydı):
  1. Kaynak veride `team_id`, istikrarlı bir takım kimliği *değil* (aynı takım
     maçlar arasında düzinelerce farklı ID altında görünüyor) — takım
     eşleştirmesi isim üzerinden yapılmak zorunda kaldı.
  2. Harita-özel Elo implementasyonu başlangıçta aynı maçın iki perspektifini
     (team1/team2) tek bir döngüde işliyordu, bu da ikinci satırın birincinin
     *az önce güncellediği* rating'i maç öncesiymiş gibi okumasına ve o maçın
     kendi sonucunun sızmasına yol açtı. Test ROC-AUC'sindeki gerçekçi olmayan
     bir sıçrama (0.65 → 0.78) sayesinde yakalandı ve her maçın tam olarak bir
     kez işlenmesi sağlanarak düzeltildi.
- **Takım sırası yanlılığı (bulundu ve düzeltildi).** Kaynak veride team1/team2
  sırası rastgele değil — team1 haritaların ~%53'ünü kazanıyor ve çoğunlukla Elo'su
  daha yüksek. Sadece bu sırayla eğitilen model "önce yazılan takıma" ~5 puanlık bir
  bonus öğrenmişti; oysa bu bonusun veride karşılığı yok: özellikler hesaba
  katıldıktan sonra sıra etkisi ≈0. API/arayüz kullanıcıları sırayı kendileri
  seçtiği için aynı maç, sıraya göre farklı tahmin alıyordu (test maçlarının ~%15'inde
  favori değişiyordu). Çözüm (`src/symmetry.py`): her split bölümü, bölündükten
  *sonra* ayna satırlarla (takımlar yer değiştirmiş, etiket ters) genişletiliyor ve
  her tahmin iki sıranın ortalaması alınarak üretiliyor; böylece
  P(A, B'yi yener) + P(B, A'yı yener) = 1 tam olarak sağlanıyor. Modelin ortalama
  öncesi kendi tutarsızlığı 6,1 puandan 1,9 puana indi; test log loss'u 0.6614'ten
  (eski model, kullanıcı sırası rastgele) 0.6576'ya iyileşti. Sırayı sabit bir
  kuralla belirlemek (alfabetik ya da yüksek Elo önde) de sıra bağımlılığını
  gideriyor ama daha isabetli çıkmadı.
- **Modeller arası seçim gürültüydü, en basit model kazandı.** Şampiyon eskiden test
  setindeki log loss'a göre seçilip yine aynı test setinde raporlanıyordu — hafif bir
  seçim yanlılığı (raporlanan log loss'u ortalama 0.0008, en fazla 0.0025 iyimser
  gösteriyordu). Artık validation döneminde seçiliyor. Karşılaştırma 10 farklı
  seed'le tekrarlandığında gradient boosting modelleri seed'e göre yer değiştirdi
  (validation'ı 7 çalıştırmada XGBoost, 3'ünde CatBoost kazandı) ve tüm ikili farklar
  bootstrap güven aralığının içinde kaldı. Logistic regression 10 çalıştırmanın
  hepsinde validation'da en iyi log loss'u verdi, deterministik ve testte en iyi ağaç
  modeli kadar iyi; bu yüzden şampiyon o: mevcut feature'larla gradient boosting ek bir
  doğrusal olmayan sinyal bulamıyor. Seçim kuralı modelden bağımsız kalıyor; ileride
  eklenen feature'lar ağaç modellerine bulacak bir şey verirse onlar öne geçer.
  Yan etki: logistic regression sadece numerik feature'ları kullanıyor, bu yüzden
  seviye (tier) ve seri (BO) bir tahmini değiştirmiyor (sıradan bağımsızlık altında
  bunlar ancak etkileşim üzerinden etkili olabilirdi). Harita ise haritaya özel Elo ve
  deneyim üzerinden etkisini koruyor.
- **Veto modeli hangi haritaların muhtemel olduğunu biliyor, kesin dizilimi değil.** En
  olası 3 haritası yaklaşık 6 maçta 1 birlikte geliyor. Bu rastgeleden 5 kat sık, ve
  modelin verdiği olasılık gerçekleşme sıklığıyla örtüşüyor. Tek tek haritalar daha
  kolay: modelin en olası haritası yaklaşık 3 maçta 2 dizilimde.
  - **Basit kural:** Her harita için iki takımın 90 günlük oynama payını toplamak,
    oynanan haritaları bulmakta neredeyse aynı iyi. Model 1–2 puan önde ve %95 güven
    aralığı 0'ı içeriyor.
  - **Bo1:** Sadece 99 / 127 maç var. Kalan harita olasılıkları validation'da fazla
    iddialı çıktı (%32 dedi, %19 gerçekleşti), testte ise tuttu (%29 / %28).
- **Hangi haritaların geldiği seriyi kimin alacağını pek değiştirmiyor.** 7 haritaya eşit
  ağırlık vermek, seri kazananını veto modelinin ağırlıkları kadar iyi tahmin ediyor
  (testte biraz daha iyi). Gerçekte oynanan haritaları bilmek bile işe yaramıyor. Sebebi,
  bir takımın galibiyet olasılığının haritadan haritaya az değişmesi: gerçek haritalar
  onu medyan 1 puandan az oynatıyor.
- **Harita olasılıkları seri öncesi tahmin.** Bir serinin haritaları birbirine bağlı
  olduğu için (bkz. [Harita vetosu ve seri](#harita-vetosu-ve-seri)) her haritanın
  olasılığı seri başlamadan önceki tahmin. Bo3 1-1'e gelirse decider'daki olasılık
  çoğunlukla gösterilenden biraz daha %50'ye yakın; API bu koşullu olasılığı döndürmüyor.
  Seri etkisi 3 haritalık serilerin oranını düzeltiyor, ama skor dağılımının tamamındaki
  kazancı küçük ve gürültünün içinde (test skor log loss −0.0036, %95 GA −0.0090 ile
  +0.0023 arası).
- **Tahmin edilmeyenler: harita sırası ve kimin neyi seçtiği.** Vetoya hangi takımın
  başladığı veride yok, bu yüzden bir pick'in 1. mi 2. map mi olduğu yazı-tura. Bir
  haritayı hangi takımın seçtiği de ayırt edilemiyor. "Takımlar kendi güçlü haritasını
  seçer" ile "takımlar rakibinkini engellemek için seçer" oynanan haritalara tam olarak
  aynı derecede uyuyor, çünkü olabilirlik simetrik. Model ilk yorumu kural olarak
  alıyor. İlk eğitim, pick'lerin ters olduğu daha kötü bir yerel optimumda takılmıştı;
  birkaç farklı başlangıç noktasından eğitmek bunu düzeltti.
- **Harita satırları eksik 967 Bo3 maçı** veto modelinden çıkarıldı (harita modeli
  onları kullanmaya devam ediyor).
- **Test edildi ama benimsenmedi** (negatif sonuçlar, şeffaflık için burada
  tutuluyor): yakınlık-ağırlıklı eğitim örnekleri, daha geniş Optuna araması
  (100 deneme) ve Optuna ile ayarlanmış CatBoost — hepsi, tutulan test setinde
  daha basit karşılıklarından *daha kötü* performans gösterdi. ~1.600 satırlık
  bir validation setiyle, agresif hiperparametre araması genelleme yapmak yerine
  validation gürültüsüne aşırı uyum sağlama eğiliminde.

## Veri Kaynağı

Veri seti, ektarr'ın [Kaggle'daki Counter-Strike Pro Matches](https://www.kaggle.com/datasets/ektarr/counter-strike-pro-matches)
veri seti,
[CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/) lisanslı. CSV'lerin bir
kopyası `data/raw/` altında bulunuyor; en güncel sürüm Kaggle sayfasında.

Bu repoda ve canlı demoda bu veriden türetilmiş işlenmiş dosyalar da var:
`maps_clean.parquet`, `matches_summary.parquet`, `features_engineered.parquet`,
`match_veto.parquet` ve `match_lineups.parquet` (temizlenmiş, maç ve harita düzeyinde
yeniden düzenlenmiş). Lisansın "aynı lisansla
paylaş" şartı gereği bu dosyalar da CC BY-SA 4.0 ile paylaşılıyor.

## Lisans

Kod [MIT Lisansı](LICENSE) ile yayımlanıyor.

Verinin lisansı ayrıdır: `data/raw/` altındaki Kaggle CSV'leri ve onlardan türetilen
`data/processed/` dosyaları MIT değil, CC BY-SA 4.0 lisanslıdır
(bkz. [Veri Kaynağı](#veri-kaynağı)).
