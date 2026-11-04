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
gelebileceğini, bunlarla da seri olasılığını ve skor dağılımını. Harita modeli, ~2.5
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
src/pipeline.py       →  sızıntısız feature engineering (Elo, form, H2H, kadro
   │                      istikrarı, oyuncu performansı, harita-özel rating'ler...)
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
kronolojik, hiç görülmemiş bir test döneminde** (Mayıs–Ekim 2026) değerlendirildi.
Şampiyon validation döneminde seçiliyor; test dönemi seçimde hiç kullanılmadı:

| Metrik | Değer | %95 GA |
|---|---|---|
| ROC-AUC | 0.649 | 0.624 – 0.674 |
| Log Loss | 0.658 | 0.646 – 0.671 |
| Brier Score | 0.233 | 0.227 – 0.239 |
| Doğruluk (@0.5) | %60.2 | %58.0 – %62.6 |

Güven aralıkları, 922 test maçı üzerinden bootstrap ile hesaplandı (aynı maçın
haritaları birlikte örneklenir).

Tahminler **takım sırasından bağımsız**: "A vs B" ile "B vs A" her zaman birbirinin
tam tümleyeni olan olasılıklar alır (bkz. [takım sırası yanlılığı](#sınırlamalar-ve-çıkarılan-dersler)).

### Harita vetosu ve seri

Veto modeli bir Bo3 vetosunu havuzdaki 7 haritanın sıralaması olarak ele alıyor (ban,
ban, pick, pick, ban, ban, decider). Her adım kalan haritalar arasından bir seçim. Seçimi
iki takımın her haritadaki son dönem oynama payı, harita Elo'su, galibiyet oranı ve
deneyimi belirliyor. Veride hangi haritaların oynandığı var, ama banlar ve vetoya hangi
takımın başladığı yok. Bu yüzden model, oynananlarla uyumlu tüm vetoların toplamını
kullanıyor. Dönemler harita modeliyle aynı (validation Kasım 2025 – Mayıs 2026, test
Mayıs – Ekim 2026), Bo3 maçları:

| Validation / test | Model | Rastgele |
|---|---|---|
| Modelin en olası 3 haritaya verdiği olasılık | %14,4 / %14,9 | – |
| Bu 3 haritanın tam olarak gelme oranı (sıra önemsiz) | %17,5 / %14,7 | %2,9 |
| Oynanan haritaların modelin ilk 3'ünde olma oranı | %64,5 / %60,1 | %42,9 |
| Decider isabeti (bilinen maçlarda) | %26,5 / %25,5 | %14,3 |

Seriyi kim kazanır (Bo3, 630 / 756 maç):

| Validation / test | Log loss | Doğruluk |
|---|---|---|
| Veto modeli × harita modeli | 0.614 / 0.633 | %66,8 / %63,4 |
| 7 harita eşit ağırlıklı × harita modeli | 0.613 / 0.631 | %67,0 / %63,5 |
| Sadece Elo | 0.623 / 0.657 | %64,0 / %61,8 |

Seri olasılığı sadece Elo'yu geçiyor (test log loss −0.024, %95 GA 0.011 – 0.036), ama
veto modelinin harita ağırlıkları onu iyileştirmiyor; bkz.
[Sınırlamalar](#sınırlamalar-ve-çıkarılan-dersler). Veto modeli ürün için var: hangi
haritaların gelebileceğini, görülmemiş veride tutan olasılıklarla söylüyor.

Bağlam için: CS2 yüksek varyanslı bir oyun ve neredeyse-mükemmel tahmin
gerçekçi bir hedef değil. Bu modelin neleri yapıp
neleri yapamadığına dair dürüst bir tartışma için aşağıdaki
[Sınırlamalar ve Çıkarılan Dersler](#sınırlamalar-ve-çıkarılan-dersler) bölümüne bakın.

## Veri

Kaynak: profesyonel CS2 maç geçmişi (tier 1-3), **5.903 maç / 12.235 oynanan
harita**, **483 takım** ve **1.566 oyuncu**, **25 Ekim 2023 – 24 Ekim 2026**
aralığında.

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
| Team Form | Son 5 / 10 / tüm maçlardaki galibiyet oranı |
| Map Advantage | Takımın o spesifik haritadaki tarihsel galibiyet oranı |
| Head-to-Head | İki takımın birbirine karşı tarihsel galibiyet oranı |
| Player Firepower | Başlangıç kadrosunun rolling ADR / KAST / rating'i |
| Elo Rating | Klasik, iteratif olarak güncellenen güç puanı |
| Harita-özel Elo | Her (takım, harita) çifti için ayrı Elo rating |
| Rest Days | Takımın önceki maçından bu yana geçen gün sayısı |
| Win/Loss Streak | Anlık, işaretli momentum serisi |
| Roster Stability | Bir önceki maça göre kadro örtüşmesi |

## Proje Yapısı

```
├── data/
│   ├── raw/                  # Kaggle'dan gelen girdi CSV'leri
│   └── processed/            # temizlenmiş parquet dosyaları (API ikisini okur)
├── src/
│   ├── eda_cleaning.py       # adım 1: temizlik ve doğrulama
│   ├── pipeline.py           # adım 2: feature engineering
│   ├── train.py              # adım 3: model eğitimi ve kalibrasyon
│   ├── map_context.py        # her takımın belli bir andaki havuz haritalarındaki durumu
│   ├── veto.py               # harita vetosu modeli (hangi haritalar gelir)
│   ├── series.py             # seri olasılığı + değerlendirmesi
│   ├── predict.py            # adım 4: inference
│   └── symmetry.py           # takım sırasından bağımsızlık (train ve predict ortak)
├── api/
│   └── main.py                # FastAPI servisi
├── web/
│   └── index.html             # / adresinde sunulan tek sayfalık arayüz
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
# 1. Ham CSV'leri temizle -> data/processed/{maps_clean,matches_summary,match_veto}.parquet
python -m src.eda_cleaning --raw-dir data/raw --output-dir data/processed

# 2. Feature engineering -> data/processed/features_engineered.parquet
python -m src.pipeline --processed-dir data/processed --output-dir data/processed

# 3. Eğit + kalibre et + ayarla -> models/champion_model.pkl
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

## API'yi Çalıştırma

```bash
uvicorn api.main:app --reload --port 8000
```

Web arayüzü: `http://localhost:8000/`, interaktif dokümantasyon: `http://localhost:8000/docs`.

| Endpoint | Açıklama |
|---|---|
| `GET /` | Web arayüzü (`web/index.html`) |
| `GET /health` | Servis sağlık kontrolü |
| `GET /api/v1/teams` | Verinin son 120 gününde maça çıkmış takımlar (tahmin yine verideki her takım için yapılabilir) |
| `GET /api/v1/maps` | Aktif harita havuzu (son 60 günde oynanan haritalar) |
| `GET /api/v1/model` | Model adı, veri aralığı ve görülmemiş test metrikleri |
| `POST /api/v1/predict` | Tek harita tahmini üretir; yapılandırılmışsa Supabase'e loglar |
| `POST /api/v1/predict-series` | Muhtemel haritalar (ya da verdiğin `maps`: pick'ler, en sonda decider), her haritanın galibiyet olasılığı, seri olasılığı ve skor dağılımı |

Supabase yapılandırılmamışsa API sorunsuz şekilde çalışmaya devam eder —
tahminler yine döner, sadece loglanmaz (`logged_to_db: false`). Bilinmeyen takım
ve tier değerleri `400` ile reddedilir (CLI, görülmemiş takımlar için soğuk başlangıç
tahminine hâlâ izin veriyor).

## Yayınlama

`Dockerfile` sadece servis için gereken imajı kurar: champion modeli, veto modelini ve
predictor'ın okuduğu iki parquet dosyasını (`maps_clean`, `matches_summary`) kopyalar. Açılış,
snapshot tabloları kurulurken ~30 sn sürer; bellek kullanımı ~300 MB.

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
  --include "data/processed/maps_clean.parquet" --include "data/processed/matches_summary.parquet"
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
  bunlar ancak etkileşim üzerinden etkili olabilirdi). Harita ise haritaya özel Elo,
  galibiyet oranı ve deneyim üzerinden etkisini koruyor.
- **Veto modeli hangi haritaların muhtemel olduğunu biliyor, kesin dizilimi değil.** En
  olası 3 haritası yaklaşık 6 maçta 1 birlikte geliyor. Bu rastgeleden 5 kat sık, ve
  modelin verdiği olasılık gerçekleşme sıklığıyla örtüşüyor. Tek tek haritalar daha
  kolay: modelin en olası haritası yaklaşık 3 maçta 2 dizilimde.
  - **Basit kural:** Her harita için iki takımın 90 günlük oynama payını toplamak,
    oynanan haritaları bulmakta neredeyse aynı iyi. Model 1 puan önde ve %95 güven
    aralığı 0'ı içeriyor.
  - **Bo1:** Sadece 99 / 123 maç var. Kalan harita olasılıkları validation'da fazla
    iddialı çıktı (%32 dedi, %19 gerçekleşti), testte ise tuttu (%30 / %29).
- **Hangi haritaların geldiği seriyi kimin alacağını pek değiştirmiyor.** 7 haritaya eşit
  ağırlık vermek, seri kazananını veto modelinin ağırlıkları kadar iyi tahmin ediyor
  (testte biraz daha iyi). Gerçekte oynanan haritaları bilmek bile işe yaramıyor. Sebebi,
  bir takımın galibiyet olasılığının haritadan haritaya az değişmesi: gerçek haritalar
  onu medyan 0,7 puan oynatıyor.
- **Haritalar birbirinden bağımsız değil.** Seri olasılığı haritaları bağımsız sayıyor.
  Model 3 haritalık Bo3 serilerini gerçekte olduğundan 3–4 puan fazla tahmin ediyor; yani
  2-0'lar, bağımsız haritaların gerektirdiğinden daha sık.
- **Tahmin edilmeyenler: harita sırası ve kimin neyi seçtiği.** Vetoya hangi takımın
  başladığı veride yok, bu yüzden bir pick'in 1. mi 2. map mi olduğu yazı-tura. Bir
  haritayı hangi takımın seçtiği de ayırt edilemiyor. "Takımlar kendi güçlü haritasını
  seçer" ile "takımlar rakibinkini engellemek için seçer" oynanan haritalara tam olarak
  aynı derecede uyuyor, çünkü olabilirlik simetrik. Model ilk yorumu kural olarak
  alıyor. İlk eğitim, pick'lerin ters olduğu daha kötü bir yerel optimumda takılmıştı;
  birkaç farklı başlangıç noktasından eğitmek bunu düzeltti.
- **Harita satırları eksik 963 Bo3 maçı** veto modelinden çıkarıldı (harita modeli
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
`maps_clean.parquet`, `matches_summary.parquet`, `features_engineered.parquet` ve
`match_veto.parquet` (temizlenmiş, maç ve harita düzeyinde yeniden düzenlenmiş). Lisansın "aynı lisansla
paylaş" şartı gereği bu dosyalar da CC BY-SA 4.0 ile paylaşılıyor.

## Lisans

Bu proje eğitim/portföy amaçlıdır.
