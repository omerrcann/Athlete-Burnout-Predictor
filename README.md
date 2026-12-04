# Athlete-Burnout-Predictor 🏃‍♂️⚡

Koşucuların nabız, hız ve rakım verilerine bakarak **önümüzdeki 2 dakika içinde yorgunluk başlayıp başlamayacağını** tahmin etmeye çalışan bir veri bilimi projesi. Veri, Endomondo antrenman kayıtlarından (FitRec veri seti) geliyor.

---

## 1. Problem tanımı

**Soru:** *t anında sporcu henüz yorgun değilken, (t, t + 2 dk] içinde yorgunluk başlayacak mı?*

**Yorgunluk durumu** (ilk 10 dakikalık ısınmadan sonra):
- son 60 sn'lik ortalama nabız ≥ o ana kadarki en yüksek nabzın %85'i **ve**
- son 60 sn'lik ortalama hız < o ana kadarki medyan hızın %80'i.

Referanslar ("o ana kadarki max/medyan") da yalnızca geçmişe bakıyor.

**Özellikler (yalnızca t ve öncesi):**

| Özellik | Açıklama |
| :--- | :--- |
| `hr_60`, `hr_180`, `speed_60`, `speed_180` | Geriye dönük 60 / 180 sn ortalamaları |
| `hr_slope_120`, `speed_slope_120` | Son 2 dakikadaki değişim |
| `hr_std_120`, `speed_std_120` | Son 2 dakikadaki dalgalanma |
| `alt_change_120` | Son 2 dakikadaki rakım değişimi (yokuş etkisi) |
| `hr_rel_max`, `speed_rel_median` | Şu anki değerin o ana kadarki referansa oranı |
| `cardiac_drift` | Nabız/hız oranının ısınma dönemine göre değişimi (aynı hız için nabız artıyor mu?) |
| `elapsed_min` | Antrenmanın kaçıncı dakikası |

**Veri hazırlığı:**
- Sadece **koşu** antrenmanları (bisiklette yokuş ve ışıkta durma "yavaşlama" sinyalini bozuyor).
- Sensör hataları temizlendi: 40–220 bpm dışındaki nabız ve 30 km/s üstündeki koşu hızı (GPS sıçraması).
- Kayan pencereler ölçüm sayısıyla değil gerçek zamanla (saniye) tanımlandı, çünkü ölçümler düzenli aralıklarla gelmiyor (ortalama ~6 sn).
- Sonuç: **231 antrenman, 13 sporcu, 83.513 satır**. Pozitif oranı **%1.74**.

**Doğrulama:**
- `GroupKFold` **antrenman bazında**: Aynı antrenmanın satırları hem train'de hem test'te olamaz.
- `GroupKFold` **sporcu bazında**: Model hiç görmediği sporcularda test ediliyor. Bu, daha zor ve daha gerçekçi senaryo.
- Metrik: **PR-AUC** (average precision). Dengesiz sınıflarda accuracy'den çok daha anlamlı. Rastgele bir modelin PR-AUC'si pozitif oranına (~0.017) eşittir.

**Sızıntı testi:** `tests/test_features.py`, t anından sonraki tüm veriyi değiştirip t anındaki özelliklerin **aynı kaldığını** kontrol ediyor.

---

## 2. Sonuçlar

**GroupKFold (antrenman bazında, 5 kat):**

| Model | PR-AUC | Katlar arası std | ROC-AUC |
| :--- | ---: | ---: | ---: |
| Rastgele (pozitif oranı) | 0.017 | – | 0.50 |
| Kural: sadece anlık hız oranı | 0.072 | 0.024 | 0.64 |
| Logistic Regression | 0.092 | 0.042 | 0.75 |
| HistGradientBoosting | 0.129 | 0.093 | 0.75 |
| **Random Forest** | **0.169** | 0.107 | **0.81** |

**GroupKFold (sporcu bazında, görülmemiş sporcular):**

| Model | PR-AUC | Katlar arası std | ROC-AUC |
| :--- | ---: | ---: | ---: |
| Kural: sadece anlık hız oranı | 0.072 | 0.070 | 0.64 |
| Logistic Regression | 0.072 | 0.147 | 0.75 |
| HistGradientBoosting | 0.037 | 0.031 | 0.58 |
| Random Forest | 0.087 | 0.049 | 0.67 |

![PR eğrisi](reports/pr_curve_workout.png)
![Özellik önemi](reports/feature_importance.png)

### Yorum

- **Sinyal var ama zayıf.** En iyi model, görülmemiş antrenmanlarda rastgele tahmine göre ~10 kat daha yüksek PR-AUC alıyor ve basit kuraldan açıkça daha iyi.
- **Yeni sporculara genelleme zor.** Sporcu bazında bölünce performans belirgin şekilde düşüyor ve basit kurala yaklaşıyor. 13 sporcu, kişiler arası farkları öğrenmek için az. Pratikte model her sporcu için kendi geçmiş verisiyle kalibre edilmeli.
- **Uyarı sistemi olarak:** Alarmların yarısının doğru olmasını istersek (precision = 0.50), yorgunluk başlangıçlarının sadece ~%8'ini yakalayabiliyoruz. Bu haliyle bir ürüne konacak seviyede değil.
- **Hangi özellikler önemli?** En büyük katkı son 2 dakikadaki **hız dalgalanmasından** (`speed_std_120`) ve **antrenman süresinden** geliyor. Düzensiz tempo, yaklaşan bir yavaşlamanın habercisi gibi görünüyor.
- **Sınırlılık:** "Yorgunluk" burada fizyolojik bir ölçüm değil, nabız ve hıza dayalı bir *tanım*. Tempo antrenmanındaki planlı yavaşlamalar ve trafik ışıkları da bu tanıma girebilir.

---

## 3. Çalıştırma

```bash
pip install -r requirements.txt

# 1) Veri: Endomondo veri setinden endomondoHR_proper.json dosyasını data/raw/ altına koyun
python src/database_setup.py      # SQLite şemasını oluşturur
python src/data_ingestion.py      # JSON'u satır satır okuyup SQLite'a yazar (ilk 1000 antrenman)

# 2) Model değerlendirmesi: sonuçlar reports/ klasörüne yazılır
python -m src.train

# 3) Testler (veritabanı gerektirmez)
pytest -q
```

## 📁 Proje Yapısı

```text
Athlete-Burnout-Predictor/
├── data/                  # (git'e dahil değil) ham JSON ve SQLite veritabanı
├── notebooks/
│   └── 01_EDA_and_Feature_Engineering.ipynb   # keşifsel analiz ve modelleme kurgusu
├── reports/               # metrics.json ve grafikler (src.train çıktısı)
├── src/
│   ├── database_setup.py  # SQLite şeması
│   ├── data_ingestion.py  # ETL: JSON -> SQLite (streaming)
│   ├── features.py        # sızıntısız özellikler ve etiket
│   └── train.py           # gruplu çapraz doğrulama, baseline'lar, raporlar
└── tests/
    └── test_features.py   # sızıntı ve etiket testleri
```

## 💻 Kullanılan Teknolojiler

Python, SQLite, Pandas, NumPy, Scikit-learn, Matplotlib, Seaborn, pytest

