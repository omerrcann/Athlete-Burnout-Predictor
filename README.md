# Athlete-Burnout-Predictor 🏃‍♂️⚡

Bu proje, sporcuların antrenman esnasındaki biyometrik (kalp ritmi) ve performans (hız) verilerini analiz ederek, fiziksel tükenme (**burnout**) anlarını sınıflandırmayı amaçlayan bir veri bilimi çalışmasıdır. Proje, ham telemetri verilerinin işlenmesi, anlamlı özelliklerin türetilmesi ve makine öğrenmesi modelleriyle analiz edilmesi süreçlerini kapsar.

---

## 🛠 Teknik Mimari ve İş Akışı

Sistem, modüler bir yapıda üç ana katmandan oluşmaktadır:

### 1. Veri Yönetimi ve ETL
* **Büyük Veri İşleme:** Yüksek hacimli ham telemetri verileri, bellek optimizasyonu için "streaming" yöntemiyle satır satır okunmuştur.
* **Veritabanı Entegrasyonu:** Veriler, ilişkisel bir yapıya dönüştürülerek **SQLite** veritabanına aktarılmıştır.

### 2. Özellik Mühendisliği (Feature Engineering)
* **Zaman Serisi Analizi:** Ham veriler üzerinde 20 saniyelik **Kayan Ortalamalar (Rolling Mean)** hesaplanmıştır.
* **Trend Analizi:** Parazit verileri temizlemek ve sporcunun genel performans eğilimini yakalamak için **Eğim (Trend)** analizleri türetilmiştir.

### 3. Makine Öğrenmesi
* **Algoritma:** Model eğitiminde **Random Forest Classifier** kullanılmıştır.
* **Sınıflandırma Mantığı:** "Yüksek Kalp Ritmi / Düşük Hız" korelasyonu analiz edilerek tükenme bölgeleri saptanmıştır.

---

## 📊 Model Performans Analizi

Modelin başarısı, kullanıcı deneyimini korumak (yanlış alarm vermemek) amacıyla **Kesinlik (Precision)** odaklı optimize edilmiştir.

### Test Sonuçları ve Metrikler
| Metrik | Değer | Açıklama |
| :--- | :--- | :--- |
| **Doğruluk (Accuracy)** | **%99.15** | Genel tahmin başarısı. |
| **Kesinlik (Precision)** | **1.00** | Modelin "tükenme" dediği anların doğruluğu. |
| **Duyarlılık (Recall)** | **0.54** | Gerçek tükenme anlarının yakalanma oranı. |

**Hata Matrisi Özeti:**
* **True Negative (1963):** Normal tempo başarıyla tespit edildi.
* **True Positive (20):** Kritik tükenme anları tam isabetle yakalandı.
* **False Positive (0):** Model **sıfır yanlış alarm** ile çalışarak tam güvenilirlik sağladı.
* **False Negative (17):** Sınırda kalan bazı tükenme anları kaçırıldı (muhafazakar tahmin stratejisi).

---

## 💻 Kullanılan Teknolojiler

* **Dil:** Python 3.x
* **Veritabanı:** SQLite3
* **Kütüphaneler:** Pandas, NumPy, Scikit-learn, Matplotlib, Seaborn
* **IDE:** PyCharm

---

## 📁 Proje Yapısı

```text
Athlete-Burnout-Predictor/
├── data/
│   ├── raw/          # Ham veriler (JSON)
│   └── processed/    # SQLite veritabanı
├── notebooks/        # Analiz ve Modelleme (Jupyter)
├── src/
│   ├── database_setup.py  # DB kurulumu
│   └── data_ingestion.py  # Veri işleme
├── .gitignore        # Gizli dosyalar
└── requirements.txt  # Bağımlılıklar