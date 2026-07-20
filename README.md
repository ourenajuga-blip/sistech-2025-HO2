# chicago-crimes-risk-score - Hands-On 2: Prediction Engine dan Continual Learning

Melanjutkan langsung dari `features_labels.csv` hasil Hands-On 1 (fitur ruang-waktu + label
`risk_score`), fokus Hands-On 2 ini adalah membangun mesin prediksinya: model regresi yang
memetakan fitur jadi Risk Score, sekaligus mampu diperbarui seiring datangnya data baru
(continual learning).

## 🧩 Revisi Kecil di Dataset HO1

Dataset `features_labels.csv` versi awal mengagregasi semua kejadian per (sel, hari, jam)
tanpa menyimpan tanggal aslinya, sehingga tidak bisa disimulasikan sebagai "data yang datang
bertahap" secara kronologis. Sebelum HO2 dimulai, pipeline HO1 direvisi supaya groupby-nya
ikut menyertakan `time_bucket` (per bulan) di samping `cell_id`, `dow`, `hour`. Dengan begitu
tiap baris tetap mewakili satu (sel × jam × hari) tapi untuk satu bulan tertentu, bukan
teragregasi sepanjang seluruh horizon data.

## 🛠 Tools yang Digunakan

- `pandas`, `numpy` untuk agregasi & transformasi fitur
- `scikit-learn` (`LinearRegression`, `RandomForestRegressor`, `GradientBoostingRegressor`,
  `RandomizedSearchCV`) untuk modeling
- `scipy.stats` (`ks_2samp`, `shapiro`) untuk drift detection & analisis residual
- `matplotlib`, `seaborn` untuk visualisasi

## 🔁 Tahapan

1. Load & Persiapan Data. Bulan dengan volume data jauh di bawah rata-rata (indikasi bulan
   belum penuh/data-collection terpotong) dibuang dari simulasi. Ditambahkan `month_index`
   (penomoran bulan berurutan dari 0) sebagai fitur numerik untuk menangkap tren jangka
   panjang.
2. Baseline Non-ML. Rata-rata historis per `(Community Area, hour)`, dengan fallback ke
   global mean untuk kombinasi yang tidak pernah muncul di data training.
3. Feature Vector Assembly. `lat_r`, `lon_r` mentah + frequency encoding `cell_id`
   (dihitung dari data training saja) + `month_index` + encoding cyclical jam/hari +
   `crime_count`, dirakit lewat satu fungsi (`assemble_features`) agar representasi training
   dan serving selalu identik.
4. Model Training. Linear Regression -> Random Forest -> Gradient Boosting (di-tuning lewat
   `RandomizedSearchCV`), dibandingkan langsung terhadap baseline.
5. Model Evaluation. Metrik global (MAE/RMSE/R²), breakdown per Community Area, feature
   importance, dan analisis residual mendalam untuk Linear Regression.
6. Continual Learning Simulation. 12 bulan pertama (2024) dipakai sebagai training awal
   ("champion v0"), bulan-bulan berikutnya disimulasikan datang satu per satu secara
   kronologis (bukan random shuffle atau drift buatan).
7. Drift Detection. KS-test pada distribusi `risk_score` (label), dibandingkan terhadap
   data training model yang sedang aktif, dengan threshold berbasis magnitude (`D > 0.1`).
8. Checkpoint Retraining & Versioning. Retrain challenger dengan expanding window (semua
   histori s.d. batch saat ini), promosi model berbasis margin (challenger harus lebih baik
   ≥5% dari champion), dicatat ke `model_registry.json`.

## 📌 Kesimpulan Evaluasi: Baseline vs Model

| Model | MAE | RMSE | R² |
|---|---|---|---|
| Baseline: Global Mean | 6.180 | 7.616 | 0.000 |
| Baseline: Community Area × Hour | 5.885 | 7.321 | 0.076 |
| Linear Regression | 4.674 | 5.724 | 0.435 |
| Random Forest | 4.408 | 5.429 | 0.492 |
| Gradient Boosting (tuned) | 4.481 | 5.492 | 0.480 |

Ketiga model ML mengalahkan kedua baseline dengan jelas, jadi kompleksitas tambahan model
memang memberi nilai tambah, bukan sekadar rata-rata historis. Random Forest tampil paling
baik (dipilih tuning ringan lewat parameter default yang sudah disesuaikan), sedikit di atas
Gradient Boosting yang sudah di-tuning; selisihnya cukup kecil sehingga keduanya sebenarnya
sama-sama valid dipakai produksi. Random Forest dipilih untuk continual learning murni
berdasarkan hasil ini, bukan karena paling populer.

Feature importance (Random Forest): `crime_count` (0.403) dan `month_index` (0.338)
mendominasi jauh di atas fitur lain. Ini mengindikasikan model banyak "mengandalkan" sinyal
volume kejadian dan tren waktu, bukan cuma pola spasial murni.

Evaluasi per Community Area menunjukkan variasi MAE antar area (rentang ~3.6 sampai ~5.7);
area dengan MAE tertinggi umumnya juga punya jumlah sampel test yang lebih sedikit, jadi model
masih terbantu volume data, bukan gagal total di area tersebut.

Analisis residual Linear Regression: rata-rata residual mendekati nol (0.029, relatif
tidak bias), korelasi |residual| terhadap fitted value sangat kecil (0.021, indikasi
heteroskedastisitas global lemah), tapi residual rata-rata per jam menunjukkan pola
sistematis yang jelas (model overestimate di jam 6-9 pagi, underestimate di dini hari dan
sore). Ini bukti konkret bahwa hubungan jam terhadap Risk Score tidak sepenuhnya linear meski
sudah di-encode cyclical, dan menjadi alasan langsung kenapa Random Forest unggul.

## 📌 Narasi Continual Learning

Tren yang memicu semuanya: sebelum masuk modeling, ditemukan bahwa rata-rata `risk_score`
naik hampir linear dan konsisten dari waktu ke waktu (~22 di bulan pertama data, terus naik
tiap bulan berikutnya), sementara total `crime_count` per bulan relatif flat. Ini
mengindikasikan kenaikan Risk Score kemungkinan besar bukan murni karena kejahatan makin
parah, melainkan artefak dari cara temporal decay dihitung di HO1 (`REFERENCE_DATE` diambil
sebagai tanggal maksimum di seluruh dataset, bersifat fixed/global). Kejadian yang lebih tua
otomatis mendapat bobot recency lebih kecil dibanding kejadian baru, terlepas dari apakah
areanya benar-benar makin berbahaya. Temuan ini mengarahkan hampir semua keputusan desain
continual learning di bawah.

Perjalanan model (12 bulan simulasi, drift selalu terdeteksi karena tren di atas):

| Batch | Drift (D) | Champion MAE | Challenger MAE | Perbaikan | Keputusan |
|---|---|---|---|---|---|
| 2025-01 | 0.312 | 4.576 | 4.576 | 0.0% | Ditolak (champion v0 tetap) |
| 2025-02 | 0.357 | 4.706 | 4.640 | 1.4% | Ditolak |
| 2025-03 | 0.404 | 4.981 | 4.686 | 5.9% | Promosi -> v3 |
| 2025-04 | 0.418 | 4.984 | 4.708 | 5.5% | Promosi -> v4 |
| 2025-05 | 0.444 | 4.903 | 4.684 | 4.5% | Ditolak |
| 2025-06 | 0.491 | 5.346 | 4.720 | 11.7% | Promosi -> v6 |
| 2025-07 | 0.493 | 4.791 | 4.599 | 4.0% | Ditolak |
| 2025-08 | 0.538 | 5.167 | 4.680 | 9.4% | Promosi -> v8 |
| 2025-09 | 0.532 | 4.879 | 4.676 | 4.2% | Ditolak |
| 2025-10 | 0.574 | 5.107 | 4.618 | 9.6% | Promosi -> v10 |
| 2025-11 | 0.570 | 4.894 | 4.759 | 2.8% | Ditolak |
| 2025-12 | 0.610 | 5.130 | 4.713 | 8.1% | Promosi -> v12 (final) |

Total: 6 versi dipromosikan, 6 challenger ditolak dari 12 batch. Champion akhir: v12.

Drift pada `risk_score` terdeteksi di semua batch, sesuai dugaan dari tren yang ditemukan di
atas. Yang justru menunjukkan mekanismenya bekerja adalah tahap promosi: separuh retrain
menunjukkan perbaikan cukup besar (di atas 5%) dan dipromosikan, separuh lainnya gagal capai
margin dan ditolak. Jadi model production tidak sekadar diganti tiap ada data baru, tapi hanya
kalau perbaikannya benar-benar terbukti.

## Limitasi dan Catatan Desain

### 1. Drift Detection Selalu Trigger karena Interaksi Expanding Window

Referensi drift dibandingkan ke data training champion yang sedang aktif ("sliding" terhadap
model, bukan window waktu tetap), tapi karena data training itu sendiri dipilih expanding
window (terus menyerap semua histori), referensinya tetap didominasi data lama dan makin
lama makin jauh dari batch terbaru. Akibatnya threshold `D > 0.1` praktis selalu terlampaui di
setiap batch, sama seperti kalau referensinya dibuat fixed dari awal. Ini bukan kesalahan
implementasi, tapi keterbatasan desain yang perlu diakui: kalau drift detection-nya ingin
benar-benar "menyaring" (kadang trigger, kadang tidak), referensinya perlu dibuat sliding
window pendek (misal cuma bulan sebelumnya) yang dipisahkan dari window training model, yang
boleh tetap expanding.

### 2. Pengecualian Bulan Partial Bersifat Hardcode, Bukan Dinamis

Bulan yang datanya belum penuh (jauh di bawah rata-rata bulan lain) dikeluarkan dari simulasi
berdasarkan pengecekan manual sekali di awal, bukan pengecekan otomatis berbasis ambang jumlah
baris. Karena sumber data ini sifatnya berkelanjutan (terus bertambah setiap kali diunduh
ulang), titik potong "bulan terakhir yang penuh" bisa bergeser antar-sesi eksekusi notebook.
Konsekuensinya, pada salah satu eksekusi notebook ini, bulan terakhir simulasi (2025-12) ternyata
tetap ikut sebagai batch penuh padahal jumlah barisnya jauh di bawah rata-rata bulan lain
(~4.950 baris, dibanding rata-rata ~17.000 baris/bulan), dan batch inilah yang memicu promosi
model final (v12). Keputusan promosi di batch terakhir ini sebaiknya dibaca dengan hati-hati,
karena dievaluasi pada sampel yang jauh lebih kecil dan berpotensi kurang representatif
dibanding batch-batch lain. Perbaikan ke depan: deteksi bulan partial sebaiknya otomatis
(misal berdasarkan jumlah baris relatif terhadap rata-rata), bukan pengecekan manual satu kali
di awal.

### 3. Retrain Data Expanding vs Skala Label yang Terus Bergeser

Data training challenger dipilih expanding window (semua histori s.d. batch saat ini) supaya
modelnya "lebih banyak belajar", tapi karena `risk_score` sendiri terus bergeser skalanya dari
waktu ke waktu (lihat Kesimpulan Continual Learning di atas), memasukkan data yang sangat lama
berisiko membebani model dengan pola skala yang sudah tidak relevan. Model tetap terbukti
membaik di banyak batch (6 dari 12 retrain dipromosikan), jadi trade-off ini belum terbukti
merugikan secara nyata di data ini, tapi tetap perlu diwaspadai kalau simulasi diperpanjang
lebih jauh.

### 4. Random Forest vs Gradient Boosting: Selisih Tipis

Random Forest dipilih untuk produksi berdasarkan MAE terbaik, tapi selisihnya dengan Gradient
Boosting yang sudah di-tuning cukup kecil (MAE 4.408 vs 4.481). Keputusan ini valid berdasarkan
hasil di data ini, tapi bukan berarti Gradient Boosting kalah secara fundamental. Dengan
tuning yang lebih ekstensif (search space lebih luas, lebih banyak iterasi), hasilnya berpotensi
berbeda.

## Refleksi Singkat

### Kendala 1: Dataset HO1 awalnya tidak menyimpan info kronologis

Versi pertama `features_labels.csv` mengagregasi seluruh histori jadi satu baris per (sel,
hari, jam), jadi tidak bisa disimulasikan sebagai data yang datang bertahap. Diatasi dengan
merevisi groupby HO1 supaya menyertakan bucket bulanan (`time_bucket`).

### Kendala 2: Tren risk_score yang ekstrem

Rata-rata `risk_score` naik hampir linear dari waktu ke waktu, kemungkinan besar artefak
reference date global di temporal decay HO1, bukan kejahatan yang makin parah. Ini yang
akhirnya menentukan drift dimonitor di label (bukan fitur input) dan threshold-nya berbasis
magnitude (KS D-statistic), bukan p-value, karena data besar bikin p-value nyaris selalu
signifikan.

### Kendala 3: Drift selalu trigger

Sempat dikira mekanisme deteksinya gagal karena drift terdeteksi di semua batch. Ternyata yang
membedakan keputusan bukan tahap deteksi drift, tapi tahap promosi (margin-based) - jadi
mekanismenya tetap bermakna, cuma perannya beda dari yang awalnya dibayangkan.

### Kendala 4: Bulan partial lolos dari pengecualian

Pengecualian bulan partial di kode bersifat hardcode, sementara sumber data terus bertambah
tiap diunduh ulang. Akibatnya bulan terakhir simulasi (2025-12, hanya ~4.950 baris) tetap ikut
sebagai batch penuh dan memicu promosi model final. Didokumentasikan apa adanya, bukan
disembunyikan (detail di Limitasi poin 2).
