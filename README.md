# StatML Studio

Aplikasi web interaktif untuk analisis **Supervised Learning** (Klasifikasi dan Regresi) serta **Unsupervised Learning** (Baseline dan Advanced Clustering) berbasis **Python Streamlit**. Proyek ini dikembangkan untuk memenuhi tugas *Project-Based Learning: Machine Learning Model Deployment* pada mata kuliah Pembelajaran Mesin Statistika, Program Sarjana Statistika, FMIPA Universitas Negeri Yogyakarta (UNY).

## Tautan Pengumpulan

- **URL Aplikasi Ter-deploy**: https://maksumsindet.github.io/proyek-statmul/
- **URL Repository GitHub**: https://github.com/maksumsindet/proyek-statmul

## Anggota Kelompok (Tim E)

Daftar anggota diurutkan menaik berdasarkan NIM:

| NIM | Nama Anggota | Pembagian Tugas |
| :--- | :--- | :--- |
| `24031030001` | Muhammad Dahron Mustofa Maksum | Arsitektur Aplikasi, Modul Fuzzy C-Means, Pipeline Unsupervised, dan Integrasi Deployment |
| `24031030002` | Chitra Rumaisha Ulfa | Modul Graph-Based Louvain Clustering, Validasi Dataset, dan Dokumentasi Pengguna |
| `24031030009` | Muhammad Ridlolloh | Modul Supervised Learning Klasifikasi dan Pipeline Preprocessing Data |
| `24031030028` | Jesica Meilia Mutiara Anjani | Modul Gaussian Mixture Model (GMM - EM) dan Visualisasi Evaluasi Model |
| `24031030029` | Sakti Mahamboro | Modul Supervised Learning Regresi, Ekspor Hasil CSV, dan Pengujian Dataset |

## Fitur Utama Aplikasi

1. **Beranda (`01 Beranda`)**: Menampilkan deskripsi singkat aplikasi, alur kerja analisis, spesifikasi batasan sistem, daftar metode yang didukung, identitas anggota kelompok Tim E, serta tombol navigasi cepat ke seluruh modul.
2. **Unggah Data (`02 Unggah Data`)**: Mendukung unggah dataset berformat `.csv` (deteksi otomatis pemisah koma atau titik koma) maupun pemuatan dataset contoh bawaan. Menampilkan jumlah observasi, jumlah variabel, komposisi tipe variabel, ringkasan *missing values*, dan statistik deskriptif.
3. **Supervised Learning (`03 Supervised Learning`)**: Pemilihan variabel target dan fitur, deteksi rekomendasi tugas (Klasifikasi atau Regresi), pemilihan algoritma melalui dropdown, pengaturan parameter dasar algoritma, proporsi data latih dan data uji, penanganan *missing value*, standardisasi fitur, metrik evaluasi, grafik interaktif, serta tabel prediksi.
4. **Unsupervised Learning (`04 Unsupervised Learning`)**: Pemilihan fitur numerik, pemilihan algoritma clustering (Baseline dan Advanced Clustering), pengaturan parameter dasar, scaling fitur, metrik evaluasi internal (Silhouette Score, Davies-Bouldin Index, Calinski-Harabasz Index) serta metrik khusus algoritma (PC/PE/XB pada FCM, AIC/BIC pada GMM, Modularity pada Louvain, jumlah noise pada DBSCAN), visualisasi proyeksi 2D, profil cluster, dan grafik diagnostik.
5. **Hasil dan Unduh (`05 Hasil dan Unduh`)**: Konsolidasi hasil model Supervised dan Unsupervised, riwayat perbandingan eksperimen dalam satu sesi, serta tombol unduh hasil prediksi, keanggotaan cluster, dan ringkasan evaluasi dalam format CSV.

## Algoritma yang Diimplementasikan

### Supervised Learning (Klasifikasi)
- Random Forest Classifier
- Decision Tree Classifier
- Support Vector Machine (SVC)
- AdaBoost Classifier
- Bagging Classifier
- Gradient Boosting Classifier
- Logistic Regression

### Supervised Learning (Regresi)
- Random Forest Regressor
- Decision Tree Regressor
- Support Vector Regression (SVR)
- Regresi Nonlinear (Polinomial / B-Spline)
- AdaBoost Regressor
- Bagging Regressor
- Gradient Boosting Regressor

### Unsupervised Learning (Baseline & Advanced Clustering)
- K-Means (Baseline)
- Agglomerative Clustering (Hierarchical)
- **Fuzzy C-Means / FCM (Advanced Clustering)**
- **Gaussian Mixture Model / GMM - EM (Advanced Clustering)**
- **DBSCAN (Advanced Clustering)**
- **Graph-Based Louvain Clustering (Advanced Clustering)**
- **Mean-Shift / Seeking Clustering (Advanced Clustering)**

## Dataset Contoh untuk Pengujian

Tiga berkas CSV tersedia pada folder `data/`:
1. `data/iris_klasifikasi_clustering.csv` (150 baris x 5 kolom): cocok untuk Klasifikasi multikelas (`Species`) maupun Clustering 4 fitur morfologi.
2. `data/kelulusan_mahasiswa_klasifikasi.csv` (200 baris x 5 kolom): cocok untuk Klasifikasi biner (`lulus`).
3. `data/diabetes_regresi.csv` (442 baris x 11 kolom): cocok untuk Regresi (`progression`) maupun Clustering fitur klinis.

## Batasan Teknis

- Format dataset: CSV (maksimal 5 MB)
- Jumlah observasi maksimal: 5.000 baris
- Jumlah variabel maksimal: 30 kolom
- Komputasi dijalankan sepenuhnya di CPU tanpa database, autentikasi, atau backend API terpisah

## Menjalankan Secara Lokal

Pastikan Python 3.11 atau lebih baru telah terpasang, lalu jalankan perintah berikut di terminal:

```bash
pip install -r requirements.txt
streamlit run app.py
```

Aplikasi akan terbuka pada peramban di `http://localhost:8501`.

## Deployment ke GitHub Pages

Aplikasi ini dilengkapi `index.html` berbasis `@stlite/browser` (Pyodide/WebAssembly) dan `.nojekyll` sehingga dapat dijalankan langsung di peramban melalui **GitHub Pages** tanpa server terpisah:

1. Buka tab **Settings** pada repository GitHub `maksumsindet/proyek-statmul`.
2. Pilih menu **Pages** di panel kiri.
3. Pada bagian **Build and deployment**, ubah **Source** menjadi **Deploy from a branch**.
4. Pilih branch `main` dan folder `/ (root)`, lalu klik **Save**.
5. Setelah proses selesai, aplikasi dapat diakses pada `https://maksumsindet.github.io/proyek-statmul/` (pemuatan awal mengunduh runtime Pyodide dan pustaka ML ke cache peramban).

Sebagai alternatif, aplikasi juga siap di-deploy ke [Streamlit Community Cloud](https://share.streamlit.io/) dengan memilih branch `main` dan file utama `app.py`.
