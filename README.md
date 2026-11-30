# Klasifikasi Penyakit Paru-Paru Rontgen Dada Menggunakan GLCM (SVM, Random Forest), CNN, dan MobileNetV2

**Anggota Kelompok 9 :**
- `535250080` Calvin Emanuel Suhendra
- `535250084` Gading Sihol Yobel Simanjuntak
- `535250089` Marcello Kwandinata

---

## Deskripsi Proyek

Proyek ini mengimplementasikan sistem klasifikasi citra rontgen dada (*chest X-ray*) untuk mengidentifikasi penyakit paru-paru dengan membandingkan pendekatan **Machine Learning konvensional berbasis fitur tekstur Gray-Level Co-occurrence Matrix (GLCM)** dan pendekatan **Deep Learning**.

Sistem mengevaluasi dan membandingkan empat algoritma klasifikasi:
- **Support Vector Machine (SVM)** menggunakan 72 fitur tekstur GLCM.
- **Random Forest** menggunakan 72 fitur tekstur GLCM.
- **Convolutional Neural Network (CNN)** yang dilatih dari awal (*from scratch*) menggunakan citra *grayscale*.
- **MobileNetV2** menggunakan *pretrained feature embeddings* (ImageNet).

Selain pelatihan dan evaluasi model, proyek ini juga menyediakan aplikasi web interaktif berbasis **Streamlit** yang dilengkapi validasi citra rontgen dada (pemeriksaan warna/saturasi serta deteksi anomali tekstur *Out-of-Distribution* menggunakan *Isolation Forest*) sebelum menampilkan prediksi kelas dan probabilitasnya.

> **Disclaimer:** Aplikasi dan model dalam proyek ini dibuat semata-mata untuk keperluan pembelajaran (Tugas UAS) dan **bukan** merupakan alat diagnosis medis. Hasil prediksi tidak boleh dijadikan dasar keputusan klinis.

---

## Dataset

Dataset yang digunakan berasal dari Kaggle dan telah disiapkan dalam bentuk arsip ZIP pada Google Drive:
- **Dataset Asli:** [Lungs Disease Dataset (4 Types) – Kaggle](https://www.kaggle.com/datasets/omkarmanohardalvi/lungs-disease-dataset-4-types)
- **Unduh Dataset ZIP:** [Google Drive – Dataset ZIP](https://drive.google.com/file/d/1TdmmNz6uEzUGfNAeYNimzgMoyYP1F87z/view?usp=sharing)

Total data yang digunakan pada eksperimen ini adalah **1.500 citra** rontgen dada yang terdistribusi seimbang ke dalam **5 kelas** (masing-masing maksimal 300 citra per kelas):

| No. | Kelas | Jumlah Citra |
| :---: | :--- | :---: |
| 1 | `Bacterial Pneumonia` | 300 |
| 2 | `Corona Virus Disease` | 300 |
| 3 | `Normal` | 300 |
| 4 | `Tuberculosis` | 300 |
| 5 | `Viral Pneumonia` | 300 |
| **Total** | | **1.500** |

---

## Struktur Proyek

```text
UAS/
│
├── Hasil_Komputasi/
│   ├── classification_report.csv
│   ├── cm_cnn_dari_nol.csv
│   ├── cm_mobilenetv2.csv
│   ├── cm_random_forest.csv
│   ├── cm_svm.csv
│   ├── confusion_matrix.csv
│   ├── cv_cnn_dari_nol.csv
│   ├── cv_mobilenetv2.csv
│   ├── cv_perbandingan_per_fold.csv
│   ├── cv_random_forest.csv
│   ├── cv_summary.csv
│   ├── cv_svm.csv
│   └── perbandingan_ml_vs_dl.csv
│
├── Output_Gambar/
│   ├── cm_cnn_dari_nol.png
│   ├── cm_mobilenetv2.png
│   ├── cm_random_forest.png
│   ├── cm_semua_algoritma.png
│   ├── cm_svm.png
│   └── perbandingan_ml_vs_dl.png
│
├── app.py
├── dl_utils.py
├── glcm_utils.py
├── model_glcm.joblib
└── train.py
```

---

## Metodologi

### 1. Prapemrosesan Citra & Pembagian Dataset
- Seluruh citra dikonversi menjadi *grayscale* dan diubah ukurannya (*resize*) menjadi **$128 \times 128$ piksel**.
- Dataset dibagi menjadi **70% data latih (1.050 citra)** dan **30% data uji (450 citra)** menggunakan `GroupShuffleSplit` (`random_state=42`) agar citra dari grup/jalur yang sama tidak bocor antar himpunan data.

### 2. Ekstraksi Fitur Tekstur – GLCM
- Nilai intensitas *grayscale* ($0\text{–}255$) dikuantisasi menjadi **32 tingkat keabuan** (*gray levels*).
- Matriks GLCM dibentuk menggunakan **3 jarak piksel** ($d \in \{1, 2, 3\}$) dan **4 sudut arah** ($\theta \in \{0^\circ, 45^\circ, 90^\circ, 135^\circ\}$), lalu dinormalisasi.
- Dihitung **6 properti statistik** (*Contrast, Dissimilarity, Homogeneity, Energy, Correlation,* dan *Angular Second Moment / ASM*), menghasilkan total **$6 \times 3 \times 4 = 72$ fitur tekstur** per citra.

### 3. Algoritma Klasifikasi
- **Support Vector Machine (SVM):** Menggunakan `StandardScaler` dan kernel *Radial Basis Function* (RBF) dengan $C = 10$ dan `gamma='scale'` pada 72 fitur GLCM.
- **Random Forest:** Menggunakan `StandardScaler` dan *ensemble* sebanyak `300` *decision trees* (`random_state=42`) pada 72 fitur GLCM.
- **CNN (dari nol):** Arsitektur 3 blok konvolusi (`Conv2D` dengan filter 32, 64, 128 dan kernel $3 \times 3$, `BatchNormalization`, `ReLU`, `MaxPooling2D`), diikuti `GlobalAveragePooling2D`, `Dropout(0.3)`, dan lapisan output `Softmax`. Dilatih selama 15 *epoch* (*batch size* 32, optimizer Adam `lr=0.001`) dengan augmentasi `RandomTranslation(0.05)` dan `RandomZoom(0.1)`.
- **MobileNetV2:** Menggunakan bobot *pretrained* ImageNet (`include_top=False`, `pooling='avg'`) dengan lapisan dasar dibekukan (*frozen*) untuk mengekstrak *embedding* 1.280 dimensi, lalu diteruskan ke *classification head* (`Dense(128, relu)` $\rightarrow$ `Dropout(0.3)` $\rightarrow$ `Softmax`) selama 30 *epoch* (*batch size* 32, optimizer Adam `lr=0.001`).

### 4. Evaluasi & Validasi Input Aplikasi Web
- Evaluasi performa dilakukan menggunakan **Stratified 5-Fold Cross Validation** pada data latih serta pengujian pada **data uji (30%)** dengan metrik *Accuracy, Macro Precision, Macro Recall, Macro F1-Score, Confusion Matrix,* serta waktu komputasi.
- Pada aplikasi web (`app.py`), gambar yang diunggah melewati 2 tahap penyaringan sebelum diprediksi:
  1. **Validasi Warna:** Memastikan citra bersifat *grayscale* / monokromatik (menolak foto berwarna biasa).
  2. **Deteksi Anomali Tekstur (*Out-of-Distribution*):** Menggunakan `IsolationForest` yang dilatih pada fitur GLCM data latih untuk menolak citra yang pola teksturnya tidak menyerupai rontgen dada.

---

## Ringkasan Hasil Evaluasi

| Algoritma | Pendekatan | Akurasi 5-Fold CV (%) | F1-Score CV (%) | Akurasi Data Uji (%) |
| :--- | :--- | :---: | :---: | :---: |
| **MobileNetV2** | Deep Learning (*Pretrained*) | **79,43%** | **78,90%** | **80,22%** |
| **SVM** | Machine Learning (GLCM) | 71,43% | 70,69% | 71,11% |
| **Random Forest** | Machine Learning (GLCM) | 66,29% | 65,45% | 65,56% |
| **CNN (dari nol)** | Deep Learning (*From Scratch*) | 26,29% | 16,61% | 41,78% |

---

## Instalasi dan Kebutuhan Sistem

Proyek ini menggunakan **Python** (disarankan Python 3.9–3.12). Library yang dibutuhkan meliputi:
- `numpy`
- `pandas`
- `pillow`
- `scikit-image`
- `scikit-learn`
- `joblib`
- `streamlit`
- `matplotlib`
- `openpyxl`
- `tensorflow` *(opsional, diperlukan jika ingin melatih model pembanding CNN dan MobileNetV2)*

Instal seluruh library yang diperlukan melalui terminal dengan perintah:
```bash
pip install numpy pandas pillow scikit-image scikit-learn joblib streamlit matplotlib openpyxl tensorflow
```

---

## Cara Menjalankan Proyek

### 1. Persiapan File
1. *Clone* atau unduh repositori ini ke komputer lokal.
2. Masuk ke direktori proyek (`UAS/`).
3. *(Opsional jika ingin melakukan pelatihan ulang)* Unduh file dataset ZIP dari tautan Google Drive di atas dan letakkan file `.zip` tersebut di dalam folder `UAS/`.

### 2. Melatih Model (`train.py`)
Jika Anda ingin menjalankan proses ekstraksi fitur GLCM, pelatihan model (SVM, Random Forest, CNN, MobileNetV2), 5-Fold Cross Validation, serta menghasilkan ulang file `model_glcm.joblib` dan laporan evaluasi, jalankan:
```bash
python train.py
```
*(Untuk mempercepat pelatihan tanpa komponen Deep Learning/TensorFlow, Anda dapat menambahkan flag `--no-dl`: `python train.py --no-dl`).*

### 3. Menjalankan Aplikasi Web UI/UX (`app.py`)
Jika file `model_glcm.joblib` sudah tersedia di folder proyek, langsung jalankan antarmuka web Streamlit dengan perintah:
```bash
python -m streamlit run app.py
```
Setelah perintah dijalankan, aplikasi web akan terbuka secara otomatis di browser (biasanya pada `http://localhost:8501`).

---

## Pengujian dengan Gambar Baru pada Aplikasi Web

1. Jalankan aplikasi web menggunakan `python -m streamlit run app.py`.
2. Pada panel kiri (**Upload rontgen**), unggah citra rontgen dada berformat `.jpg`, `.jpeg`, `.png`, `.bmp`, atau `.webp`.
3. Pilih algoritma prediksi pada *sidebar* (**SVM** atau **Random Forest**).
4. Klik tombol **Prediksi kelas** untuk melihat hasil klasifikasi teratas, grafik Top 5 probabilitas kelas, serta rincian nilai rata-rata properti fitur GLCM.

---

## Output yang Dihasilkan

Eksekusi `train.py` menghasilkan keluaran berikut:
- **Model Terlatih (`model_glcm.joblib`):** Bundel model SVM, Random Forest, detektor *out-of-distribution* (`IsolationForest`), dan ringkasan hasil *cross-validation*.
- **Laporan Evaluasi CSV (`Hasil_Komputasi/`):** `classification_report.csv`, `cv_summary.csv`, `cv_perbandingan_per_fold.csv`, `perbandingan_ml_vs_dl.csv`, serta tabel *confusion matrix* per algoritma.
- **Visualisasi Grafik (`Output_Gambar/`):** Grafik perbandingan akurasi (`perbandingan_ml_vs_dl.png`) dan gambar *confusion matrix* untuk setiap algoritma (`cm_semua_algoritma.png`, dll.).
- **Laporan Excel (`hasil_perbandingan.xlsx`):** Rekapitulasi hasil perbandingan metrik dan ringkasan eksperimen.

---

## Teknologi yang Digunakan

- **Python**
- **Streamlit** (Antarmuka Web Interaktif)
- **Scikit-image** (Ekstraksi Fitur Tekstur GLCM)
- **Scikit-learn** (SVM, Random Forest, Isolation Forest, Evaluasi & Cross-Validation)
- **TensorFlow / Keras** (CNN & MobileNetV2)
- **Pandas & NumPy** (Pengolahan Data)
- **Pillow (PIL)** (Prapemrosesan Citra)
- **Matplotlib & OpenPyXL** (Visualisasi Grafik & Ekspor Laporan)
- **Joblib** (Serialisasi Model)

---

## Referensi

- Omkar Manohar Dalvi, *Lungs Disease Dataset (4 Types)* – Kaggle.
- R. M. Haralick, K. Shanmugam, and I. Dinstein, *"Textural Features for Image Classification,"* IEEE Transactions on Systems, Man, and Cybernetics, 1973.
- M. Sandler, A. Howard, M. Zhu, A. Zhmoginov, and L. C. Chen, *"MobileNetV2: Inverted Residuals and Linear Bottlenecks,"* IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR), 2018.
