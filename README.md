# Klasifikasi Genre Musik Pop dan Jazz Menggunakan MFCC dan KNN

## Deskripsi
Proyek ini merupakan implementasi klasifikasi genre musik Pop dan Jazz menggunakan ekstraksi fitur Mel-Frequency Cepstral Coefficients (MFCC) dan algoritma K-Nearest Neighbors (KNN).
Dataset penelitian terdiri dari 100 lagu, yaitu 50 lagu Pop dan 50 lagu Jazz.

## Metode Penelitian
1. Pengumpulan dataset musik Pop dan Jazz.
2. Preprocessing audio menjadi mono dengan sample rate 22.050 Hz dan durasi 30 detik.
3. Ekstraksi 13 koefisien MFCC.
4. Perhitungan rata-rata setiap koefisien MFCC.
5. Standardisasi fitur menggunakan StandardScaler.
6. Klasifikasi menggunakan algoritma KNN.
7. Evaluasi menggunakan Repeated Stratified 5-Fold Cross Validation dan pembagian data training-testing 80:20.

## Hasil Pengujian
- Jumlah dataset: 100 lagu.
- Genre: Pop dan Jazz.
- Jumlah fitur MFCC: 13.
- Nilai K terbaik: 7.
- Rata-rata akurasi cross-validation: 68,50%.
- Akurasi data pengujian: 85%.

## Struktur Proyek
```text
klasifikasi-genre-musik-pop-jazz/
├── KNN/
│   ├── main.py
│   ├── uji_nilai_k.py
│   ├── prediksi_lagu.py
│   ├── model_knn.pkl
│   └── scaler_knn.pkl
├── preprocessing.py
├── ekstraksi_fitur.py
├── pengujian.py
├── fitur_mfcc.csv
├── README.md
├── requirements.txt
└── .gitignore
```

## Teknologi yang Digunakan
- Python
- Librosa
- NumPy
- Pandas
- SoundFile
- Scikit-learn

## Identitas Penulis
Muhammad Zacky Pratama  
NIM: 12450111390  
Program Studi Teknik Informatika  
Fakultas Sains dan Teknologi  
UIN Sultan Syarif Kasim Riau  
