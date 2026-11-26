
from pathlib import Path
import librosa
import numpy as np
import pandas as pd

# ==========================================
# 1. KONFIGURASI
# ==========================================

DATASET_DIR = Path("Processed")
VERIFIKASI_DIR = Path("Verifikasi_MFCC")

SAMPLE_RATE = 22050
N_MFCC = 13
N_FFT = 2048
HOP_LENGTH = 512
N_MELS = 128

GENRE_LIST = ["Pop", "Jazz"]

KOLOM_MFCC = [
    f"MFCC_{i+1}" for i in range(N_MFCC)
]

VERIFIKASI_DIR.mkdir(parents=True, exist_ok=True)

HASIL = []
jumlah_berhasil = 0
jumlah_gagal = 0


# ==========================================
# 2. MEMBACA AUDIO HASIL PREPROCESSING
# ==========================================

for genre in GENRE_LIST:

    folder_genre = DATASET_DIR / genre

    if not folder_genre.exists():
        print(f"Folder {genre} tidak ditemukan!")
        continue

    daftar_lagu = sorted(folder_genre.glob("*.wav"))

    print(f"\n=== Ekstraksi MFCC: {genre} ===")
    print(f"Jumlah lagu ditemukan: {len(daftar_lagu)}")

    for lagu in daftar_lagu:

        try:
            # Membaca audio
            audio, sr = librosa.load(
                lagu,
                sr=SAMPLE_RATE,
                mono=True
            )

            # Menghitung MFCC
            mfcc = librosa.feature.mfcc(
                y=audio,
                sr=sr,
                n_mfcc=N_MFCC,
                n_fft=N_FFT,
                hop_length=HOP_LENGTH,
                n_mels=N_MELS
            )

            # Menyimpan MFCC setiap frame untuk pemeriksaan
            tabel_mfcc = pd.DataFrame(
                mfcc.T,
                columns=KOLOM_MFCC
            )

            nama_file = f"{genre}_{lagu.stem}_raw.csv"

            tabel_mfcc.to_csv(
                VERIFIKASI_DIR / nama_file,
                index=False
            )

            # Menghitung rata-rata 13 koefisien MFCC
            fitur_mean = np.mean(mfcc, axis=1)

            # Menyusun data satu lagu
            data = {
                KOLOM_MFCC[i]: fitur_mean[i]
                for i in range(N_MFCC)
            }

            data["Nama_Lagu"] = lagu.name
            data["Genre"] = genre

            HASIL.append(data)

            jumlah_berhasil += 1

            print(
                f"Berhasil: {lagu.name} | "
                f"Bentuk MFCC: {mfcc.shape}"
            )

        except Exception as error:
            print(f"Gagal: {lagu.name} | {error}")
            jumlah_gagal += 1


# ==========================================
# 3. MENYIMPAN DATASET FITUR
# ==========================================

KOLOM_HASIL = KOLOM_MFCC + ["Nama_Lagu", "Genre"]

df = pd.DataFrame(
    HASIL,
    columns=KOLOM_HASIL
)

df.to_csv(
    "fitur_mfcc.csv",
    index=False
)


# ==========================================
# 4. LAPORAN HASIL EKSTRAKSI
# ==========================================

print("\n================================")
print("       HASIL EKSTRAKSI MFCC")
print("================================")

print(f"Berhasil diekstraksi : {jumlah_berhasil}")
print(f"Gagal diekstraksi    : {jumlah_gagal}")
print(f"Jumlah fitur         : {N_MFCC}")
print(f"Jumlah kolom CSV     : {len(df.columns)}")
print(f"Jumlah baris CSV     : {len(df)}")

print("\nDistribusi genre:")
print(df["Genre"].value_counts())

print("\nKonfigurasi MFCC:")
print(f"Sample Rate : {SAMPLE_RATE}")
print(f"n_mfcc      : {N_MFCC}")
print(f"n_fft       : {N_FFT}")
print(f"hop_length  : {HOP_LENGTH}")
print(f"n_mels      : {N_MELS}")

print("\nLokasi file:")
print(Path("fitur_mfcc.csv").resolve())

print("\nEkstraksi MFCC selesai!")
