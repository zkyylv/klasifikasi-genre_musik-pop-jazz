
import pandas as pd
import numpy as np
import librosa
import joblib
import hashlib

from pathlib import Path
from sklearn.model_selection import train_test_split


# ==========================================
# 1. KONFIGURASI LOKASI FILE
# ==========================================

BASE_DIR = Path(__file__).resolve().parent
ROOT_DIR = BASE_DIR.parent

FILE_DATASET = ROOT_DIR / "fitur_mfcc.csv"
FILE_MODEL = BASE_DIR / "model_knn.pkl"
FILE_SCALER = BASE_DIR / "scaler_knn.pkl"

SR = 22050
DURASI = 30
JUMLAH_MFCC = 13

KOLOM_MFCC = [
    f"MFCC_{i}" for i in range(1, JUMLAH_MFCC + 1)
]


# ==========================================
# 2. MEMERIKSA DAN MEMUAT FILE
# ==========================================

if not FILE_DATASET.exists():
    raise FileNotFoundError(
        f"Dataset tidak ditemukan: {FILE_DATASET}"
    )

if not FILE_MODEL.exists():
    raise FileNotFoundError(
        f"Model KNN tidak ditemukan: {FILE_MODEL}"
    )

if not FILE_SCALER.exists():
    raise FileNotFoundError(
        f"Scaler tidak ditemukan: {FILE_SCALER}"
    )

df = pd.read_csv(FILE_DATASET)

knn = joblib.load(FILE_MODEL)
scaler = joblib.load(FILE_SCALER)

# Memastikan kolom yang dibutuhkan tersedia
kolom_wajib = KOLOM_MFCC + ["Nama_Lagu", "Genre"]

for kolom in kolom_wajib:
    if kolom not in df.columns:
        raise ValueError(
            f"Kolom {kolom} tidak ditemukan dalam dataset."
        )

print("Model KNN berhasil dimuat.")
print("Dataset berhasil dimuat.")


# ==========================================
# 3. MEMBAGI DATA TRAINING DAN TESTING
# ==========================================

X = df[KOLOM_MFCC]
y = df["Genre"]

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# Menyimpan indeks data testing
indeks_testing = set(X_test.index)


# ==========================================
# 4. FUNGSI MENAMPILKAN HASIL PREDIKSI
# ==========================================

def tampilkan_hasil(
    fitur,
    sumber,
    genre_sebenarnya=None
):

    # Normalisasi menggunakan scaler hasil training
    fitur_scaled = scaler.transform(fitur)

    # Prediksi genre
    prediksi = knn.predict(fitur_scaled)[0]

    # Menghitung probabilitas setiap kelas
    probabilitas = knn.predict_proba(fitur_scaled)[0]

    print("\n===================================")
    print("           HASIL PREDIKSI")
    print("===================================")

    print(f"Sumber Data : {sumber}")
    print(f"Prediksi    : {prediksi}")

    print("\nProbabilitas Prediksi:")

    for kelas, nilai in zip(
        knn.classes_,
        probabilitas
    ):
        print(f"{kelas}: {nilai * 100:.2f}%")

    # Membandingkan dengan genre sebenarnya
    if genre_sebenarnya is not None:

        print(
            f"\nGenre Sebenarnya : {genre_sebenarnya}"
        )

        if prediksi.lower() == genre_sebenarnya.lower():
            print("Status           : BENAR")
        else:
            print("Status           : SALAH")

    print("===================================")


# ==========================================
# 5. PENGUJIAN DARI DATASET
# ==========================================

def pengujian_dataset():

    while True:

        print("\n===================================")
        print("       PILIH GENRE LAGU")
        print("===================================")
        print("1. Pop")
        print("2. Jazz")
        print("0. Kembali")

        pilihan = input("\nPilih genre: ").strip()

        if pilihan == "0":
            return

        elif pilihan == "1":
            genre = "Pop"

        elif pilihan == "2":
            genre = "Jazz"

        else:
            print("Pilihan tidak valid.")
            continue

        # Memfilter lagu berdasarkan genre
        daftar_lagu = df[
            df["Genre"].str.lower() == genre.lower()
        ].copy()

        daftar_lagu = daftar_lagu.reset_index()

        if daftar_lagu.empty:
            print("Tidak ada lagu untuk genre tersebut.")
            continue

        print("\n===================================")
        print(f"       DAFTAR LAGU {genre.upper()}")
        print("===================================")

        for nomor, lagu in daftar_lagu.iterrows():

            print(
                f"{nomor + 1}. {lagu['Nama_Lagu']}"
            )

        print("0. Kembali")

        pilihan_lagu = input(
            "\nPilih nomor lagu (1-50): "
        ).strip()

        if pilihan_lagu == "0":
            continue

        if not pilihan_lagu.isdigit():
            print("Masukkan nomor yang valid.")
            continue

        nomor = int(pilihan_lagu)

        if nomor < 1 or nomor > len(daftar_lagu):
            print("Nomor lagu tidak tersedia.")
            continue

        # Mengambil lagu yang dipilih
        lagu_dipilih = daftar_lagu.iloc[nomor - 1]

        indeks_asli = lagu_dipilih["index"]

        nama_lagu = lagu_dipilih["Nama_Lagu"]
        genre_sebenarnya = lagu_dipilih["Genre"]

        fitur = pd.DataFrame(
            [
                lagu_dipilih[KOLOM_MFCC].values
            ],
            columns=KOLOM_MFCC
        )

        print("\nLagu yang dipilih:")
        print(nama_lagu)

        # Memeriksa status data
        if indeks_asli in indeks_testing:

            print("Status Data: DATA TESTING")

        else:

            print("Status Data: DATA TRAINING")

            print(
                "Catatan: Lagu ini sudah digunakan "
                "untuk melatih model."
            )

        # Menampilkan hasil prediksi
        tampilkan_hasil(
            fitur,
            nama_lagu,
            genre_sebenarnya
        )


# ==========================================
# 6. PREPROCESSING FILE AUDIO EKSTERNAL
# ==========================================

def ekstraksi_mfcc_file(lokasi_file):

    # Membaca audio menjadi mono
    # dan menyeragamkan sample rate
    audio, sr = librosa.load(
        lokasi_file,
        sr=SR,
        mono=True
    )

    jumlah_sampel = SR * DURASI

    # Membuat seed deterministik berdasarkan nama file
    nama_file = Path(lokasi_file).name

    seed_string = f"external|{nama_file}"

    seed = int(
        hashlib.sha256(
            seed_string.encode("utf-8")
        ).hexdigest()[:8],
        16
    )

    rng = np.random.default_rng(seed)

    # Random crop selama 30 detik
    if len(audio) > jumlah_sampel:

        awal_maksimal = len(audio) - jumlah_sampel

        awal = rng.integers(
            0,
            awal_maksimal + 1
        )

        audio = audio[
            awal:awal + jumlah_sampel
        ]

    # Padding jika audio kurang dari 30 detik
    elif len(audio) < jumlah_sampel:

        kekurangan = jumlah_sampel - len(audio)

        audio = np.pad(
            audio,
            (
                kekurangan // 2,
                kekurangan - kekurangan // 2
            ),
            mode="constant"
        )

    # Ekstraksi 13 MFCC
    mfcc = librosa.feature.mfcc(
        y=audio,
        sr=sr,
        n_mfcc=JUMLAH_MFCC
    )

    # Menghitung rata-rata setiap MFCC
    mfcc_mean = np.mean(
        mfcc,
        axis=1
    )

    # Mengubah hasil menjadi DataFrame
    fitur = pd.DataFrame(
        [mfcc_mean],
        columns=KOLOM_MFCC
    )

    return fitur


# ==========================================
# 7. PENGUJIAN DARI LOKASI FILE AUDIO
# ==========================================

def pengujian_file():

    print("\n===================================")
    print("    PENGUJIAN FILE AUDIO BARU")
    print("===================================")

    lokasi = input(
        "Masukkan lokasi file audio: "
    ).strip().strip('"').strip("'")

    file_audio = Path(lokasi)

    if not file_audio.exists() or not file_audio.is_file():

        print("\nFile audio tidak ditemukan.")
        return

    try:

        print("\nSedang melakukan preprocessing...")

        print("Sedang melakukan ekstraksi MFCC...")

        fitur = ekstraksi_mfcc_file(
            str(file_audio)
        )

        tampilkan_hasil(
            fitur,
            file_audio.name
        )

    except Exception as error:

        print("\nTerjadi kesalahan saat memproses audio:")

        print(error)


# ==========================================
# 8. MENU UTAMA
# ==========================================

def menu_utama():

    while True:

        print("\n===================================")
        print("       SISTEM PENGUJIAN KNN")
        print("===================================")

        print("1. Pengujian dari Dataset (100 Lagu)")
        print("2. Pengujian dari Lokasi File Audio")
        print("0. Keluar")

        print("===================================")

        pilihan = input("Pilih menu: ").strip()

        if pilihan == "1":

            pengujian_dataset()

        elif pilihan == "2":

            pengujian_file()

        elif pilihan == "0":

            print("\nProgram selesai.")
            break

        else:

            print("\nPilihan tidak valid. Silakan coba lagi.")


# ==========================================
# 9. MENJALANKAN PROGRAM
# ==========================================

if __name__ == "__main__":

    menu_utama()
