
from pathlib import Path
import librosa
import numpy as np
import soundfile as sf
import hashlib

# ==========================================
# 1. KONFIGURASI PREPROCESSING
# ==========================================

DATASET_DIR = Path("Dataset")
OUTPUT_DIR = Path("Processed")

SAMPLE_RATE = 22050
DURATION = 30
RANDOM_SEED = 42

FORMAT_AUDIO = {".mp3", ".wav", ".m4a", ".flac", ".ogg"}

JUMLAH_SAMPEL = SAMPLE_RATE * DURATION


# ==========================================
# 2. MEMBUAT FOLDER HASIL
# ==========================================

for genre in ["Pop", "Jazz"]:
    folder_output = OUTPUT_DIR / genre
    folder_output.mkdir(parents=True, exist_ok=True)


# ==========================================
# 3. INISIALISASI PENGHITUNG
# ==========================================

jumlah_berhasil = 0
jumlah_dilewati = 0


# ==========================================
# 4. MEMBACA DATASET
# ==========================================

for genre in ["Pop", "Jazz"]:

    folder_input = DATASET_DIR / genre
    folder_output = OUTPUT_DIR / genre

    if not folder_input.exists():
        print(f"Folder dataset {genre} tidak ditemukan!")
        continue

    daftar_lagu = sorted(
        file for file in folder_input.iterdir()
        if file.is_file() and file.suffix.lower() in FORMAT_AUDIO
    )

    print(f"\n=== Memproses genre: {genre} ===")
    print(f"Jumlah file ditemukan: {len(daftar_lagu)}")


    # ======================================
    # 5. MEMPROSES SETIAP FILE AUDIO
    # ======================================

    for lagu in daftar_lagu:

        output_file = folder_output / f"{lagu.stem}.wav"

        # Mencegah file hasil lama tertimpa
        if output_file.exists():
            print(f"Dilewati, file hasil sudah ada: {lagu.name}")
            jumlah_dilewati += 1
            continue

        try:
            # Membaca audio, mengubah ke mono dan 22050 Hz
            audio, sr = librosa.load(
                lagu,
                sr=SAMPLE_RATE,
                mono=True
            )

            # Memastikan audio memiliki durasi minimal 30 detik
            if len(audio) < JUMLAH_SAMPEL:
                print(f"Dilewati, durasi kurang dari 30 detik: {lagu.name}")
                jumlah_dilewati += 1
                continue

            # Membuat identitas unik dan konsisten untuk setiap lagu
            identitas = f"{RANDOM_SEED}_{genre}_{lagu.name}"

            seed_lagu = int.from_bytes(
                hashlib.sha256(
                    identitas.encode("utf-8")
                ).digest()[:4],
                byteorder="big"
            )

            # Memilih titik awal secara acak tetapi konsisten
            rng = np.random.default_rng(seed_lagu)

            start = int(
                rng.integers(
                    0,
                    len(audio) - JUMLAH_SAMPEL + 1
                )
            )

            # Mengambil potongan audio tepat 30 detik
            potongan = audio[
                start:start + JUMLAH_SAMPEL
            ]

            # Menyimpan hasil preprocessing menjadi WAV
            sf.write(
                output_file,
                potongan,
                SAMPLE_RATE
            )

            print(
                f"Berhasil: {lagu.name} | "
                f"Mulai sampel: {start} | "
                f"Durasi: {DURATION} detik"
            )

            jumlah_berhasil += 1

        except Exception as error:
            print(f"Gagal memproses {lagu.name}: {error}")
            jumlah_dilewati += 1


# ==========================================
# 6. LAPORAN HASIL PREPROCESSING
# ==========================================

print("\n================================")
print("       HASIL PREPROCESSING")
print("================================")

print(f"Berhasil diproses : {jumlah_berhasil}")
print(f"Dilewati / gagal  : {jumlah_dilewati}")
print(f"Total sampel audio: {JUMLAH_SAMPEL}")
print(f"Sample rate       : {SAMPLE_RATE} Hz")
print(f"Durasi audio      : {DURATION} detik")

print("\nLokasi hasil:")
print(OUTPUT_DIR.resolve())

print("\nPreprocessing selesai!")
