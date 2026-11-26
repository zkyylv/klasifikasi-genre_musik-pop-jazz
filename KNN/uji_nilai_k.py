
import pandas as pd

from pathlib import Path
from sklearn.model_selection import (
    train_test_split,
    RepeatedStratifiedKFold,
    cross_val_score
)
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline


# ==========================================
# 1. MENENTUKAN LOKASI DAN MEMBACA DATASET
# ==========================================

BASE_DIR = Path(__file__).resolve().parent
ROOT_DIR = BASE_DIR.parent

df = pd.read_csv(ROOT_DIR / "fitur_mfcc.csv")

kolom_mfcc = [f"MFCC_{i}" for i in range(1, 14)]

X = df[kolom_mfcc]
y = df["Genre"]


# ==========================================
# 2. MEMISAHKAN DATA TRAINING DAN TESTING
# ==========================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

print("=== DATASET KLASIFIKASI MUSIK ===")
print("Jumlah seluruh data:", len(df))
print("Jumlah data training:", len(X_train))
print("Jumlah data testing:", len(X_test))


# ==========================================
# 3. REPEATED STRATIFIED K-FOLD
# ==========================================

cv = RepeatedStratifiedKFold(
    n_splits=5,
    n_repeats=10,
    random_state=42
)


# ==========================================
# 4. MENGUJI BEBERAPA NILAI K
# ==========================================

daftar_k = [1, 3, 5, 7, 9]

hasil = []

print("\n=== REPEATED CROSS VALIDATION ===")
print("Jumlah fold: 5")
print("Jumlah pengulangan: 10")
print("Total pengujian setiap K: 50")

for k in daftar_k:

    model = Pipeline([
        ("scaler", StandardScaler()),
        ("knn", KNeighborsClassifier(
            n_neighbors=k,
            weights="uniform",
            metric="minkowski",
            p=2
        ))
    ])

    skor = cross_val_score(
        model,
        X_train,
        y_train,
        cv=cv,
        scoring="accuracy"
    )

    rata_rata = skor.mean()
    standar_deviasi = skor.std()

    hasil.append({
        "Nilai K": k,
        "Rata-rata Akurasi": rata_rata,
        "Standar Deviasi": standar_deviasi
    })

    print(f"\nNilai K: {k}")
    print("Rata-rata akurasi:", round(rata_rata * 100, 2), "%")
    print("Standar deviasi:", round(standar_deviasi * 100, 2), "%")


# ==========================================
# 5. MEMBANDINGKAN HASIL
# ==========================================

df_hasil = pd.DataFrame(hasil)

indeks_terbaik = df_hasil["Rata-rata Akurasi"].idxmax()

k_terbaik = int(
    df_hasil.loc[indeks_terbaik, "Nilai K"]
)

print("\n=== HASIL PERBANDINGAN ===")

print(
    df_hasil.to_string(
        index=False,
        formatters={
            "Rata-rata Akurasi": "{:.4f}".format,
            "Standar Deviasi": "{:.4f}".format
        }
    )
)

print("\nNilai K dengan rata-rata akurasi tertinggi:", k_terbaik)

print(
    "Rata-rata akurasi terbaik:",
    round(
        df_hasil.loc[indeks_terbaik, "Rata-rata Akurasi"] * 100,
        2
    ),
    "%"
)
