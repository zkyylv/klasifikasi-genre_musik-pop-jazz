
import pandas as pd
import joblib

from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    classification_report
)


# ==========================================
# 1. MENENTUKAN LOKASI FILE
# ==========================================

BASE_DIR = Path(__file__).resolve().parent
ROOT_DIR = BASE_DIR.parent

FILE_DATASET = ROOT_DIR / "fitur_mfcc.csv"


# ==========================================
# 2. MEMBACA DATASET
# ==========================================

df = pd.read_csv(FILE_DATASET)

print("=== DATASET PEPOL ===")
print("Jumlah seluruh data:", len(df))


# ==========================================
# 3. MENENTUKAN FITUR DAN LABEL
# ==========================================

kolom_mfcc = [f"MFCC_{i}" for i in range(1, 14)]

X = df[kolom_mfcc]
y = df["Genre"]


# ==========================================
# 4. TRAIN-TEST SPLIT
# ==========================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

print("\n=== PEMBAGIAN DATASET ===")
print("Jumlah data training:", len(X_train))
print("Jumlah data testing:", len(X_test))

print("\nDistribusi genre training:")
print(y_train.value_counts())

print("\nDistribusi genre testing:")
print(y_test.value_counts())


# ==========================================
# 5. STANDARD SCALER
# ==========================================

scaler = StandardScaler()

X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

print("\n=== NORMALISASI DATA ===")
print("Bentuk data training:", X_train_scaled.shape)
print("Bentuk data testing:", X_test_scaled.shape)


# ==========================================
# 6. PEMODELAN KNN
# ==========================================

knn = KNeighborsClassifier(
    n_neighbors=7,
    weights="uniform",
    metric="minkowski",
    p=2
)

knn.fit(X_train_scaled, y_train)

print("\n=== MODEL KNN ===")
print("Algoritma: K-Nearest Neighbors")
print("Nilai K:", knn.n_neighbors)


# ==========================================
# 7. MENYIMPAN MODEL DAN SCALER
# ==========================================

joblib.dump(knn, BASE_DIR / "model_knn.pkl")
joblib.dump(scaler, BASE_DIR / "scaler_knn.pkl")

print("\n=== PENYIMPANAN MODEL ===")
print("Model KNN berhasil disimpan.")
print("StandardScaler berhasil disimpan.")


# ==========================================
# 8. PREDIKSI DATA TESTING
# ==========================================

y_pred = knn.predict(X_test_scaled)


# ==========================================
# 9. EVALUASI AKURASI
# ==========================================

akurasi = accuracy_score(y_test, y_pred)

print("\n=== HASIL KLASIFIKASI PEPOL ===")
print("Jumlah data testing:", len(y_test))
print("Jumlah prediksi benar:", (y_test == y_pred).sum())
print("Jumlah prediksi salah:", (y_test != y_pred).sum())
print("Akurasi model:", round(akurasi * 100, 2), "%")


# ==========================================
# 10. CONFUSION MATRIX
# ==========================================

cm = confusion_matrix(
    y_test,
    y_pred,
    labels=["Pop", "Jazz"]
)

print("\n=== CONFUSION MATRIX ===")
print("Urutan label: Pop, Jazz")
print(cm)


# ==========================================
# 11. CLASSIFICATION REPORT
# ==========================================

print("\n=== CLASSIFICATION REPORT ===")

print(
    classification_report(
        y_test,
        y_pred,
        labels=["Pop", "Jazz"],
        zero_division=0
    )
)


# ==========================================
# 12. MENAMPILKAN PREDIKSI YANG SALAH
# ==========================================

hasil_prediksi = pd.DataFrame({
    "Nama Lagu": df.loc[X_test.index, "Nama_Lagu"],
    "Genre Sebenarnya": y_test,
    "Hasil Prediksi": y_pred
})

prediksi_salah = hasil_prediksi[
    hasil_prediksi["Genre Sebenarnya"] != hasil_prediksi["Hasil Prediksi"]
]

print("\n=== DAFTAR PREDIKSI YANG SALAH ===")

if not prediksi_salah.empty:
    print(prediksi_salah.to_string(index=False))
else:
    print("Tidak ada prediksi yang salah.")
