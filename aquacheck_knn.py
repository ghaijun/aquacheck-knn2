"""
AquaCheck: Klasifikasi Kelayakan Air Minum Menggunakan K-Nearest Neighbors
Dataset : Water Potability (Kaggle) -> simpan sebagai water_potability.csv
Jalankan: python aquacheck_knn.py
Output  : folder hasil/ berisi grafik (k vs skor, confusion matrix) dan tabel metrik
"""
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.dummy import DummyClassifier
from sklearn.pipeline import make_pipeline
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                             f1_score, mean_absolute_error, mean_squared_error,
                             confusion_matrix, ConfusionMatrixDisplay)

SEED = 42
K_MANUAL = None   # isi angka (mis. 3) untuk memaksa nilai k; None = pilih otomatis dari data validasi
DATA_PATH = "water_potability.csv"
OUT_DIR = "hasil"
os.makedirs(OUT_DIR, exist_ok=True)

# 1. Muat data ---------------------------------------------------------------
df = pd.read_csv(DATA_PATH)
print("Ukuran data:", df.shape)
print("Nilai hilang per kolom:\n", df.isna().sum())
print("Proporsi kelas:\n", df["Potability"].value_counts(normalize=True))

# --- Eksplorasi tambahan (bahan Bab III dan pembahasan) ---
pd.set_option("display.width", 200)
ringkas = df.drop(columns="Potability").describe().T[["min", "mean", "max"]].round(2)
print("\nRentang tiap fitur (bandingkan Solids dengan ph):\n", ringkas)
rata_kelas = df.groupby("Potability").mean().T.round(2)
rata_kelas["selisih_%"] = ((rata_kelas[1] - rata_kelas[0]).abs() / rata_kelas[0] * 100).round(1)
print("\nRata-rata fitur per kelas (0 = tidak layak, 1 = layak):\n", rata_kelas)
print("(selisih_% kecil = kedua kelas mirip/berimpitan di fitur itu)\n")

# Simpan sebagai catatan untuk dibagikan ke grup
os.makedirs(OUT_DIR, exist_ok=True)
with open(f"{OUT_DIR}/catatan_dataset.txt", "w", encoding="utf-8") as f:
    f.write(f"Bentuk data: {df.shape}\n\nNilai hilang:\n{df.isna().sum()}\n\n")
    f.write(f"Proporsi kelas:\n{df['Potability'].value_counts(normalize=True)}\n\n")
    f.write(f"Rentang fitur:\n{ringkas}\n\nRata-rata per kelas:\n{rata_kelas}\n")

X = df.drop(columns="Potability")
y = df["Potability"]

# 2. Pembagian data stratified: 70% latih, 20% uji, 10% validasi -------------
X_tmp, X_test, y_tmp, y_test = train_test_split(
    X, y, test_size=0.20, stratify=y, random_state=SEED)
X_train, X_val, y_train, y_val = train_test_split(
    X_tmp, y_tmp, test_size=0.125, stratify=y_tmp, random_state=SEED)  # 0.125 x 80% = 10%
print(f"Latih={len(X_train)}  Validasi={len(X_val)}  Uji={len(X_test)}")


def build(k, scale=True):
    """Imputasi median (+ standardisasi) lalu KNN. Parameter dipelajari dari data latih saja."""
    steps = [SimpleImputer(strategy="median")]
    if scale:
        steps.append(StandardScaler())
    steps.append(KNeighborsClassifier(n_neighbors=k))
    return make_pipeline(*steps)


# 3. Cari k terbaik pada data validasi (k = 1..25) ---------------------------
ks = range(1, 26)
val_acc, val_f1 = [], []
for k in ks:
    m = build(k).fit(X_train, y_train)
    p = m.predict(X_val)
    val_acc.append(accuracy_score(y_val, p))
    val_f1.append(f1_score(y_val, p, zero_division=0))
k_auto = list(ks)[int(np.argmax(val_f1))]   # k terbaik menurut F1 validasi
best_k = k_auto
if K_MANUAL is not None:
    best_k = K_MANUAL
    print(f"[!] k ditetapkan manual = {best_k} (bukan hasil pencarian otomatis)")
print(f"k terbaik otomatis (F1 validasi tertinggi) = {k_auto}")
pd.DataFrame({"k": list(ks), "Akurasi_validasi": np.round(val_acc, 4),
              "F1_validasi": np.round(val_f1, 4)}).to_csv(f"{OUT_DIR}/tabel_k_validasi.csv", index=False)
print(pd.DataFrame({"k": list(ks), "Akurasi_val": np.round(val_acc, 4), "F1_val": np.round(val_f1, 4)}).to_string(index=False))

plt.figure(figsize=(6, 4))
plt.plot(ks, val_acc, marker="o", label="Akurasi")
plt.plot(ks, val_f1, marker="s", label="F1-score")
plt.axvline(k_auto, color="gray", linestyle="--", label=f"k terbaik (otomatis) = {k_auto}")
if best_k != k_auto:
    plt.axvline(best_k, color="red", linestyle=":", label=f"k dipilih manual = {best_k}")
plt.xlabel("Nilai k"); plt.ylabel("Skor pada data validasi")
plt.title("Pemilihan nilai k"); plt.legend(); plt.grid(alpha=.3); plt.tight_layout()
plt.savefig(f"{OUT_DIR}/grafik_k.png", dpi=200); plt.close()

# 4. Latih tiga skenario dan uji SEKALI pada data uji -------------------------
models = {
    "Baseline mayoritas": DummyClassifier(strategy="most_frequent"),
    "KNN tanpa normalisasi": build(best_k, scale=False),
    "KNN + standardisasi": build(best_k, scale=True),
}
rows, preds = [], {}
for name, model in models.items():
    model.fit(X_train, y_train)
    p = model.predict(X_test)
    preds[name] = p
    rows.append({
        "Skenario": name,
        "Akurasi": accuracy_score(y_test, p),
        "Precision": precision_score(y_test, p, zero_division=0),
        "Recall": recall_score(y_test, p, zero_division=0),
        "F1": f1_score(y_test, p, zero_division=0),
        "MAE": mean_absolute_error(y_test, p),
        "MSE": mean_squared_error(y_test, p),
    })
hasil = pd.DataFrame(rows).round(4)
print("\nHasil pada data uji:\n", hasil.to_string(index=False))
hasil.to_csv(f"{OUT_DIR}/tabel_metrik.csv", index=False)

# 5. Confusion matrix model terbaik --------------------------------------------
cm = confusion_matrix(y_test, preds["KNN + standardisasi"], labels=[1, 0])
print("\nConfusion matrix (baris=aktual, kolom=prediksi; urutan: Layak, Tidak layak):\n", cm)
ConfusionMatrixDisplay(cm, display_labels=["Layak", "Tidak layak"]).plot(cmap="Blues")
plt.title("Confusion matrix KNN + standardisasi")
plt.tight_layout(); plt.savefig(f"{OUT_DIR}/confusion_matrix.png", dpi=200); plt.close()


# 6. Fungsi demo: prediksi satu sampel air --------------------------------------
def prediksi(ph, hardness, solids, chloramines, sulfate, conductivity,
             organic_carbon, trihalomethanes, turbidity):
    sampel = pd.DataFrame([[ph, hardness, solids, chloramines, sulfate, conductivity,
                            organic_carbon, trihalomethanes, turbidity]],
                          columns=X.columns)
    hasil = models["KNN + standardisasi"].predict(sampel)[0]
    return "LAYAK minum" if hasil == 1 else "TIDAK LAYAK minum"


if __name__ == "__main__":
    contoh = X_test.iloc[0].fillna(X_train.median())
    print("\nContoh demo:", prediksi(*contoh.values))
