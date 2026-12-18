"""
Uji kestabilan hasil AquaCheck terhadap pembagian data (SEED berbeda).
Jalankan: python uji_seed.py   (satu folder dengan water_potability.csv)
Output  : tabel per SEED + rata-rata dan simpangan baku, disimpan di hasil/uji_seed.csv
"""
import os
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.metrics import accuracy_score, f1_score, recall_score

os.makedirs("hasil", exist_ok=True)
df = pd.read_csv("water_potability.csv")
X, y = df.drop(columns="Potability"), df["Potability"]
baseline = y.value_counts(normalize=True).max()


def build(k):
    return make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                         KNeighborsClassifier(n_neighbors=k))


rows = []
for seed in [1, 7, 21, 42, 99]:
    X_tmp, X_te, y_tmp, y_te = train_test_split(X, y, test_size=0.20, stratify=y, random_state=seed)
    X_tr, X_va, y_tr, y_va = train_test_split(X_tmp, y_tmp, test_size=0.125, stratify=y_tmp, random_state=seed)
    f1_val = [f1_score(y_va, build(k).fit(X_tr, y_tr).predict(X_va), zero_division=0) for k in range(1, 26)]
    best_k = int(np.argmax(f1_val)) + 1
    p = build(best_k).fit(X_tr, y_tr).predict(X_te)
    rows.append({"SEED": seed, "k_terbaik": best_k,
                 "Akurasi": accuracy_score(y_te, p),
                 "Recall_layak": recall_score(y_te, p),
                 "F1": f1_score(y_te, p, zero_division=0)})

hasil = pd.DataFrame(rows)
print(hasil.round(4).to_string(index=False))
print("\nRata-rata :", hasil[["Akurasi", "Recall_layak", "F1"]].mean().round(4).to_dict())
print("Simpangan :", hasil[["Akurasi", "Recall_layak", "F1"]].std().round(4).to_dict())
print(f"Baseline mayoritas = {baseline:.4f}")
hasil.round(4).to_csv("hasil/uji_seed.csv", index=False)
