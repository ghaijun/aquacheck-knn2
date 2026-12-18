# AquaCheck: Klasifikasi Kelayakan Air Minum Menggunakan K-Nearest Neighbors

Tugas Besar Kecerdasan Buatan, Program Studi Teknik Komputer, Fakultas Teknik Elektro, Universitas Telkom (2026).

Dosen pengampu: Dr. Budhi Irawan, S.Si., M.T.

## Anggota
| Nama | NIM |
|---|---|
| Aqiila Sabbiha | 101032400037 |
| Ghaitsa Najwa Sakib | 101032400118 |
| Selfi Hafizah Humairoh | 101032400227 |

## Deskripsi
Sistem mengklasifikasikan air layak atau tidak layak minum dari 9 parameter kimia (pH, hardness, solids, chloramines, sulfate, conductivity, organic carbon, trihalomethanes, turbidity) menggunakan K-Nearest Neighbors sebagai prototipe penyaring awal sebelum uji laboratorium.

## Dataset
Water Potability (Kaggle): https://www.kaggle.com/datasets/adityakadiwal/water-potability
3.276 sampel, 9 fitur, label `Potability` (1 = layak, 0 = tidak layak). Simpan sebagai `water_potability.csv` di folder yang sama dengan skrip.

## Alur
1. Pembagian data stratified: 70% latih, 20% uji, 10% validasi.
2. Imputasi median dan standardisasi (dipelajari dari data latih saja untuk mencegah data leakage).
3. Pencarian nilai k (1 sampai 25) pada data validasi.
4. Evaluasi pada data uji: akurasi, precision, recall, F1-score, MAE, MSE, confusion matrix.
5. Perbandingan tiga skenario: baseline mayoritas, KNN tanpa normalisasi, KNN dengan standardisasi.

## Struktur file
- `aquacheck_knn.py`: program utama (eksplorasi, tuning k, evaluasi, grafik, fungsi `prediksi()`)
- `uji_seed.py`: uji kestabilan hasil terhadap beberapa SEED
- `water_potability.csv`: dataset
- `hasil/`: keluaran program (grafik k, confusion matrix, tabel metrik, catatan dataset)
- `requirements.txt`: daftar pustaka

## Cara menjalankan
```bash
pip install -r requirements.txt
python aquacheck_knn.py
python uji_seed.py
```
Di Google Colab: unggah file, lalu jalankan `!python aquacheck_knn.py`.

## Tautan
- Laporan: (isi link Drive)
- Video presentasi: (isi link YouTube)
