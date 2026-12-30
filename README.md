# Deteksi Kerusakan Mesin Industri

Dashboard *predictive maintenance* berbahasa Indonesia untuk memperkirakan risiko kegagalan mesin dari
**AI4I 2020 Predictive Maintenance Dataset** (UCI Machine Learning Repository, dataset id 601).
Proyek ini memakai Python, scikit-learn, Streamlit, dan Plotly.

- Halaman mesin di dashboard memakai **baris data uji** sebagai **data simulasi** (bukan mesin nyata).
- Semua angka di dashboard dibaca dari artifact hasil pelatihan (`models/*.json`) atau dihitung dari data —
  tidak ada metrik yang ditulis manual.

## Struktur proyek

```
predictive-maintenance/
├── app.py                     # entry point Streamlit + halaman Ruang Kontrol
├── pages/
│   ├── detail_mesin.py        # halaman 2: Detail Mesin
│   ├── uji_model.py           # halaman 3: Uji Model
│   ├── analisis_data.py       # halaman 4: Analisis Data
│   └── performa_model.py      # halaman 5: Performa Model
├── src/
│   ├── data.py                # unduh + validasi data asli UCI, siapkan DataFrame
│   ├── train.py               # split, pipeline, CV, evaluasi akhir, simpan artifact
│   └── ui.py                  # komponen UI: tema, kartu, tabel, gauge, grafik Plotly
├── data/                      # ai4i2020.csv  (file mentah ASLI dari UCI)
├── models/                    # artifact hasil src/train.py
│   ├── model_terpilih.joblib  # pipeline terpilih (joblib)
│   ├── hasil_cv.json          # F1 5-fold CV per model (data latih)
│   ├── evaluasi_akhir.json    # metrik data uji, confusion matrix, ROC, importance
│   └── data_uji.csv           # 2.000 baris data uji + skor_risiko (simulasi mesin)
├── .streamlit/config.toml     # tema gelap + warna aksen oranye
├── requirements.txt
└── README.md
```

## Cara menjalankan

Repo: <https://github.com/muhammadwafiqzulfaninaim/machine-learning-project>

```bash
# 1) ambil dari GitHub
git clone https://github.com/muhammadwafiqzulfaninaim/machine-learning-project.git
cd machine-learning-project

# 2) siapkan Python (disarankan Python 3.12)
python3 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt

# 3) jalankan dashboard (data/ dan models/ sudah ada di repo)
streamlit run app.py

# (opsional) hanya bila ingin melatih ulang model:
python src/train.py
```

Buka `http://localhost:8501`. Tanpa langkah opsional, training tidak perlu dijalankan karena
`data/ai4i2020.csv` dan artifact di `models/` sudah ikut di repo. Koneksi internet hanya dibutuhkan
saat `python src/train.py` dan `data/ai4i2020.csv` belum ada.

**Online (opsional):** di <https://share.streamlit.io>, buat app baru dari repo GitHub tersebut,
branch `main`, file `app.py`, tanpa mengubah pengaturan lain.

Halaman: **Ruang Kontrol** → **Detail Mesin** → **Uji Model** → **Analisis Data** → **Performa Model** (navigasi di sidebar).
URL halaman: `/`, `/detail-mesin`, `/uji-model`, `/analisis-data`, `/performa-model`.

## Data

- Sumber asli: `https://archive.ics.uci.edu/ml/machine-learning-databases/00601/ai4i2020.csv`
  (UCI ML Repository, dataset id 601). File mentah disimpan apa adanya di `data/ai4i2020.csv`.
- **Jika unduhan gagal, proses berhenti dengan error yang jelas** (`src/data.py`) — proyek tidak pernah
  membuat data pengganti.
- Data mentah: 10.000 baris × 14 kolom. Setelah dibersihkan menjadi 7 kolom:
  `Type`, `Air temperature` (K), `Process temperature` (K), `Rotational speed` (rpm),
  `Torque` (Nm), `Tool wear` (min), target `Machine failure`.
- Kolom yang dibuang sesuai spesifikasi: `UDI`, `Product ID`, `TWF`, `HDF`, `PWF`, `OSF`, `RNF`.
- Distribusi target: 9.661 tidak gagal (96,6%) dan 339 gagal (3,4%) — data sangat tidak seimbang.

## Machine learning (`src/train.py`)

1. **Split** 80/20 stratified, `random_state=42`: 8.000 baris latih, 2.000 baris uji.
2. **Preprocessing** di dalam `ColumnTransformer` + `Pipeline`: `Type` → `OneHotEncoder`, 5 sensor →
   `StandardScaler`.
3. **Tiga kandidat model**:
   - Logistic Regression (`max_iter=5000`),
   - Random Forest (300 pohon),
   - HistGradientBoosting (`class_weight="balanced"`).
4. **Pemilihan model**: F1 rata-rata **5-fold StratifiedKFold** (`shuffle=True`, `random_state=42`) yang
   dihitung **hanya di data latih**. Model dengan F1 CV tertinggi dipilih.
5. **Evaluasi akhir**: setiap model dievaluasi **sekali** di data uji (akurasi, presisi, recall, F1,
   AUC-ROC, confusion matrix, kurva ROC). Data uji tidak dipakai untuk memilih model.
6. **Permutation importance** (scoring F1, 20 pengulangan) di data uji untuk model terpilih.
7. **Artifact**: `models/model_terpilih.joblib`, `models/hasil_cv.json`, `models/evaluasi_akhir.json`,
   `models/data_uji.csv` (2.000 baris uji + `skor_risiko` = P(gagal) mentah).

Hasil saat ini (angka lengkap ada di `models/*.json` dan di halaman Performa Model):

| Model | F1 CV (latih) | F1 uji | AUC-ROC uji |
|---|---|---|---|
| HistGradientBoosting | 0,7278 | 0,7448 | 0,9639 |
| Random Forest | 0,6231 | 0,6542 | 0,9709 |
| Logistic Regression | 0,3119 | 0,1772 | 0,8994 |

Model terpilih: **HistGradientBoosting**. Catatan: AUC Random Forest di data uji sedikit lebih tinggi,
tetapi kriteria pemilihan yang disepakati adalah F1 5-fold CV di data latih.

## Dashboard (5 halaman, bahasa Indonesia)

1. **Ruang Kontrol** (`app.py`) — kartu jumlah mesin **Aman / Waspada / Bahaya**, filter `Type`,
   dan tabel mesin terurut dari skor risiko tertinggi. Keterangan "data simulasi" tertulis di halaman.
2. **Detail Mesin** — pilih mesin simulasi, lihat nilai sensor asli, **gauge skor risiko**, dan slider
   "Bagaimana jika" (5 sensor) yang menghitung ulang skor langsung memakai model joblib. Ada tombol
   "Kembalikan ke nilai asli".
3. **Uji Model** — form input parameter sensor manual (`Type` + 5 sensor, rentang mengikuti min/max data),
   tombol **Prediksi Status Mesin**, gauge skor risiko + status, dan ringkasan perbandingan model.
   Input manual tidak punya status aktual karena bukan baris data uji.
4. **Analisis Data** — proporsi kelas (donat), perbandingan sebaran sensor mesin normal vs gagal
   (boxplot 5 panel), matriks korelasi, dan temuan yang dihitung dari data.
5. **Performa Model** — kartu model terpilih, tabel perbandingan (dari JSON), confusion matrix,
   kurva ROC, dan permutation importance.

### Skor risiko dan ambang

- **Skor risiko** = keluaran model pada skala 0–1 (peluang kelas gagal), dipakai apa adanya.
- Status: `Aman` bila skor < ambang Waspada; `Waspada` bila ≥ ambang Waspada dan < ambang Bahaya;
  `Bahaya` bila ≥ ambang Bahaya.
- Ambang default: **Waspada 0,30** dan **Bahaya 0,70**; dapat diubah lewat slider di sidebar
  (berlaku di semua halaman). Bila Waspada ≥ Bahaya, tampilan menyesuaikan Bahaya menjadi Waspada + 0,05
  dan menampilkan catatan.

### Desain

- Tema gelap industrial; **satu warna aksen oranye**; hijau/kuning/merah **hanya untuk status/kelas**
  dan selalu disertai label teks (Aman/Waspada/Bahaya, Tidak gagal/Gagal).
- Sidebar navigasi + pengaturan, grid rapi, kartu seragam, satu gaya grafik Plotly (fungsi `_rapikan`
  dan `tampilkan` di `src/ui.py`). Tanpa emoji.
- Setiap halaman punya judul dan satu kalimat penjelasan (`ui.judul`).

## Melatih ulang

```bash
python src/train.py
```

Deterministik (`random_state=42`); ±10 detik. Setelah artifact berubah, muat ulang halaman dashboard.

## Catatan dan keterbatasan

- Dataset AI4I 2020 adalah data sintetis yang meniru data predictive maintenance industri.
- Sesuai spesifikasi, hanya HistGradientBoosting yang memakai `class_weight="balanced"`; Logistic
  Regression dan Random Forest memakai pengaturan default, sehingga F1 keduanya lebih rendah pada data
  yang tidak seimbang.
- "Status aktual" di halaman Detail Mesin adalah label asli baris data uji (bukan hasil prediksi) dan
  hanya ditampilkan sebagai pembanding.
- Angka pada grafik Plotly memakai titik desimal bawaan Plotly; teks kartu dan tabel memakai format
  Indonesia (koma desimal, titik ribuan).
