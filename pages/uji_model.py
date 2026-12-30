"""Halaman Uji Model: form input parameter sensor manual untuk menguji model terpilih."""

from __future__ import annotations

import math
import sys
from pathlib import Path

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src import ui

aw, ab = ui.sidebar_pengaturan()
ev = ui.muat_evaluasi()
cv = ui.muat_cv()
terpilih = ev["model_terpilih"]
model = ui.muat_model()
data = ui.muat_semua_data()

ui.judul(
    "Uji Model",
    "Masukkan nilai sensor secara manual untuk menguji model terpilih; skor risiko dihitung dari input ini, bukan dari baris data uji.",
)

# Rentang input mengikuti nilai minimum/maksimum data, dibulatkan ke kelipatan langkah.
LANGKAH = {
    "Air temperature": 0.5,
    "Process temperature": 0.5,
    "Rotational speed": 10,
    "Torque": 1.0,
    "Tool wear": 5,
}
FORMAT = {
    "Air temperature": "%.1f",
    "Process temperature": "%.1f",
    "Rotational speed": "%d",
    "Torque": "%.1f",
    "Tool wear": "%d",
}
SATUAN = {k: satuan for k, _, satuan in ui.SENSOR}
NAMA = {k: nama for k, nama, _ in ui.SENSOR}


def _batas(kolom: str) -> tuple[float, float]:
    step = LANGKAH[kolom]
    bawah = math.floor(float(data[kolom].min()) / step) * step
    atas = math.ceil(float(data[kolom].max()) / step) * step
    return bawah, atas


def _tengah(kolom: str) -> float:
    """Nilai awal = median data dibulatkan ke langkah terdekat."""
    step = LANGKAH[kolom]
    return round(float(data[kolom].median()) / step) * step


tipe_awal = str(data["Type"].mode().iloc[0])
nilai_awal = {k: _tengah(k) for k in ui.SENSOR_KOLOM}

kiri, kanan = st.columns([1.05, 0.95], gap="large")
with kiri:
    ui.seksi(
        "Input parameter sensor",
        "Skenario uji manual — bukan mesin dari data simulasi, sehingga tidak ada status aktual sebagai pembanding.",
    )
    with st.form("form_uji_model"):
        baris1 = st.columns(2, gap="small")
        with baris1[0]:
            tipe = st.selectbox("Type", ["L", "M", "H"], index=["L", "M", "H"].index(tipe_awal), key="uji_type")
        with baris1[1]:
            bawah, atas = _batas("Rotational speed")
            speed = st.number_input(
                "Kecepatan rotasi (rpm)", min_value=int(bawah), max_value=int(atas),
                value=int(nilai_awal["Rotational speed"]), step=int(LANGKAH["Rotational speed"]),
                format="%d", key="uji_speed",
            )

        baris2 = st.columns(2, gap="small")
        with baris2[0]:
            bawah, atas = _batas("Air temperature")
            air = st.number_input(
                "Suhu udara (K)", min_value=float(bawah), max_value=float(atas),
                value=float(nilai_awal["Air temperature"]), step=float(LANGKAH["Air temperature"]),
                format=FORMAT["Air temperature"], key="uji_air",
            )
        with baris2[1]:
            bawah, atas = _batas("Torque")
            torsi = st.number_input(
                "Torsi (Nm)", min_value=float(bawah), max_value=float(atas),
                value=float(nilai_awal["Torque"]), step=float(LANGKAH["Torque"]),
                format=FORMAT["Torque"], key="uji_torque",
            )

        baris3 = st.columns(2, gap="small")
        with baris3[0]:
            bawah, atas = _batas("Process temperature")
            proses = st.number_input(
                "Suhu proses (K)", min_value=float(bawah), max_value=float(atas),
                value=float(nilai_awal["Process temperature"]), step=float(LANGKAH["Process temperature"]),
                format=FORMAT["Process temperature"], key="uji_process",
            )
        with baris3[1]:
            bawah, atas = _batas("Tool wear")
            wear = st.number_input(
                "Keausan alat (min)", min_value=int(bawah), max_value=int(atas),
                value=int(nilai_awal["Tool wear"]), step=int(LANGKAH["Tool wear"]),
                format="%d", key="uji_wear",
            )

        dikirim = st.form_submit_button("Prediksi Status Mesin", type="primary", width="stretch")

with kanan:
    ui.seksi("Hasil prediksi")
    tempat_hasil = st.empty()

if dikirim:
    masukan = {
        "Type": tipe,
        "Air temperature": float(air),
        "Process temperature": float(proses),
        "Rotational speed": int(speed),
        "Torque": float(torsi),
        "Tool wear": int(wear),
    }
    x = pd.DataFrame([masukan])[ui.FITUR]
    st.session_state["uji_masukan"] = masukan
    st.session_state["uji_skor"] = float(model.predict_proba(x)[:, 1][0])

with tempat_hasil.container():
    if "uji_skor" not in st.session_state:
        st.info("Atur nilai sensor di sebelah kiri, lalu klik **Prediksi Status Mesin** untuk melihat skor risiko.")
    else:
        skor = float(st.session_state["uji_skor"])
        status = ui.status_dari_skor(skor, aw, ab)
        ui.tampilkan(ui.fig_gauge(skor, aw, ab, tinggi=300))
        st.markdown(
            '<div class="baris-pil">' + ui.html_pil(f"Status skor: {status}", ui.WARNA[status]) + "</div>",
            unsafe_allow_html=True,
        )
        st.markdown(
            f'<div class="baris-skor">Skor risiko <span class="tebal">{ui.fmt(skor, 3)}</span>'
            f'<span class="panah">·</span>{ui.fmt_persen(skor, 2)}% peluang kelas gagal menurut model</div>',
            unsafe_allow_html=True,
        )
        st.caption(
            f"Skor risiko adalah keluaran mentah model {terpilih} pada skala 0–1. Status mengikuti ambang sidebar "
            f"(Waspada ≥ {ui.fmt(aw, 2)}, Bahaya ≥ {ui.fmt(ab, 2)})."
        )

# --- Ringkasan perbandingan model (angka dari artifact JSON) ---
ui.seksi("Ringkasan perbandingan model", f"Model aktif yang dipakai untuk prediksi: {terpilih}. Angka = evaluasi akhir di data uji.")
baris_model = []
for nama, c in cv.items():
    if nama == "model_terpilih":
        continue
    u = ev["model"][nama]
    baris_model.append(
        {
            "Model": nama,
            "Akurasi": u["akurasi"],
            "Presisi": u["presisi"],
            "Recall": u["recall"],
            "F1": u["f1"],
            "AUC-ROC": u["auc_roc"],
            "Aktif": "Ya" if nama == terpilih else "—",
        }
    )
tabel_model = pd.DataFrame(baris_model).sort_values("F1", ascending=False).reset_index(drop=True)
konfig_model = {
    k: st.column_config.NumberColumn(k, format="%.4f")
    for k in tabel_model.columns
    if k not in ("Model", "Aktif")
}
st.dataframe(tabel_model, hide_index=True, width="stretch", column_config=konfig_model)
st.caption(
    f"Kriteria pemilihan: {ev['criteria']}. Form di atas memakai pipeline {terpilih} yang tersimpan di models/model_terpilih.joblib."
)
