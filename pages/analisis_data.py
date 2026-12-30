"""Halaman Analisis Data: proporsi kelas dan perbandingan sensor normal vs gagal."""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src import ui

aw, ab = ui.sidebar_pengaturan()
df = ui.muat_semua_data()
total = len(df)
n1 = int(df[ui.TARGET].sum())
n0 = total - n1

ui.judul(
    "Analisis Data",
    f"Proporsi kelas target dan perbandingan nilai sensor antara mesin normal dan mesin gagal pada {ui.fmt_ribuan(total)} baris data.",
)

# --- Kartu ringkas: total, dua kelas (dengan label teks), rasio ---
kols = st.columns(4, gap="medium")
with kols[0]:
    ui.kartu_metrik("Total baris", ui.fmt_ribuan(total), f"{df.shape[1] - 1} fitur: Type + 5 sensor")
with kols[1]:
    ui.kartu_metrik("Tidak gagal", ui.fmt_ribuan(n0), f"{ui.fmt_persen(n0 / total)}% dari data", warna=ui.HIJAU, titik=True)
with kols[2]:
    ui.kartu_metrik("Gagal", ui.fmt_ribuan(n1), f"{ui.fmt_persen(n1 / total)}% dari data", warna=ui.MERAH, titik=True)
with kols[3]:
    ui.kartu_metrik("Rasio kelas", f"1 : {ui.fmt(n0 / n1, 1)}", "tidak gagal : gagal")

# --- Proporsi kelas ---
ui.seksi("Proporsi kelas target")
kiri, kanan = st.columns([1.05, 0.95], gap="large")
with kiri:
    ui.tampilkan(ui.fig_donat_kelas(df))
with kanan:
    ringkas = pd.DataFrame(
        {
            "Kelas": ["Tidak gagal", "Gagal"],
            "Jumlah baris": [ui.fmt_ribuan(n0), ui.fmt_ribuan(n1)],
            "Proporsi": [f"{ui.fmt_persen(n0 / total)}%", f"{ui.fmt_persen(n1 / total)}%"],
        }
    )
    st.dataframe(ringkas, hide_index=True, width="stretch")
    st.caption(
        "Kelas gagal jauh lebih sedikit daripada kelas tidak gagal, sehingga akurasi saja menyesatkan; "
        "F1 dipakai sebagai kriteria pemilihan model dan sebagai metrik utama."
    )

# --- Perbandingan sensor: normal vs gagal ---
ui.seksi("Perbandingan sensor: mesin normal vs gagal")
ui.tampilkan(ui.fig_beda_sensor(df))
st.caption(
    "Kotak = sebaran nilai sensor; garis di dalam kotak = median; garis putus-putus = rata-rata; titik = outlier. "
    "Hijau: tidak gagal, merah: gagal."
)

# --- Korelasi + temuan yang dihitung dari data ---
def temuan_utama(data: pd.DataFrame) -> list[str]:
    """Temuan dihitung langsung dari data (tidak ada angka yang ditulis manual)."""
    jumlah = len(data)
    gagal = int(data[ui.TARGET].sum())
    normal = jumlah - gagal
    hasil = [
        f"Kelas gagal hanya {ui.fmt_persen(gagal / jumlah)}% "
        f"({ui.fmt_ribuan(gagal)} dari {ui.fmt_ribuan(jumlah)} baris); F1 lebih tepat daripada akurasi."
    ]
    rerata = data.groupby(ui.TARGET)[ui.SENSOR_KOLOM].mean()
    simpangan = data.loc[data[ui.TARGET] == 0, ui.SENSOR_KOLOM].std()
    selisih = ((rerata.loc[1] - rerata.loc[0]) / simpangan).abs().sort_values(ascending=False)
    peta = {k: (nama, satuan) for k, nama, satuan in ui.SENSOR}
    for k in selisih.index[:3]:
        nama, satuan = peta[k]
        hasil.append(
            f"{nama}: rata-rata {ui.fmt(rerata.loc[1, k], 1)} {satuan} saat gagal, "
            f"dibanding {ui.fmt(rerata.loc[0, k], 1)} {satuan} saat tidak gagal."
        )
    korelasi = data[ui.SENSOR_KOLOM + [ui.TARGET]].corr()
    terkuat = korelasi[ui.TARGET].drop(ui.TARGET).abs().idxmax()
    nama, _ = peta[terkuat]
    hasil.append(
        f"Hubungan linear terkuat dengan kegagalan: {nama} (r = {ui.fmt(korelasi.loc[terkuat, ui.TARGET], 2)})."
    )
    return hasil


ui.seksi("Korelasi sensor dengan kegagalan")
kiri, kanan = st.columns([1.15, 0.85], gap="large")
with kiri:
    ui.tampilkan(ui.fig_korelasi(df))
    st.caption("Warna = kekuatan hubungan (|r|); angka = r bertanda. Warna gelap berarti hubungan lemah.")
with kanan:
    ui.seksi("Temuan utama")
    st.markdown(
        '<ul class="temuan">' + "".join(f"<li>{t}</li>" for t in temuan_utama(df)) + "</ul>",
        unsafe_allow_html=True,
    )
