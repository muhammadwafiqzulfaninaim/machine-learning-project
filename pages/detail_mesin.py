"""Halaman Detail Mesin: nilai sensor, gauge skor risiko, slider 'bagaimana jika'."""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src import ui

# (kolom data, nama tampil, satuan, rentang geser dari nilai asli, langkah, format slider)
GESER = [
    ("Air temperature", "Suhu udara", "K", 5.0, 0.5, "%.1f K"),
    ("Process temperature", "Suhu proses", "K", 5.0, 0.5, "%.1f K"),
    ("Rotational speed", "Kecepatan rotasi", "rpm", 300, 10, "%d rpm"),
    ("Torque", "Torsi", "Nm", 30.0, 1.0, "%.1f Nm"),
    ("Tool wear", "Keausan alat", "min", 100, 5, "%d min"),
]

aw, ab = ui.sidebar_pengaturan()
ui.judul(
    "Detail Mesin",
    "Nilai sensor satu mesin simulasi beserta skor risikonya; geser slider untuk menguji skenario 'bagaimana jika'.",
)

d, _ = ui.siapkan_tabel(ui.muat_uji(), aw, ab)  # sudah terurut dari skor tertinggi
model = ui.muat_model()


def label_pilihan(idm: str) -> str:
    b = d.loc[d["id_mesin"] == idm].iloc[0]
    return f"{idm} · Type {b['Type']} · skor {ui.fmt(b['skor_risiko'], 3)} · {ui.status_dari_skor(b['skor_risiko'], aw, ab)}"


kiri, kanan = st.columns([2.2, 1.3], vertical_alignment="bottom")
id_mesin = kiri.selectbox(
    "Pilih mesin (data simulasi)", d["id_mesin"].tolist(), format_func=label_pilihan, key="mesin_dipilih_dm"
)
baris = d.loc[d["id_mesin"] == id_mesin].iloc[0]
gagal_aktual = int(baris[ui.TARGET]) == 1
with kanan:
    st.markdown(
        '<div class="baris-pil">'
        + ui.html_pil("Data simulasi")
        + ui.html_pil("Status aktual: gagal" if gagal_aktual else "Status aktual: tidak gagal",
                      ui.MERAH if gagal_aktual else ui.HIJAU)
        + "</div>",
        unsafe_allow_html=True,
    )

# --- Kolom kiri: tabel sensor. Kolom kanan: gauge (diisi ulang setelah slider dihitung) ---
kiri, kanan = st.columns([1.05, 0.95], gap="large")
with kiri:
    ui.seksi("Nilai sensor", "Nilai asli mesin ini pada data simulasi.")
    st.markdown(ui.html_tabel_sensor(baris), unsafe_allow_html=True)
with kanan:
    ui.seksi("Skor risiko")
    tempat_skor = st.empty()

# --- Slider 'bagaimana jika' ---
ui.seksi(
    "Bagaimana jika",
    "Geser nilai sensor dari kondisi aslinya; skor risiko dihitung ulang langsung oleh model — data simulasi tidak diubah.",
)


def _kembalikan() -> None:
    """Callback tombol reset: hapus nilai slider mesin ini agar kembali ke nilai asli."""
    kunci_mesin = st.session_state.get("mesin_dipilih_dm", d["id_mesin"].iloc[0])
    for k, *_ in GESER:
        st.session_state.pop(f"wi_{kunci_mesin}_{k}", None)


kolom = st.columns(5, gap="small")
nilai_baru: dict[str, float | int] = {}
for kol, (k, nama, satuan, rentang, langkah, format_slider) in zip(kolom, GESER):
    asli = float(baris[k])
    kunci = f"wi_{id_mesin}_{k}"
    if satuan in ("rpm", "min"):  # slider bilangan bulat
        bawah = int(round(asli - rentang))
        if k == "Tool wear":
            bawah = max(0, bawah)
        nilai_baru[k] = kol.slider(
            f"{nama} ({satuan})", bawah, int(round(asli + rentang)), int(round(asli)), int(langkah),
            format=format_slider, key=kunci,
        )
    else:  # slider desimal
        nilai_baru[k] = kol.slider(
            f"{nama} ({satuan})", asli - rentang, asli + rentang, asli, float(langkah),
            format=format_slider, key=kunci,
        )
st.button("Kembalikan ke nilai asli", key=f"reset_{id_mesin}", on_click=_kembalikan)

# --- Hitung ulang skor: kondisi asli vs kondisi slider ---
x_asli = pd.DataFrame([{"Type": baris["Type"], **{k: float(baris[k]) for k in ui.SENSOR_KOLOM}}])[ui.FITUR]
x_baru = pd.DataFrame([{"Type": baris["Type"], **nilai_baru}])[ui.FITUR]
pred_asli = model.predict_proba(x_asli)[:, 1]
pred_baru = model.predict_proba(x_baru)[:, 1]
skor_asli = float(pred_asli[0])
skor_baru = float(pred_baru[0])
status_asli = ui.status_dari_skor(skor_asli, aw, ab)
status_baru = ui.status_dari_skor(skor_baru, aw, ab)

with tempat_skor.container():
    ui.tampilkan(ui.fig_gauge(skor_baru, aw, ab, tinggi=300))
    if status_asli == status_baru:
        pil = ui.html_pil(f"Status skor: {status_baru}", ui.WARNA[status_baru])
    else:
        pil = (
            ui.html_pil(status_asli, ui.WARNA[status_asli])
            + '<span class="panah">→</span>'
            + ui.html_pil(status_baru, ui.WARNA[status_baru])
        )
    st.markdown('<div class="baris-pil">' + pil + "</div>", unsafe_allow_html=True)
    st.markdown(
        f'<div class="baris-skor">Skor asli <span class="tebal">{ui.fmt(skor_asli, 3)}</span>'
        f'<span class="panah">→</span>sekarang <span class="tebal">{ui.fmt(skor_baru, 3)}</span>'
        f'<span class="panah">·</span>perubahan <span class="tebal">{ui.fmt_tanda(skor_baru - skor_asli)}</span></div>',
        unsafe_allow_html=True,
    )
