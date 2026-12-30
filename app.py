"""Entry point aplikasi Streamlit + halaman Ruang Kontrol.

Jalankan:  streamlit run app.py
Navigasi sidebar dibentuk oleh st.navigation dengan judul berbahasa Indonesia:
Ruang Kontrol (halaman ini), Detail Mesin, Uji Model, Analisis Data, Performa Model.
"""

from __future__ import annotations

import sys
from pathlib import Path

import streamlit as st

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src import ui

st.set_page_config(page_title="Deteksi Kerusakan Mesin", layout="wide", initial_sidebar_state="expanded")
ui.inject_css()


def halaman_ruang_kontrol() -> None:
    aw, ab = ui.sidebar_pengaturan()
    d, konfig = ui.siapkan_tabel(ui.muat_uji(), aw, ab)
    ev = ui.muat_evaluasi()
    total = len(d)
    ui.judul(
        "Ruang Kontrol",
        f"Ringkasan kondisi {ui.fmt_ribuan(total)} mesin dari baris data uji (data simulasi), diurutkan dari skor risiko tertinggi.",
    )

    # --- Kartu status: Aman / Waspada / Bahaya (warna + label teks + jumlah) ---
    for kol, nama in zip(st.columns(3, gap="medium"), ("Aman", "Waspada", "Bahaya")):
        with kol:
            ui.kartu_status(nama, int((d["Status"] == nama).sum()), total)
    st.markdown(
        f'<div class="baris-skor">Ambang aktif: <span class="tebal">Waspada ≥ {ui.fmt(aw, 2)}</span>'
        f'<span class="panah">·</span><span class="tebal">Bahaya ≥ {ui.fmt(ab, 2)}</span>'
        f'<span class="panah">·</span>dapat diubah di sidebar.</div>',
        unsafe_allow_html=True,
    )

    # --- Filter Type + jumlah baris + tabel terurut dari risiko tertinggi ---
    ui.seksi("Daftar mesin", "Terurut dari skor risiko tertinggi. Baris data uji dipakai sebagai data simulasi mesin.")
    kiri, kanan = st.columns([3, 1], vertical_alignment="bottom")
    pilihan_type = kiri.multiselect("Filter Type", ["L", "M", "H"], default=["L", "M", "H"], key="filter_type_rc")
    pilihan_jumlah = kanan.selectbox(
        "Baris ditampilkan", ["25 teratas", "50 teratas", "100 teratas", "Semua"], index=0, key="jumlah_rc"
    )
    batas = {"25 teratas": 25, "50 teratas": 50, "100 teratas": 100, "Semua": total}[pilihan_jumlah]

    tampil = d[d["Type"].isin(pilihan_type)]
    if not pilihan_type:
        st.info("Belum ada Type yang dipilih. Pilih minimal satu Type agar tabel mesin terisi.")
    elif tampil.empty:
        st.info("Tidak ada mesin dari Type yang dipilih pada data simulasi.")
    else:
        tampil = tampil.head(batas)
        st.dataframe(
            tampil[ui.KOLOM_TAMPIL],
            column_config=konfig,
            hide_index=True,
            width="stretch",
            height=min(770, 44 + 34 * len(tampil)),
        )

    st.caption(
        f"Data simulasi — {ui.fmt_ribuan(total)} baris data uji dipakai sebagai mesin simulasi. Skor risiko adalah keluaran model "
        f"{ev['model_terpilih']} pada skala 0–1; status mengikuti ambang di sidebar "
        f"(Waspada ≥ {ui.fmt(aw, 2)}, Bahaya ≥ {ui.fmt(ab, 2)})."
    )


halaman = st.navigation(
    [
        st.Page(halaman_ruang_kontrol, title="Ruang Kontrol", default=True),
        st.Page("pages/detail_mesin.py", title="Detail Mesin", url_path="detail-mesin"),
        st.Page("pages/uji_model.py", title="Uji Model", url_path="uji-model"),
        st.Page("pages/analisis_data.py", title="Analisis Data", url_path="analisis-data"),
        st.Page("pages/performa_model.py", title="Performa Model", url_path="performa-model"),
    ]
)
halaman.run()
