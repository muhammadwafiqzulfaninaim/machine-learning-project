"""Halaman Performa Model: tabel perbandingan, confusion matrix, ROC, permutation importance."""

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
ev = ui.muat_evaluasi()
cv = ui.muat_cv()
terpilih = ev["model_terpilih"]

n_model = len([k for k in cv if k != "model_terpilih"])
n_fold = len(cv[terpilih]["f1_per_fold"])
ui.judul(
    "Performa Model",
    f"Perbandingan {n_model} model dengan F1 {n_fold}-fold cross-validation di data latih, lalu evaluasi akhir satu kali di {ui.fmt_ribuan(ev['jumlah_baris_uji'])} baris data uji.",
)

# --- Kartu utama model terpilih (semua angka dari artifact JSON) ---
kols = st.columns(4, gap="medium")
with kols[0]:
    ui.kartu_metrik("Model terpilih", terpilih, "dipilih dari data latih", kelas_nilai="teks")
with kols[1]:
    ui.kartu_metrik("F1 5-fold CV", ui.fmt(cv[terpilih]["f1_rata"], 4),
                    f"± {ui.fmt(cv[terpilih]['f1_std'], 4)} · data latih")
with kols[2]:
    ui.kartu_metrik("F1 data uji", ui.fmt(ev["model"][terpilih]["f1"], 4), "data uji · evaluasi akhir")
with kols[3]:
    ui.kartu_metrik("AUC-ROC data uji", ui.fmt(ev["model"][terpilih]["auc_roc"], 4), "model terpilih")

# --- Tabel perbandingan ---
ui.seksi("Tabel perbandingan", "Diurutkan dari F1 CV tertinggi. Kolom 'Terpilih' menandai model yang dipakai dashboard.")
baris = []
for nama, c in cv.items():
    if nama == "model_terpilih":
        continue
    u = ev["model"][nama]
    baris.append(
        {
            "Model": nama,
            "F1 CV rata-rata": c["f1_rata"],
            "F1 CV std": c["f1_std"],
            "Akurasi (uji)": u["akurasi"],
            "Presisi (uji)": u["presisi"],
            "Recall (uji)": u["recall"],
            "F1 (uji)": u["f1"],
            "AUC-ROC (uji)": u["auc_roc"],
            "Terpilih": "Ya" if nama == terpilih else "—",
        }
    )
tabel = pd.DataFrame(baris).sort_values("F1 CV rata-rata", ascending=False).reset_index(drop=True)
konfig = {
    k: st.column_config.NumberColumn(k, format="%.4f")
    for k in tabel.columns
    if k not in ("Model", "Terpilih")
}
st.dataframe(tabel, hide_index=True, width="stretch", column_config=konfig)
st.caption(
    f"Kriteria pemilihan: {ev['criteria']}. Data uji tidak dipakai untuk memilih model — hanya untuk evaluasi akhir."
)

# --- Confusion matrix & ROC model terpilih ---
kiri, kanan = st.columns(2, gap="large")
with kiri:
    ui.seksi("Confusion matrix (data uji)", f"Model terpilih: {terpilih}. Dinormalkan per baris aktual.")
    ui.tampilkan(ui.fig_confusion(ev["model"][terpilih]["confusion_matrix"], tinggi=340))
with kanan:
    ui.seksi("Kurva ROC (data uji)", f"AUC-ROC = {ui.fmt(ev['model'][terpilih]['auc_roc'], 4)}.")
    ui.tampilkan(ui.fig_roc(ev["model"][terpilih]["roc"], ev["model"][terpilih]["auc_roc"], tinggi=340))

# --- Permutation importance ---
ui.seksi(
    "Permutation importance (data uji)",
    "Seberapa turun F1 ketika satu fitur diacak: makin panjang batangnya, makin penting fitur itu bagi model.",
)
ui.tampilkan(ui.fig_importance(ev["permutation_importance"], ev.get("permutation_importance_std"), tinggi=340))
st.caption(
    f"Batang = rata-rata penurunan F1; garis = simpangan baku; {ev['permutation_n_repeats']} pengulangan pada data uji."
)
st.caption(f"Hasil dihitung dan disimpan oleh src/train.py ({ev['waktu_pelatihan']}).")
