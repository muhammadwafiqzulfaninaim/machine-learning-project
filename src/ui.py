"""Komponen UI bersama untuk keempat halaman dashboard.

Isi modul ini:
  - palet & CSS tema industrial gelap (satu warna aksen: oranye),
  - kartu status/metrik, pil status, judul halaman,
  - tabel mesin simulasi, gauge skor risiko,
  - grafik Plotly dengan SATU gaya (fungsi `_rapikan` + `tampilkan`),
  - pemuat artifact (joblib, JSON, CSV) dan sidebar pengaturan.
"""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

ROOT = Path(__file__).resolve().parent.parent
MODEL_DIR = ROOT / "models"

# ---------------------------------------------------------------------------
# Palet: satu warna aksen (oranye). Hijau/kuning/merah HANYA untuk status.
# ---------------------------------------------------------------------------
AKSEN = "#ff7a1a"
LATAR = "#0f1318"
PANEL = "#171c25"
PANEL2 = "#212936"
GARIS = "#27303d"
TEKS = "#e8edf4"
PUDAR = "#94a1b3"
HIJAU = "#35c876"   # status Aman
KUNING = "#f2c53d"  # status Waspada
MERAH = "#f0524f"   # status Bahaya
WARNA = {"Aman": HIJAU, "Waspada": KUNING, "Bahaya": MERAH}
FONT = "'Source Sans', 'Source Sans 3', 'Segoe UI', 'Helvetica Neue', 'Liberation Sans', Arial, sans-serif"

# Ambang default (dapat diubah lewat slider di sidebar)
AMBANG_WASPADA = 0.30
AMBANG_BAHAYA = 0.70

TARGET = "Machine failure"
SENSOR = [
    ("Air temperature", "Suhu udara", "K"),
    ("Process temperature", "Suhu proses", "K"),
    ("Rotational speed", "Kecepatan rotasi", "rpm"),
    ("Torque", "Torsi", "Nm"),
    ("Tool wear", "Keausan alat", "min"),
]
SENSOR_KOLOM = [k for k, _, _ in SENSOR]
FITUR = ["Type"] + SENSOR_KOLOM
NAMA_FITUR = {"Type": "Type", "Air temperature": "Suhu udara", "Process temperature": "Suhu proses",
              "Rotational speed": "Kecepatan rotasi", "Torque": "Torsi", "Tool wear": "Keausan alat"}

# ---------------------------------------------------------------------------
# CSS
# ---------------------------------------------------------------------------
CSS = """
<style>
.block-container { padding-top: 3.9rem; padding-bottom: 3rem; max-width: 1380px; }
[data-testid="stHeader"] { background: rgba(15, 19, 24, 0.88); }
[data-testid="stDecoration"] { display: none; }
[data-testid="stSidebar"] { background: #131821; border-right: 1px solid #222a35; }
[data-testid="stSidebarNav"] a { border-radius: 7px; }
[data-testid="stSidebarNav"] a:hover { background: rgba(255, 122, 26, 0.08); }

.judul-hal { font-family: FONT; font-size: 30px; font-weight: 700; letter-spacing: -0.015em;
             color: #f3f6fa; line-height: 1.15; }
.kalimat-hal { font-family: FONT; font-size: 15px; color: #94a1b3; margin-top: 6px; }
.kepala-hal { margin: 0 0 20px 0; }
.seksi { font-family: FONT; font-size: 12.5px; font-weight: 650; letter-spacing: 0.12em;
         text-transform: uppercase; color: #9aa7b9; margin: 26px 0 4px 0; }
.seksi-note { font-family: FONT; font-size: 13px; color: #7f8da1; margin-bottom: 10px; }

.kartu { position: relative; background: #171c25; border: 1px solid #262f3c; border-radius: 10px;
         padding: 16px 18px 14px 20px; overflow: hidden; }
.kartu::before { content: ""; position: absolute; left: 0; top: 0; bottom: 0; width: 3px;
                 background: var(--warna, #ff7a1a); }
.kartu-label { font-family: FONT; font-size: 12px; letter-spacing: 0.09em; text-transform: uppercase;
               color: #94a1b3; font-weight: 600; display: flex; align-items: center; gap: 8px; }
.titik { width: 9px; height: 9px; border-radius: 50%; display: inline-block; flex: none; }
.kartu-nilai { font-family: FONT; font-size: 34px; font-weight: 700; color: #f3f6fa; line-height: 1.1;
               margin-top: 8px; font-variant-numeric: tabular-nums; }
.kartu-nilai.teks { font-size: 15px; line-height: 1.25; padding: 16px 0 10px 0; overflow-wrap: normal; }
.kartu-sub { font-family: FONT; font-size: 12.5px; color: #94a1b3; margin-top: 4px; }
.kartu-bar { height: 3px; border-radius: 2px; background: #252d3a; margin-top: 12px; }
.kartu-bar > div { height: 100%; border-radius: 2px; background: var(--warna, #ff7a1a); }

.pil { display: inline-flex; align-items: center; gap: 7px; padding: 3px 11px 3px 9px; border-radius: 999px;
       font-family: FONT; font-size: 12.5px; font-weight: 650; border: 1px solid; white-space: nowrap;
       line-height: 1.6; }
.baris-pil { margin: 2px 0 6px 0; }
.baris-pil .pil { margin-right: 4px; }
.baris-skor { font-family: FONT; font-size: 14px; color: #c9d3df; margin-top: 6px; }
.tebal { font-weight: 650; color: #f3f6fa; }
.panah { color: #7f8da1; padding: 0 6px; }

.tabel-sensor { width: 100%; border-collapse: collapse; font-family: FONT; }
.tabel-sensor td { border: none !important; border-bottom: 1px solid #232b37 !important; padding: 10px 4px !important;
                   color: #c9d3df; background: transparent !important; }
.tabel-sensor td.angka { text-align: right; font-weight: 650; color: #f3f6fa; font-variant-numeric: tabular-nums;
                         font-size: 16px; }
.tabel-sensor td.satuan { text-align: left; width: 64px; color: #7f8da1; font-size: 12.5px; padding-left: 6px !important; }
.tabel-sensor tr:last-child td { border-bottom: none !important; }

.sb-judul { font-family: FONT; font-size: 11.5px; font-weight: 650; letter-spacing: 0.12em;
            text-transform: uppercase; color: #7f8da1; margin-bottom: 4px; }
.sb-model { font-family: FONT; font-size: 15px; font-weight: 650; color: #e8edf4; }
.sb-model-sub { font-family: FONT; font-size: 12px; color: #94a1b3; margin-top: 2px; }

.temuan { margin: 0; padding: 0 0 0 18px; font-family: FONT; font-size: 14px; color: #c9d3df; line-height: 1.65; }
.temuan li { margin-bottom: 10px; }
.stButton > button { border-radius: 8px; }
</style>
"""


def inject_css() -> None:
    """Sisipkan CSS bersama (dipanggil sekali per run di app.py).

    "font-family: FONT;" di CSS diganti dengan stack font sungguhan (FONT),
    karena `FONT` hanyalah placeholder di dalam string CSS.
    """
    st.markdown(CSS.replace("font-family: FONT;", f"font-family: {FONT};"), unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# Format angka gaya Indonesia
# ---------------------------------------------------------------------------
def fmt(skor: float, desimal: int = 2) -> str:
    """0.8271 -> '0,83' (pakai koma desimal; nilai sangat kecil jadi '0,00', bukan '-0,00')."""
    if abs(skor) < 0.5 * 10 ** (-desimal):
        skor = 0.0
    return f"{skor:.{desimal}f}".replace(".", ",")


def fmt_ribuan(n: int) -> str:
    """10000 -> '10.000' (pakai titik ribuan)."""
    return f"{int(n):,}".replace(",", ".")


def fmt_persen(x: float, desimal: int = 1) -> str:
    """0.0339 -> '3,4' (tanpa tanda %)."""
    return f"{x * 100:.{desimal}f}".replace(".", ",")


def fmt_tanda(x: float, desimal: int = 3) -> str:
    """+0.123 -> '+0,123'; -0.05 -> '−0,050' (pakai tanda minus rapi)."""
    return f"{x:+.{desimal}f}".replace(".", ",").replace("-", "−")


# ---------------------------------------------------------------------------
# Status (satu-satunya tempat warna hijau/kuning/merah dipakai)
# ---------------------------------------------------------------------------
def status_dari_skor(skor: float, aw: float = AMBANG_WASPADA, ab: float = AMBANG_BAHAYA) -> str:
    """Aman < aw <= Waspada < ab <= Bahaya."""
    if skor >= ab:
        return "Bahaya"
    if skor >= aw:
        return "Waspada"
    return "Aman"


def kelompokkan(skor: pd.Series, aw: float, ab: float) -> pd.Series:
    return skor.map(lambda s: status_dari_skor(float(s), aw, ab))


# ---------------------------------------------------------------------------
# Elemen HTML: judul, seksi, kartu, pil
# ---------------------------------------------------------------------------
def judul(judul_teks: str, kalimat: str) -> None:
    """Judul halaman + satu kalimat penjelasan."""
    st.markdown(
        f'<div class="kepala-hal"><div class="judul-hal">{judul_teks}</div>'
        f'<div class="kalimat-hal">{kalimat}</div></div>',
        unsafe_allow_html=True,
    )


def seksi(teks: str, catatan: str = "") -> None:
    html = f'<div class="seksi">{teks}</div>'
    if catatan:
        html += f'<div class="seksi-note">{catatan}</div>'
    st.markdown(html, unsafe_allow_html=True)


def html_kartu(label: str, nilai: str, sub: str = "", warna: str = AKSEN, titik: bool = False,
               kelas_nilai: str = "") -> str:
    titik_html = f'<span class="titik" style="background:{warna}"></span>' if titik else ""
    sub_html = f'<div class="kartu-sub">{sub}</div>' if sub else ""
    return (
        f'<div class="kartu" style="--warna:{warna}">'
        f'<div class="kartu-label">{titik_html}{label}</div>'
        f'<div class="kartu-nilai {kelas_nilai}">{nilai}</div>'
        f'{sub_html}</div>'
    )


def kartu_status(nama: str, jumlah: int, total: int) -> None:
    """Kartu status Aman/Waspada/Bahaya: titik warna + LABEL TEKS + angka."""
    persen = (jumlah / total * 100) if total else 0.0
    html = html_kartu(
        nama,
        fmt_ribuan(jumlah),
        f"{fmt(persen, 1)}% dari {fmt_ribuan(total)} mesin simulasi",
        warna=WARNA[nama],
        titik=True,
    )
    st.markdown(html, unsafe_allow_html=True)


def kartu_metrik(label: str, nilai: str, sub: str = "", warna: str = AKSEN, titik: bool = False,
                 kelas_nilai: str = "") -> None:
    """Kartu angka untuk KPI (warna default = aksen; titik dipakai untuk kartu kelas/status)."""
    st.markdown(html_kartu(label, nilai, sub, warna=warna, titik=titik, kelas_nilai=kelas_nilai), unsafe_allow_html=True)


def html_pil(teks: str, warna: str = AKSEN) -> str:
    """Pil kecil berwarna dengan label teks (status atau penanda)."""
    return (
        f'<span class="pil" style="color:{warna};border-color:{warna}66;background:{warna}1a">'
        f'<span class="titik" style="background:{warna}"></span>{teks}</span>'
    )


def html_tabel_sensor(baris: pd.Series) -> str:
    """Tabel nilai sensor satu mesin (nama | angka | satuan)."""
    rows = [f'<tr><td>Type</td><td class="angka">{baris["Type"]}</td><td class="satuan">varian</td></tr>']
    for k, nama, satuan in SENSOR:
        v = float(baris[k])
        teks = f"{v:.1f}" if satuan in ("K", "Nm") else f"{v:.0f}"
        rows.append(f'<tr><td>{nama}</td><td class="angka">{teks}</td><td class="satuan">{satuan}</td></tr>')
    return '<table class="tabel-sensor">' + "".join(rows) + "</table>"


# ---------------------------------------------------------------------------
# Pemuat artifact (satu sumber angka untuk semua halaman)
# ---------------------------------------------------------------------------
@st.cache_data(show_spinner=False)
def muat_uji() -> pd.DataFrame:
    """2.000 baris data uji + skor risiko model terpilih (data simulasi mesin)."""
    return pd.read_csv(MODEL_DIR / "data_uji.csv")


@st.cache_data(show_spinner=False)
def muat_evaluasi() -> dict:
    """Metrik evaluasi akhir semua model di data uji + permutation importance."""
    return json.loads((MODEL_DIR / "evaluasi_akhir.json").read_text(encoding="utf-8"))


@st.cache_data(show_spinner=False)
def muat_cv() -> dict:
    """Hasil 5-fold cross-validation F1 di data latih."""
    return json.loads((MODEL_DIR / "hasil_cv.json").read_text(encoding="utf-8"))


@st.cache_resource(show_spinner=False)
def muat_model():
    """Pipeline model terpilih (joblib) untuk simulasi 'bagaimana jika'."""
    return joblib.load(MODEL_DIR / "model_terpilih.joblib")


@st.cache_data(show_spinner=False)
def muat_semua_data() -> pd.DataFrame:
    """10.000 baris dataset asli (untuk halaman Analisis Data)."""
    from src import data as modul_data

    return modul_data.load_data()


# ---------------------------------------------------------------------------
# Sidebar: pengaturan ambang + info model
# ---------------------------------------------------------------------------
def sidebar_pengaturan() -> tuple[float, float]:
    """Slider ambang status + info model. Mengembalikan (ambang_waspada, ambang_bahaya)."""
    ev = muat_evaluasi()
    cv = muat_cv()
    terpilih = ev["model_terpilih"]
    with st.sidebar:
        st.divider()
        st.markdown('<div class="sb-judul">Pengaturan ambang</div>', unsafe_allow_html=True)
        aw = st.slider("Ambang Waspada", 0.05, 0.95, AMBANG_WASPADA, 0.05, key="ambang_waspada", format="%.2f")
        ab = st.slider("Ambang Bahaya", 0.05, 0.95, AMBANG_BAHAYA, 0.05, key="ambang_bahaya", format="%.2f")
        if aw >= ab:
            ab = min(1.0, round(aw + 0.05, 2))
            st.caption(f"Ambang Waspada harus di bawah Ambang Bahaya; untuk tampilan ini Bahaya disesuaikan menjadi {fmt(ab, 2)}.")
        st.divider()
        st.markdown('<div class="sb-judul">Model terpilih</div>', unsafe_allow_html=True)
        st.markdown(
            f'<div class="sb-model">{terpilih}</div>'
            f'<div class="sb-model-sub">F1 5-fold CV (latih) {fmt(cv[terpilih]["f1_rata"], 4)} · '
            f'F1 uji {fmt(ev["model"][terpilih]["f1"], 4)}</div>',
            unsafe_allow_html=True,
        )
        st.divider()
        st.markdown('<div class="sb-judul">Catatan</div>', unsafe_allow_html=True)
        st.caption(
            f"Mesin yang tampil adalah baris data uji ({fmt_ribuan(len(muat_uji()))} baris) — "
            "data simulasi, bukan mesin nyata."
        )
    return float(aw), float(ab)


# ---------------------------------------------------------------------------
# Tabel mesin
# ---------------------------------------------------------------------------
KOLOM_TAMPIL = ["id_mesin", "Type", "Air temperature", "Process temperature", "Rotational speed",
                "Torque", "Tool wear", "skor_risiko", "Status"]


def siapkan_tabel(df: pd.DataFrame, aw: float, ab: float) -> tuple[pd.DataFrame, dict]:
    """Tambah kolom Status, urutkan dari skor risiko tertinggi, siapkan column_config."""
    d = df.copy()
    d["Status"] = kelompokkan(d["skor_risiko"], aw, ab)
    d = d.sort_values("skor_risiko", ascending=False, kind="mergesort").reset_index(drop=True)
    # Lebar kolom diatur agar 9 kolom muat di layar laptop 1280px tanpa scroll horizontal.
    konfig = {
        "id_mesin": st.column_config.TextColumn("Mesin", width=84, help="ID simulasi (data simulasi)"),
        "Type": st.column_config.TextColumn("Type", width=46, help="Varian produk: L / M / H"),
        "Air temperature": st.column_config.NumberColumn("Suhu udara (K)", width=94, format="%.1f"),
        "Process temperature": st.column_config.NumberColumn("Suhu proses (K)", width=94, format="%.1f"),
        "Rotational speed": st.column_config.NumberColumn("Kecepatan (rpm)", width=110, format="%d",
                                                          help="Rotational speed"),
        "Torque": st.column_config.NumberColumn("Torsi (Nm)", width=82, format="%.1f"),
        "Tool wear": st.column_config.NumberColumn("Keausan (min)", width=100, format="%d",
                                                   help="Tool wear — keausan alat potong"),
        "skor_risiko": st.column_config.ProgressColumn("Skor risiko", width=96, min_value=0.0, max_value=1.0,
                                                      format="%.3f"),
        "Status": st.column_config.TextColumn("Status", width=80,
                                              help="Aman < Ambang Waspada ≤ Waspada < Ambang Bahaya ≤ Bahaya"),
    }
    return d, konfig


# ---------------------------------------------------------------------------
# Gaya Plotly tunggal
# ---------------------------------------------------------------------------
def _rapikan(fig: go.Figure, tinggi: int = 360, judul: str | None = None) -> go.Figure:
    """Layout standar semua grafik: latar gelap, grid tipis, font & margin seragam."""
    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="#121821",
        font=dict(family=FONT, size=12, color=TEKS),
        margin=dict(l=8, r=14, t=46 if judul else 18, b=10),
        height=tinggi,
        showlegend=True,
        legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0, font=dict(size=11, color=PUDAR),
                    bgcolor="rgba(0,0,0,0)", title=None),
        hoverlabel=dict(bgcolor=PANEL2, bordercolor=GARIS, font=dict(color=TEKS, size=12, family=FONT)),
    )
    if judul:
        fig.update_layout(title=dict(text=judul, x=0, xanchor="left", font=dict(size=15, color=TEKS, family=FONT)))
    for sumbu in ("xaxis", "yaxis"):
        fig.update_layout({sumbu: dict(
            gridcolor=GARIS, zerolinecolor=GARIS, linecolor=GARIS,
            tickfont=dict(color=PUDAR, size=11), title=dict(font=dict(color=PUDAR, size=12)),
            automargin=True,
        )})
    return fig


def tampilkan(fig: go.Figure) -> None:
    """Tampilkan grafik Plotly dengan gaya yang sama di semua halaman."""
    st.plotly_chart(fig, width="stretch", theme=None, config={"displayModeBar": False})


# ---------------------------------------------------------------------------
# Grafik
# ---------------------------------------------------------------------------
def fig_gauge(skor: float, aw: float, ab: float, tinggi: int = 300) -> go.Figure:
    """Gauge skor risiko 0..1; pita status hijau/kuning/merah + bar & angka berwarna status."""
    warna = WARNA[status_dari_skor(skor, aw, ab)]
    fig = go.Figure(
        go.Indicator(
            mode="gauge+number",
            value=float(skor),
            number={"valueformat": ".2f", "font": {"size": 46, "color": TEKS, "family": FONT}},
            title={"text": "SKOR RISIKO", "font": {"size": 12, "color": PUDAR, "family": FONT}},
            gauge={
                "axis": {
                    "range": [0, 1],
                    "tickvals": [0, aw, ab, 1],
                    "ticktext": ["0", fmt(aw, 2), fmt(ab, 2), "1"],
                    "tickfont": {"size": 11, "color": PUDAR},
                    "tickcolor": PUDAR,
                },
                "bar": {"color": warna, "thickness": 0.20},
                "bgcolor": "#121821",
                "borderwidth": 0,
                "steps": [
                    {"range": [0, aw], "color": "rgba(53,200,118,0.18)"},
                    {"range": [aw, ab], "color": "rgba(242,197,61,0.18)"},
                    {"range": [ab, 1], "color": "rgba(240,82,79,0.24)"},
                ],
            },
        )
    )
    fig.update_layout(
        paper_bgcolor="rgba(0,0,0,0)",
        font={"family": FONT, "color": TEKS},
        height=tinggi,
        margin={"l": 34, "r": 34, "t": 62, "b": 8},
    )
    return fig


def fig_donat_kelas(df: pd.DataFrame) -> go.Figure:
    """Proporsi kelas target: hijau = tidak gagal, merah = gagal (selalu berlabel teks)."""
    n0 = int((df[TARGET] == 0).sum())
    n1 = int((df[TARGET] == 1).sum())
    total = n0 + n1
    teks = [f"Tidak gagal<br>{fmt(n0 / total * 100, 1)}%", f"Gagal<br>{fmt(n1 / total * 100, 1)}%"]
    fig = go.Figure(
        go.Pie(
            labels=["Tidak gagal", "Gagal"],
            values=[n0, n1],
            hole=0.62,
            sort=False,
            direction="clockwise",
            rotation=90,
            marker=dict(colors=[HIJAU, MERAH], line=dict(color=LATAR, width=3)),
            text=teks,
            textinfo="text",
            textposition="outside",
            textfont=dict(size=12, color=TEKS, family=FONT),
            hovertemplate="%{label}: %{value:,} baris (%{percent})<extra></extra>",
        )
    )
    fig.add_annotation(
        text=f"<b style='font-size:24px'>{fmt_ribuan(n0 + n1)}</b><br>"
             f"<span style='font-size:11px;color:{PUDAR}'>baris data</span>",
        showarrow=False,
        font=dict(color=TEKS, family=FONT),
    )
    fig.update_layout(showlegend=False)
    _rapikan(fig, tinggi=330)
    fig.update_layout(showlegend=False, margin=dict(l=44, r=44, t=26, b=26))
    return fig


def fig_beda_sensor(df: pd.DataFrame) -> go.Figure:
    """5 panel boxplot: sebaran tiap sensor untuk mesin tidak gagal vs gagal."""
    fig = make_subplots(rows=2, cols=3, subplot_titles=[f"{nama} ({satuan})" for _, nama, satuan in SENSOR],
                        horizontal_spacing=0.07, vertical_spacing=0.14)
    for i, (kolom, nama, satuan) in enumerate(SENSOR):
        r, c = i // 3 + 1, i % 3 + 1
        for nilai, label, warna in [(0, "Tidak gagal", HIJAU), (1, "Gagal", MERAH)]:
            sub = df.loc[df[TARGET] == nilai, kolom]
            fig.add_trace(
                go.Box(
                    x=[label] * len(sub), y=sub, name=label, legendgroup=label, showlegend=(i == 0),
                    marker=dict(color=warna, size=3),
                    line=dict(color=warna, width=1.4),
                    fillcolor="rgba(53,200,118,0.14)" if nilai == 0 else "rgba(240,82,79,0.16)",
                    boxmean=True, boxpoints="outliers", jitter=0.3, pointpos=0, width=0.45,
                    hovertemplate=f"{label}<br>{nama}: %{{y:.1f}} {satuan}<extra></extra>",
                ),
                row=r, col=c,
            )
    fig.update_xaxes(showticklabels=False, showgrid=False, zeroline=False)
    fig.update_yaxes(showgrid=True)
    for an in fig.layout.annotations:
        an.font = dict(size=12, color=PUDAR, family=FONT)
    _rapikan(fig, tinggi=520)
    fig.update_layout(
        legend=dict(orientation="h", yanchor="top", y=-0.07, x=0.5, xanchor="center", font=dict(size=12, color=TEKS)),
        margin=dict(l=10, r=14, t=48, b=62),
    )
    return fig


def fig_korelasi(df: pd.DataFrame) -> go.Figure:
    """Matriks korelasi (|r| sebagai warna, r bertanda sebagai angka)."""
    kolom = SENSOR_KOLOM + [TARGET]
    mat = df[kolom].corr()
    label = [nama for _, nama, _ in SENSOR] + ["Gagal"]
    teks = [[fmt(mat.iat[i, j], 2) for j in range(len(kolom))] for i in range(len(kolom))]
    fig = go.Figure(
        go.Heatmap(
            z=mat.abs().values, x=label, y=label, zmin=0, zmax=1,
            colorscale=[[0, "#18202b"], [0.35, "#3b2c22"], [0.7, "#9c5220"], [1, AKSEN]],
            text=teks, texttemplate="%{text}", textfont=dict(size=11, color=TEKS, family=FONT),
            xgap=2, ygap=2, showscale=False,
            hovertemplate="%{y} × %{x}<br>|r| = %{z:.2f}<extra></extra>",
        )
    )
    fig.update_yaxes(autorange="reversed")
    _rapikan(fig, tinggi=430)
    fig.update_xaxes(tickangle=-28, showgrid=False, side="bottom")
    fig.update_yaxes(showgrid=False)
    fig.update_layout(margin=dict(l=16, r=10, t=10, b=10))
    return fig


def fig_confusion(cm: list[list[float]], tinggi: int = 330) -> go.Figure:
    """Confusion matrix 2x2 (proporsi per baris aktual, ditampilkan sebagai persen)."""
    z = np.asarray(cm, dtype=float)
    teks = [[f"{fmt(v * 100, 1)}%" for v in row] for row in z]
    fig = go.Figure(
        go.Heatmap(
            z=z,
            x=["Prediksi: tidak gagal", "Prediksi: gagal"],
            y=["Aktual: tidak gagal", "Aktual: gagal"],
            zmin=0, zmax=1, colorscale=[[0, "#18202b"], [1, AKSEN]],
            text=teks, texttemplate="%{text}", textfont=dict(size=15, color=TEKS, family=FONT),
            xgap=3, ygap=3, showscale=False,
            hovertemplate="%{y} → %{x}<br>%{text} dari baris aktual<extra></extra>",
        )
    )
    fig.update_yaxes(autorange="reversed")
    _rapikan(fig, tinggi=tinggi)
    fig.update_xaxes(showgrid=False)
    fig.update_yaxes(showgrid=False)
    return fig


def fig_roc(roc: dict, auc: float, tinggi: int = 330) -> go.Figure:
    """Kurva ROC model (garis oranye) dengan garis acuan diagonal."""
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=[0, 1], y=[0, 1], mode="lines", line=dict(color=PUDAR, width=1.5, dash="dash"),
        name="Acak (AUC 0,50)", hoverinfo="skip",
    ))
    fig.add_trace(go.Scatter(
        x=roc["fpr"], y=roc["tpr"], mode="lines", line=dict(color=AKSEN, width=3),
        fill="tozeroy", fillcolor="rgba(255,122,26,0.08)",
        name=f"Model (AUC {fmt(auc, 3)})",
        hovertemplate="FPR %{x:.3f} · TPR %{y:.3f}<extra></extra>",
    ))
    _rapikan(fig, tinggi=tinggi)
    fig.update_xaxes(title="Tingkat positif palsu (FPR)", range=[0, 1])
    fig.update_yaxes(title="Tingkat positif benar (TPR)", range=[0, 1])
    return fig


def fig_importance(imp: dict, std: dict | None = None, tinggi: int = 340) -> go.Figure:
    """Permutation importance (batang oranye, opsional garis simpangan baku)."""
    kunci = list(imp.keys())[::-1]
    y = [NAMA_FITUR.get(k, k) for k in kunci]
    x = [imp[k] for k in kunci]
    error = None
    if std:
        # urutan simpangan baku disamakan dengan urutan batang
        error = [std[k] for k in kunci]
    fig = go.Figure(go.Bar(
        x=x, y=y, orientation="h",
        marker=dict(color=AKSEN, cornerradius=3),
        error_x=dict(type="data", array=error, color=PUDAR, thickness=1.2, width=5) if error else None,
        hovertemplate="%{y}: %{x:.4f}<extra></extra>",
    ))
    _rapikan(fig, tinggi=tinggi)
    fig.update_layout(showlegend=False)
    fig.update_xaxes(title="Penurunan F1 saat fitur diacak")
    fig.update_yaxes(showgrid=False)
    fig.update_layout(margin=dict(l=8, r=68, t=16, b=10))
    return fig
