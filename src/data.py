"""Modul data: mengunduh dataset asli AI4I 2020 (UCI id 601) dan menyiapkan DataFrame.

Prinsip: hanya mengambil file ASLI dari UCI. Jika unduhan gagal atau validasi
gagal, fungsi load_data() melempar exception — proyek tidak membuat data
pengganti.
"""

from __future__ import annotations

import gzip
import shutil
import urllib.request
from pathlib import Path

import pandas as pd

# Lokasi file di proyek
DATA_DIR = Path(__file__).resolve().parent.parent / "data"
RAW_CSV = DATA_DIR / "ai4i2020.csv"
RAW_GZ = DATA_DIR / "ai4i2020.csv.gz"

# URL asli dari UCI Machine Learning Repository (dataset id 601)
PRIMARY_URL = "https://archive.ics.uci.edu/ml/machine-learning-databases/00601/ai4i2020.csv"
BACKUP_URL = "https://archive.ics.uci.edu/ml/machine-learning-databases/00601/ai4i2020.csv.gz"

# Kolom yang harus DIBUANG sesuai spesifikasi
COLUMNS_TO_DROP = ["UDI", "Product ID", "TWF", "HDF", "PWF", "OSF", "RNF"]
TARGET = "Machine failure"
# Di file asli UCI, nama sensor diberi satuan; kita samakan ke nama pendek.
UNIT_RENAME = {
    "Air temperature [K]": "Air temperature",
    "Process temperature [K]": "Process temperature",
    "Rotational speed [rpm]": "Rotational speed",
    "Torque [Nm]": "Torque",
    "Tool wear [min]": "Tool wear",
}
FEATURES = ["Type", "Air temperature", "Process temperature", "Rotational speed", "Torque", "Tool wear"]

EXPECTED_ROWS = 10_000
EXPECTED_COLS = 14


def _download(url: str, tujuan: Path) -> None:
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=120) as resp, open(tujuan, "wb") as f:
        shutil.copyfileobj(resp, f)


def download_raw() -> Path:
    """Unduh dataset ASLI dari UCI. Kembalikan path file yang tersimpan.

    Melempar exception jika semua sumber gagal — pemanggil harus berhenti
    dan memberitahu pengguna (jangan membuat data pengganti).
    """
    if RAW_CSV.exists():
        return RAW_CSV
    if RAW_GZ.exists():
        return RAW_GZ
    DATA_DIR.mkdir(parents=True, exist_ok=True)

    errors = []
    # Sumber utama: CSV polos
    try:
        _download(PRIMARY_URL, RAW_CSV)
        return RAW_CSV
    except Exception as exc:  # noqa: BLE001 - kumpulkan pesan untuk dilaporkan
        errors.append(f"{PRIMARY_URL}: {exc}")
        RAW_CSV.unlink(missing_ok=True)

    # Sumber cadangan: file gzip yang sama (tetap file asli UCI)
    try:
        _download(BACKUP_URL, RAW_GZ)
        return RAW_GZ
    except Exception as exc:  # noqa: BLE001
        errors.append(f"{BACKUP_URL}: {exc}")
        RAW_GZ.unlink(missing_ok=True)

    raise RuntimeError(
        "Unduhan dataset ASLI (AI4I 2020, UCI id 601) gagal dari semua sumber:\n  "
        + "\n  ".join(errors)
    )


def _baca_raw() -> pd.DataFrame:
    """Baca file mentah (csv atau csv.gz) dengan header yang benar.

    encoding="utf-8-sig" untuk membuang BOM agar nama kolom "UDI" bersih.
    Nama sensor bernama satuan disamakan ke nama pendek (UNIT_RENAME).
    """
    if RAW_CSV.exists():
        df = pd.read_csv(RAW_CSV, header=0, encoding="utf-8-sig")
    elif RAW_GZ.exists():
        df = pd.read_csv(RAW_GZ, header=0, compression="gzip", encoding="utf-8-sig")
    else:
        raise FileNotFoundError("File mentah tidak ada. Jalankan download_raw() dulu.")
    return df.rename(columns=UNIT_RENAME)


def validasi() -> None:
    """Pastikan file mentah adalah dataset AI4I 2020 yang utuh.

    Melempar exception jika struktur tidak sesuai, supaya kita tidak
    lanjut melatih model dengan data yang salah.
    """
    df = _baca_raw()
    if len(df) != EXPECTED_ROWS:
        raise ValueError(f"Jumlah baris {len(df)}, seharusnya {EXPECTED_ROWS}.")
    if len(df.columns) != EXPECTED_COLS:
        raise ValueError(f"Jumlah kolom {len(df.columns)}, seharusnya {EXPECTED_COLS}.")
    wajib = COLUMNS_TO_DROP + [TARGET]
    hilang = set(wajib) - set(df.columns)
    if hilang:
        raise ValueError(f"Kolom wajib tidak ada: {sorted(hilang)}")
    if df[COLUMNS_TO_DROP + [TARGET]].isna().any().any():
        raise ValueError("Ada nilai hilang pada kolom kunci.")
    if not set(df[TARGET].unique()) <= {0, 1}:
        raise ValueError(f"Nilai target tidak binary: {sorted(df[TARGET].unique())}")
    if set(df["Type"].unique()) != {"L", "M", "H"}:
        raise ValueError(f"Nilai Type tidak sesuai: {sorted(df['Type'].unique())}")


def load_data() -> pd.DataFrame:
    """Kembalikan DataFrame siap olah: target + 6 fitur.

    Langkah: unduh (jika belum ada) -> validasi -> buang 7 kolom yang tidak
    dipakai (UDI, Product ID, TWF, HDF, PWF, OSF, RNF).
    """
    download_raw()
    validasi()
    df = _baca_raw()[FEATURES + [TARGET]].copy()
    df["Type"] = df["Type"].astype("category")
    return df


if __name__ == "__main__":
    df = load_data()
    print("Bentuk data :", df.shape)
    print("\n5 baris pertama:")
    print(df.head().to_string(index=False))
    print("\nJumlah baris per target:")
    print(df[TARGET].value_counts().sort_index().to_string())
    print("\nJumlah baris per Type:")
    print(df["Type"].value_counts().sort_index().to_string())
