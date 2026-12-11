"""CSV loading, constraint validation, and dataset profiling utilities."""

from __future__ import annotations

import csv
import io
import os
from typing import Any

import pandas as pd

MAX_FILE_BYTES = 5 * 1024 * 1024
MAX_ROWS = 5000
MAX_COLS = 30

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

SAMPLE_DATASETS: dict[str, dict[str, str]] = {
    "Iris (150 baris x 5 kolom - Klasifikasi Multikelas & Clustering)": {
        "path": os.path.join(PROJECT_ROOT, "data", "iris_klasifikasi_clustering.csv"),
        "filename": "iris_klasifikasi_clustering.csv",
        "description": "Dataset morfologi bunga Iris (Sepal dan Petal) dengan 3 spesies: setosa, versicolor, virginica.",
        "recommended": "Klasifikasi (target: Species) atau Clustering (4 fitur numerik).",
    },
    "Kelulusan Mahasiswa (200 baris x 5 kolom - Klasifikasi Biner)": {
        "path": os.path.join(PROJECT_ROOT, "data", "kelulusan_mahasiswa_klasifikasi.csv"),
        "filename": "kelulusan_mahasiswa_klasifikasi.csv",
        "description": "Data jam belajar, kehadiran, nilai tugas, jam tidur, dan status kelulusan mahasiswa (0/1).",
        "recommended": "Klasifikasi Biner (target: lulus).",
    },
    "Diabetes Benchmark (442 baris x 11 kolom - Regresi & Clustering)": {
        "path": os.path.join(PROJECT_ROOT, "data", "diabetes_regresi.csv"),
        "filename": "diabetes_regresi.csv",
        "description": "Dataset Efron et al. (2004) berisi 10 prediktor klinis terstandar dan ukuran progresi penyakit.",
        "recommended": "Regresi (target: progression) atau Clustering fitur klinis.",
    },
}


def detect_delimiter(sample_bytes: bytes) -> str:
    """Detect common CSV delimiter from the first few lines."""
    text = sample_bytes[:8192].decode("utf-8-sig", errors="replace")
    lines = [line for line in text.splitlines()[:8] if line.strip()]
    sample = "\n".join(lines)
    if not sample:
        return ","
    try:
        dialect = csv.Sniffer().sniff(sample, delimiters=",;\t|")
        return dialect.delimiter
    except csv.Error:
        counts = {sep: sum(line.count(sep) for line in lines) for sep in [",", ";", "\t", "|"]}
        best_sep = max(counts, key=counts.get)
        return best_sep if counts[best_sep] > 0 else ","


def load_csv_bytes(
    raw_bytes: bytes,
    filename: str,
    delimiter_choice: str = "Otomatis",
) -> tuple[pd.DataFrame | None, str | None, dict[str, Any]]:
    """Validate CSV size, row/column bounds, and parse into a clean DataFrame."""
    if not raw_bytes:
        return None, "File yang diunggah kosong (0 byte). Pilih file CSV yang berisi data.", {}

    if len(raw_bytes) > MAX_FILE_BYTES:
        size_mb = len(raw_bytes) / (1024 * 1024)
        return (
            None,
            f"Ukuran file {size_mb:.2f} MB melebihi batas maksimal 5,00 MB untuk layanan hosting gratis.",
            {},
        )

    delimiter_map = {
        "Otomatis": detect_delimiter(raw_bytes),
        "Koma (,)": ",",
        "Titik Koma (;)": ";",
        "Tab (\\t)": "\t",
    }
    sep = delimiter_map.get(delimiter_choice, detect_delimiter(raw_bytes))

    df: pd.DataFrame | None = None
    last_error: str | None = None
    for encoding in ("utf-8-sig", "latin-1"):
        try:
            text_stream = io.StringIO(raw_bytes.decode(encoding))
            df = pd.read_csv(text_stream, sep=sep)
            break
        except Exception as exc:
            last_error = str(exc)

    if df is None:
        return None, f"Gagal membaca format CSV: {last_error}", {}

    if df.empty or df.shape[0] == 0:
        return None, "Dataset tidak memiliki baris observasi.", {}

    if df.shape[0] > MAX_ROWS:
        return (
            None,
            f"Jumlah observasi ({df.shape[0]:,} baris) melebihi batas maksimal {MAX_ROWS:,} baris.",
            {},
        )

    if df.shape[1] > MAX_COLS:
        return (
            None,
            f"Jumlah variabel ({df.shape[1]} kolom) melebihi batas maksimal {MAX_COLS} variabel.",
            {},
        )

    if df.shape[1] == 1 and delimiter_choice == "Otomatis":
        # Retry with semicolon if header appears unsplit
        for alt_sep in (";", "\t", "|"):
            if alt_sep == sep:
                continue
            try:
                alt_df = pd.read_csv(io.BytesIO(raw_bytes), sep=alt_sep)
                if 1 < alt_df.shape[1] <= MAX_COLS:
                    df = alt_df
                    sep = alt_sep
                    break
            except Exception:
                continue

    if df.shape[1] < 2:
        return (
            None,
            "Dataset hanya memiliki 1 kolom. Periksa pemisah kolom (koma atau titik koma) pada file CSV Anda.",
            {},
        )

    # Clean column names while ensuring uniqueness
    cleaned_cols: list[str] = []
    seen: dict[str, int] = {}
    for idx, col in enumerate(df.columns):
        base = str(col).strip() or f"Variabel_{idx + 1}"
        if base in seen:
            seen[base] += 1
            cleaned_cols.append(f"{base}_{seen[base]}")
        else:
            seen[base] = 0
            cleaned_cols.append(base)
    df.columns = cleaned_cols

    numeric_cols = df.select_dtypes(include=["number"]).columns.tolist()
    categorical_cols = [c for c in df.columns if c not in numeric_cols]
    missing_total = int(df.isna().sum().sum())
    total_cells = int(df.shape[0] * df.shape[1])

    metadata: dict[str, Any] = {
        "filename": filename,
        "size_kb": round(len(raw_bytes) / 1024.0, 2),
        "delimiter": sep,
        "rows": int(df.shape[0]),
        "cols": int(df.shape[1]),
        "missing_total": missing_total,
        "missing_pct": round((missing_total / total_cells) * 100.0, 2) if total_cells else 0.0,
        "numeric_cols": numeric_cols,
        "categorical_cols": categorical_cols,
    }
    return df, None, metadata


def load_sample_dataset(sample_key: str) -> tuple[pd.DataFrame | None, str | None, dict[str, Any]]:
    """Load one of the bundled sample CSV files using the same validation path."""
    info = SAMPLE_DATASETS.get(sample_key)
    if not info:
        return None, "Dataset contoh tidak ditemukan.", {}
    path = info["path"]
    if not os.path.exists(path):
        return None, f"Berkas dataset contoh tidak ditemukan di {path}.", {}
    with open(path, "rb") as f:
        raw_bytes = f.read()
    return load_csv_bytes(raw_bytes, info["filename"], delimiter_choice="Otomatis")


def build_column_summary(df: pd.DataFrame) -> pd.DataFrame:
    """Create variable summary table including dtype, missing counts, and cardinality."""
    rows = []
    n_rows = len(df)
    for col in df.columns:
        ser = df[col]
        is_num = pd.api.types.is_numeric_dtype(ser)
        missing = int(ser.isna().sum())
        non_null = n_rows - missing
        sample_vals = ", ".join(str(v) for v in ser.dropna().head(3).tolist())
        rows.append(
            {
                "Variabel": col,
                "Kategori": "Numerik" if is_num else "Kategorik",
                "Tipe Data": str(ser.dtype),
                "Terisi": non_null,
                "Missing Value": missing,
                "Missing (%)": round((missing / n_rows) * 100.0, 2) if n_rows else 0.0,
                "Nilai Unik": int(ser.nunique(dropna=True)),
                "Contoh Nilai": sample_vals,
            }
        )
    return pd.DataFrame(rows)


def infer_supervised_task(series: pd.Series) -> tuple[str, str]:
    """Recommend Classification or Regression from target column characteristics."""
    clean = series.dropna()
    if clean.empty:
        return "Klasifikasi", "Variabel target kosong setelah menghapus missing value."

    if not pd.api.types.is_numeric_dtype(clean):
        n_unique = int(clean.nunique())
        return "Klasifikasi", f"Target bertipe kategorik/teks dengan {n_unique} kelas unik."

    n_unique = int(clean.nunique())
    is_integer_like = bool((clean % 1 == 0).all())
    if is_integer_like and n_unique <= 15:
        return (
            "Klasifikasi",
            f"Target bernilai diskret dengan {n_unique} nilai unik, sesuai untuk klasifikasi.",
        )
    return (
        "Regresi",
        f"Target bertipe numerik kontinu dengan {n_unique} nilai unik, sesuai untuk regresi.",
    )
