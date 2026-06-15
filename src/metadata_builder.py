"""
src/metadata_builder.py
Stage 1: Build metadata.csv dari struktur folder Data_SERS.
"""

import sys
import pandas as pd
from pathlib import Path

# Pastikan config.py di root dapat diimport dari manapun script dijalankan
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config

# Nama singkat adulteran untuk kolom 'adulterant' (sesuai skema dokumentasi_pipeline.md)
_ADULTERANT_DISPLAY = {
    "CO": "Corn",
    "KO": "Canola",
    "SO": "Sunflower",
    "TR": "Palm",
    "PO": "Pomace",
}


# ── PARSER HELPER ────────────────────────────────────────────────────────────

def _parse_campuran_folder(folder_name: str) -> tuple:
    """Parse nama folder Campuran menjadi (oil_code, conc_pct).

    Contoh: 'CO-1pct' → ('CO', 1.0)
            'KO-10pct' → ('KO', 10.0)
    """
    parts = folder_name.split('-')
    oil_code = parts[0]
    conc_pct = float(parts[1].replace('pct', ''))
    return oil_code, conc_pct


def _parse_vial_folder(folder_name: str, oil_code: str,
                       conc_pct: float = 0.0) -> tuple:
    """Parse nama folder vial menjadi (drop, vial_id).

    Logika dari dokumentasi_pipeline.md:
      - Folder tanpa awalan angka (A, B, C) → drop=1, vial_letter=folder_name
      - Folder dengan awalan '2' (2A, 2B)   → drop=2, vial_letter=folder_name[1:]

    Untuk campuran (conc_pct > 0), konsentrasi disertakan dalam vial_id
    agar unik antar-konsentrasi: CO_1pct_A, CO_2pct_A (vial fisik berbeda).
    Untuk murni (conc_pct == 0): CO_A, EVOOB_B (format dokumentasi_pipeline.md).
    """
    if folder_name.startswith('2') and folder_name[1:].isalpha():
        drop = 2
        vial_letter = folder_name[1:]
    else:
        drop = 1
        vial_letter = folder_name

    if conc_pct > 0.0:
        vial_id = f"{oil_code}_{int(conc_pct)}pct_{vial_letter}"
    else:
        vial_id = f"{oil_code}_{vial_letter}"
    return drop, vial_id


def _parse_spectrum_file(filename: str) -> tuple:
    """Parse nama file .txt menjadi (hotspot, rep).

    Formula dari dokumentasi_pipeline.md:
      hotspot = (file_num - 1) // 4 + 1
      rep     = (file_num - 1) %  4 + 1
    File 1–4  → hotspot 1, rep 1–4
    File 5–8  → hotspot 2, rep 1–4
    File 9–12 → hotspot 3, rep 1–4
    """
    file_num = int(Path(filename).stem)
    hotspot  = (file_num - 1) // 4 + 1
    rep      = (file_num - 1) %  4 + 1
    return hotspot, rep


# ── LABEL GENERATOR ──────────────────────────────────────────────────────────

def _label_binary(oil_code: str, conc_pct: float):
    """Return label_binary: 0=EVOOB murni, 1=campuran, NaN=adulteran murni."""
    if oil_code == "EVOOB" and conc_pct == 0.0:
        return 0
    if conc_pct > 0.0:
        return 1
    return float("nan")  # 5 minyak murni adulteran dikecualikan dari Task 1


def _label_full(oil_code: str, conc_pct: float):
    """Return label_full: Pure_X untuk murni, NaN untuk semua campuran."""
    if conc_pct > 0.0:
        return float("nan")
    return config.LABEL_FULL_MAP.get(oil_code, float("nan"))


def _label_level(oil_code: str, conc_pct: float):
    """Return label_level berdasarkan konsentrasi.

    NaN untuk 5 minyak murni adulteran karena tidak masuk task apapun
    sebagai class terpisah — mereka hanya dipakai di Task 3A (sudah ada
    label_full) dan tidak punya konsentrasi yang relevan.
    """
    if oil_code in config.ADULTERANTS and conc_pct == 0.0:
        return float("nan")
    for level_str, values in config.LEVEL_BINS.items():
        if int(conc_pct) in values:
            return level_str
    return float("nan")


# ── COLLECTOR ────────────────────────────────────────────────────────────────

def _collect_murni(records: list) -> None:
    """Iterasi seluruh file .txt di MURNI_DIR dan tambahkan ke records."""
    for oil_dir in sorted(config.MURNI_DIR.iterdir()):
        if not oil_dir.is_dir():
            continue
        oil_code = oil_dir.name
        if oil_code not in config.OIL_CODES:
            continue
        oil_type = config.OIL_CODES[oil_code]

        for vial_dir in sorted(oil_dir.iterdir()):
            if not vial_dir.is_dir():
                continue
            drop, vial_id = _parse_vial_folder(vial_dir.name, oil_code)

            for txt_file in sorted(vial_dir.glob("*.txt"),
                                   key=lambda f: int(f.stem)):
                hotspot, rep = _parse_spectrum_file(txt_file.name)
                records.append({
                    "filepath":  str(txt_file.relative_to(config.ROOT_DIR)),
                    "vial_id":   vial_id,
                    "oil_type":  oil_type,
                    "adulterant": None,
                    "conc_pct":  0.0,
                    "drop":      drop,
                    "hotspot":   hotspot,
                    "rep":       rep,
                    "_oil_code": oil_code,
                })


def _collect_campuran(records: list) -> None:
    """Iterasi seluruh file .txt di CAMPURAN_DIR dan tambahkan ke records."""
    for conc_dir in sorted(config.CAMPURAN_DIR.iterdir()):
        if not conc_dir.is_dir():
            continue
        oil_code, conc_pct = _parse_campuran_folder(conc_dir.name)
        if oil_code not in config.OIL_CODES:
            continue
        oil_type   = config.OIL_CODES[oil_code]
        adulterant = _ADULTERANT_DISPLAY[oil_code]

        for vial_dir in sorted(conc_dir.iterdir()):
            if not vial_dir.is_dir():
                continue
            drop, vial_id = _parse_vial_folder(vial_dir.name, oil_code, conc_pct)

            for txt_file in sorted(vial_dir.glob("*.txt"),
                                   key=lambda f: int(f.stem)):
                hotspot, rep = _parse_spectrum_file(txt_file.name)
                records.append({
                    "filepath":  str(txt_file.relative_to(config.ROOT_DIR)),
                    "vial_id":   vial_id,
                    "oil_type":  oil_type,
                    "adulterant": adulterant,
                    "conc_pct":  conc_pct,
                    "drop":      drop,
                    "hotspot":   hotspot,
                    "rep":       rep,
                    "_oil_code": oil_code,
                })


# ── SUMMARY ──────────────────────────────────────────────────────────────────

def _print_summary(df: pd.DataFrame) -> None:
    """Tampilkan ringkasan verifikasi metadata ke stdout."""
    # Ekstrak oil_code dari vial_id tanpa mutasi df
    oil_codes = df["vial_id"].str.split("_").str[0]

    sep = "=" * 58
    print(sep)
    print("RINGKASAN VERIFIKASI METADATA")
    print(sep)
    print(f"Total baris  : {len(df):,}   (target: 2.460)")
    print(f"Unik vial_id : {df['vial_id'].nunique()}     (target: 145)")

    print("\nDistribusi per oil_code:")
    dist = (
        pd.DataFrame({"oil_code": oil_codes,
                      "vial_id":  df["vial_id"],
                      "filepath": df["filepath"]})
        .groupby("oil_code", sort=True)
        .agg(spektra=("filepath", "count"), vial=("vial_id", "nunique"))
        .reset_index()
    )
    for _, row in dist.iterrows():
        print(f"  {row['oil_code']:<8}: {row['spektra']:>5} spektra, "
              f"{row['vial']:>3} vial")

    print("\nNull per kolom kunci:")
    key_cols = ["filepath", "vial_id", "oil_type", "conc_pct",
                "drop", "hotspot", "rep"]
    for col, cnt in df[key_cols].isnull().sum().items():
        status = "OK" if cnt == 0 else "⚠ ADA NULL"
        print(f"  {col:<15}: {cnt}  {status}")

    print("\n5 baris pertama:")
    with pd.option_context("display.max_columns", None, "display.width", 160):
        print(df.head().to_string(index=False))
    print(sep)


# ── MAIN ─────────────────────────────────────────────────────────────────────

def build_metadata() -> pd.DataFrame:
    """Build metadata.csv dari struktur folder Data_SERS.

    Langkah:
      1. Kumpulkan semua record dari Murni dan Campuran.
      2. Generate kolom label turunan (label_binary, label_full, label_level).
      3. Urutkan kolom sesuai skema dokumentasi_pipeline.md.
      4. Simpan ke METADATA_PATH.
      5. Tampilkan ringkasan verifikasi.

    Returns
    -------
    pd.DataFrame
        DataFrame lengkap 2.460 baris × 11 kolom.
    """
    records: list = []
    _collect_murni(records)
    _collect_campuran(records)

    df = pd.DataFrame(records)

    # Generate label columns menggunakan kolom sementara _oil_code
    df["label_binary"] = df.apply(
        lambda r: _label_binary(r["_oil_code"], r["conc_pct"]), axis=1
    )
    df["label_full"] = df.apply(
        lambda r: _label_full(r["_oil_code"], r["conc_pct"]), axis=1
    )
    df["label_level"] = df.apply(
        lambda r: _label_level(r["_oil_code"], r["conc_pct"]), axis=1
    )

    # Hapus kolom sementara sebelum disimpan
    df = df.drop(columns=["_oil_code"])

    # Urutkan kolom persis sesuai skema metadata.csv di dokumentasi_pipeline.md
    col_order = [
        "filepath", "vial_id", "oil_type", "adulterant",
        "conc_pct", "drop", "hotspot", "rep",
        "label_binary", "label_full", "label_level",
    ]
    df = df[col_order]

    # Simpan ke METADATA_PATH (buat direktori jika belum ada)
    config.METADATA_PATH.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(config.METADATA_PATH, index=False)
    print(f"Metadata disimpan ke: {config.METADATA_PATH}\n")

    _print_summary(df)
    return df


if __name__ == "__main__":
    build_metadata()
