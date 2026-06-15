from pathlib import Path

# ════════════════════════════════════════════════
# PANDUAN PARAMETER config.py
# ════════════════════════════════════════════════
# [TETAP]      = jangan diubah, sudah dikunci oleh desain penelitian
# [UBAH]       = bisa diubah sesuai hasil observasi data nyata
# [KONFIRMASI] = diisi setelah tahap tertentu selesai
# ════════════════════════════════════════════════

# ── ROOT & DIREKTORI ─────────────────────────────
# [TETAP] Lokasi root proyek
ROOT_DIR      = Path(r"D:/evoo_sers_pipeline")

# [TETAP] Lokasi data mentah
RAW_DIR       = ROOT_DIR / "data" / "raw" / "Data_SERS"
MURNI_DIR     = RAW_DIR  / "Murni"
CAMPURAN_DIR  = RAW_DIR  / "Campuran"

# [TETAP] Lokasi data hasil preprocessing
PROCESSED_DIR = ROOT_DIR / "data" / "processed"

# [TETAP] Lokasi metadata
METADATA_PATH = ROOT_DIR / "data" / "metadata" / "metadata.csv"

# [TETAP] Lokasi file split JSON
SPLITS_DIR    = ROOT_DIR / "splits"

# [TETAP] Lokasi output scope skripsi
MODELS_SKRIPSI  = ROOT_DIR / "outputs" / "models"  / "skripsi"
FIGURES_SKRIPSI = ROOT_DIR / "outputs" / "figures" / "skripsi"
REPORTS_SKRIPSI = ROOT_DIR / "outputs" / "reports" / "skripsi"

# [TETAP] Lokasi output scope jurnal
MODELS_JURNAL   = ROOT_DIR / "outputs" / "models"  / "jurnal"
FIGURES_JURNAL  = ROOT_DIR / "outputs" / "figures" / "jurnal"
REPORTS_JURNAL  = ROOT_DIR / "outputs" / "reports" / "jurnal"

# [TETAP] Alias direktori output (root level, tanpa scope)
FIGURES_DIR     = ROOT_DIR / "outputs" / "figures"
MODELS_DIR      = ROOT_DIR / "models"

# ── REPRODUSIBILITAS ─────────────────────────────
# [TETAP] Seed global — digunakan di SEMUA parameter random
# Mengubah ini akan membuat seluruh hasil tidak reproducible
RANDOM_STATE = 42

# ── DIMENSI SPEKTRAL ─────────────────────────────
# [KONFIRMASI] Diisi setelah Stage 2 preprocessing pertama selesai
# N_WN = jumlah total titik wavenumber setelah Final Concatenation
# Nilai ini menjadi input shape seluruh model
N_WN = 517          # final: 400-3050 cm-1 full range, silent region dipertahankan
                    # sebelumnya 325 (saat silent region 1800-2700 dibuang)

# ── PARAMETER PREPROCESSING STAGE 2 ─────────────
# Urutan wajib: Initial Cut → CRR → SG → ALS → Final Concatenation

# [TETAP] Batas pemotongan awal spektrum (Initial Spectral Cut)
# Membuang region noise detektor dan sinyal aktivasi laser
SPECTRAL_MIN    = 400    # cm⁻¹ — batas bawah
SPECTRAL_MAX    = 3050   # cm⁻¹ — batas atas
# 3050 cm⁻¹ adalah batas final.
# Edge effect ALS di titik terminal
# ditangani dengan clipping ke 0.
# Percobaan 3040 tidak memberikan
# perbaikan — edge effect bergeser
# ke titik baru tanpa manfaat nyata.

# [TETAP] Region yang dipertahankan setelah Final Concatenation
# Region fingerprint minyak nabati
REGION1_MIN     = 400    # cm⁻¹
REGION1_MAX     = 1800   # cm⁻¹
# Region C-H stretching profil asam lemak
REGION2_MIN     = 2700   # cm⁻¹
REGION2_MAX     = 3050   # cm⁻¹
# 3050 cm⁻¹ adalah batas final.
# Edge effect ALS di titik terminal
# ditangani dengan clipping ke 0.
# Percobaan 3040 tidak memberikan
# perbaikan — edge effect bergeser
# ke titik baru tanpa manfaat nyata.
# Silent region 1800-2700 cm⁻¹ dipertahankan saat ALS,
# dibuang setelah ALS selesai di Final Concatenation

# [UBAH] Parameter Savitzky-Golay Smoothing
# Naikkan SG_WINDOW jika noise masih terlihat (harus angka ganjil)
# Turunkan SG_WINDOW jika peak sempit menjadi tumpul
# SG_POLYORDER tidak perlu diubah untuk data SERS minyak
SG_WINDOW       = 9      # harus ganjil: 5, 7, 9, 11, 13
SG_POLYORDER    = 2      # orde polinomial lokal

# [UBAH] Parameter ALS Baseline Correction
# Naikkan ALS_LAMBDA jika baseline masih naik di region C-H (2700-3050)
#   Nilai kandidat: 1e4, 1e5, 5e5, 1e6
# Turunkan ALS_LAMBDA jika peak 1745 cm⁻¹ ikut terpotong
# Turunkan ALS_P jika baseline terlalu agresif memotong sinyal
#   Nilai kandidat: 0.001, 0.005, 0.01, 0.05
ALS_LAMBDA      = 1e5    # λ — kontrol kehalusan baseline
ALS_P           = 0.01   # p — asimetri bobot (makin kecil makin asimetris)
ALS_ITERASI     = 50     # [UBAH] jika konvergensi
                         # belum tercapai di 50 iter
                         # Naikan ke 100 jika perlu

# ── PARAMETER SPLIT DATA ─────────────────────────
# [TETAP] Rasio split train/test
SPLIT_TEST_SIZE = 0.2    # 80% train, 20% test

# [TETAP] Random state untuk GroupShuffleSplit Task 1
# Jika verifikasi gagal (tidak ada EVOOB di test set),
# ganti ke 43, lalu 44, dst. dan dokumentasikan nilai yang dipakai
SPLIT_RANDOM_STATE = 42

# ── PARAMETER CROSS-VALIDATION ───────────────────
# [TETAP] Jumlah fold CV per task
CV_FOLD_TASK3A  = 4      # StratifiedGroupKFold k=4
CV_FOLD_TASK1   = 5      # StratifiedGroupKFold k=5

# ── PARAMETER PCA ────────────────────────────────
# [UBAH] Rentang pencarian jumlah komponen PCA
# Batas bawah 5 karena LDA butuh minimal n_classes-1 = 5 komponen
# Batas atas 25 proporsional dengan ukuran training set
PCA_N_MIN       = 5
PCA_N_MAX       = 25

# ── PARAMETER UMAP ───────────────────────────────
# [UBAH] Parameter UMAP untuk Task 3B
# Plot A (540 spektra individual)
UMAP_N_NEIGHBORS_PLOT_A = 15
UMAP_MIN_DIST_PLOT_A    = 0.1
# Plot B (35 mean spektra per vial)
# n_neighbors diturunkan karena hanya 35 titik
# Aturan: n_neighbors < n_samples/3
UMAP_N_NEIGHBORS_PLOT_B = 5
UMAP_MIN_DIST_PLOT_B    = 0.1
UMAP_N_COMPONENTS       = 2

# ── KODE DAN LABEL MINYAK ──────
# ──────────────────
# [TETAP] Kode minyak — konsisten di seluruh pipeline
OIL_CODES = {
    "EVOOB": "EVOO Bertolli",
    "CO":    "Corn Oil",
    "KO":    "Canola Oil",
    "SO":    "Sunflower Oil",
    "TR":    "Palm Oil",
    "PO":    "Pomace Olive Oil"
}

# [TETAP] Daftar adulteran (urutan konsisten)
ADULTERANTS     = ["CO", "KO", "SO", "TR", "PO"]

# [TETAP] Konsentrasi yang digunakan dalam eksperimen
CONCENTRATIONS  = [0, 1, 2, 5, 10, 20, 50]

# [TETAP] Label 6 kelas untuk Task 3A
LABEL_FULL_MAP = {
    "EVOOB": "Pure_EVOOB",
    "CO":    "Pure_CO",
    "KO":    "Pure_KO",
    "SO":    "Pure_SO",
    "TR":    "Pure_TR",
    "PO":    "Pure_PO"
}

# [TETAP] Bin konsentrasi untuk label_level
LEVEL_BINS = {
    "0%":     [0],
    "1-2%":   [1, 2],
    "5-10%":  [5, 10],
    "20-50%": [20, 50]
}

# ── PARAMETER ANOTASI PEAK KIMIA ─────────────────
# [TETAP] Referensi posisi peak untuk interpretasi model
# Posisi aktual dikonfirmasi dari spektrum SERS eksperimental
PEAK_REFERENCE = {
    1080: "C-C stretch",
    1265: "=C-H deformation cis RHC=CHR",
    1300: "C-H twisting -CH2",
    1440: "C-H scissoring -CH2",
    1655: "C=C stretch cis",
    1745: "C=O stretch RC=OOR (ester)",
    2865: "C-H stretching CH2 dan CH3",
    2930: "C-H stretching CH2 dan CH3"
}

# ── IDENTITAS PROYEK ─────────────────────────────
# [TETAP] Metadata proyek untuk dokumentasi
PROJECT_NAME    = "EVOO SERS Detection Pipeline"
PROJECT_VERSION = "1.0.0-skripsi"
# Nilai SCOPE: "skripsi" → "jurnal" → "app"
SCOPE           = "skripsi"
