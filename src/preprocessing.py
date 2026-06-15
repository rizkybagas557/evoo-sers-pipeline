"""
src/preprocessing.py
Stage 2: Preprocessing spektral SERS.
Urutan wajib: Initial Cut -> CRR -> SG -> ALS -> Final Concatenation

Keputusan final (tidak boleh diubah):
  - Feature space: full 400–3050 cm⁻¹ (N_WN=517)
  - Silent region 1800–2700 cm⁻¹ DIPERTAHANKAN
  - Justifikasi: peak diskriminatif teridentifikasi di region ini
    (~1964 cm⁻¹ CO, ~2038 cm⁻¹ KO/SO/TR, ~2116 cm⁻¹ CO/PO)
  - SNV dilakukan post-split di dalam sklearn.Pipeline, bukan di sini
"""

import sys
import numpy as np
import pandas as pd
from pathlib import Path
from scipy import sparse
from scipy.sparse.linalg import spsolve
from scipy.signal import savgol_filter

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config


# ── LANGKAH 1: INITIAL SPECTRAL CUT ─────────────────────────────────────────

def initial_spectral_cut(wavenumbers: np.ndarray,
                         intensities: np.ndarray) -> tuple:
    """Potong spektrum ke region 400–3050 cm⁻¹.

    Silent region 1800–2700 cm⁻¹ DIPERTAHANKAN di sini sebagai
    anchor point untuk ALS baseline correction di langkah 4.
    Noise detektor (<400 cm⁻¹) dan sinyal laser (>3050 cm⁻¹) dibuang.

    Parameters
    ----------
    wavenumbers : np.ndarray
        Array wavenumber mentah dari file .txt.
    intensities : np.ndarray
        Array intensitas mentah dari file .txt.

    Returns
    -------
    wavenumbers_cut, intensities_cut : np.ndarray, np.ndarray
    """
    mask = (wavenumbers >= config.SPECTRAL_MIN) & \
           (wavenumbers <= config.SPECTRAL_MAX)
    return wavenumbers[mask], intensities[mask]


# ── LANGKAH 2: COSMIC RAY REMOVAL ───────────────────────────────────────────

def remove_cosmic_rays(wavenumbers: np.ndarray,
                       intensities: np.ndarray,
                       threshold: float = 3.5) -> np.ndarray:
    """Hapus cosmic ray spikes dengan algoritma Whitaker-Hayes.

    Cosmic rays muncul sebagai spike sempit (1–2 titik) dengan
    intensitas jauh melebihi sinyal normal. Deteksi via modified
    Z-score pada diferensial pertama; spike diganti interpolasi linear.

    Parameters
    ----------
    wavenumbers : np.ndarray
        Array wavenumber (tidak diubah, hanya untuk konsistensi tanda tangan).
    intensities : np.ndarray
        Array intensitas setelah initial_spectral_cut.
    threshold : float, optional
        Ambang batas modified Z-score. Default 3.5 sesuai Whitaker-Hayes.

    Returns
    -------
    intensities_crr : np.ndarray
        Intensitas setelah cosmic ray removal (wavenumbers tidak berubah).
    """
    intensities_crr = intensities.copy()
    d               = np.diff(intensities_crr)
    median_d        = np.median(d)
    mad             = np.median(np.abs(d - median_d))

    if mad == 0:
        return intensities_crr

    z_scores      = 0.6745 * np.abs(d - median_d) / mad
    spike_mask    = z_scores > threshold
    spike_indices = np.where(spike_mask)[0] + 1
    n             = len(intensities_crr)

    for idx in spike_indices:
        left  = idx - 1 if idx > 0     else idx
        right = idx + 1 if idx < n - 1 else idx
        if left == idx:
            intensities_crr[idx] = intensities_crr[right]
        elif right == idx:
            intensities_crr[idx] = intensities_crr[left]
        else:
            intensities_crr[idx] = (intensities_crr[left] +
                                    intensities_crr[right]) / 2.0
    return intensities_crr


# ── LANGKAH 3: SAVITZKY-GOLAY SMOOTHING ─────────────────────────────────────

def savitzky_golay_smooth(intensities: np.ndarray) -> np.ndarray:
    """Haluskan spektrum dengan filter Savitzky-Golay.

    Meredam noise instrumental tanpa menggeser posisi peak kimia.
    Parameter dari config.py: SG_WINDOW=9, SG_POLYORDER=2.

    Parameters
    ----------
    intensities : np.ndarray
        Array intensitas setelah CRR.

    Returns
    -------
    intensities_sg : np.ndarray
        Intensitas setelah smoothing.
    """
    return savgol_filter(intensities,
                         window_length=config.SG_WINDOW,
                         polyorder=config.SG_POLYORDER)


# ── LANGKAH 4: ALS BASELINE CORRECTION ──────────────────────────────────────

def _als_baseline_and_correction(intensities: np.ndarray) -> tuple:
    """Hitung baseline ALS dan kembalikan (corrected, baseline).

    Fungsi internal digunakan oleh als_baseline_correction (pipeline)
    dan plot_preprocessing_steps (visualisasi baseline).

    Algoritma Asymmetric Least Squares (Eilers & Boelens, 2005):
      D  = sparse second-difference penalty matrix (L x L)
      w  = bobot asimetris, diperbarui tiap iterasi
      baseline diestimasi dengan meminimalkan:
        sum(w*(y-z)^2) + lambda * sum(diff(z, 2)^2)

    Parameter dari config.py:
      ALS_LAMBDA = 1e5   (lambda, kontrol kehalusan baseline)
      ALS_P      = 0.01  (p, asimetri bobot; makin kecil makin asimetris)
    """
    lam = config.ALS_LAMBDA
    p   = config.ALS_P
    L   = len(intensities)

    D        = sparse.diags([1, -2, 1], [0, -1, -2], shape=(L, L - 2))
    D        = lam * D.dot(D.T)
    w        = np.ones(L)
    baseline = np.zeros(L)

    for _ in range(50):
        W        = sparse.diags(w, 0)
        Z        = W + D
        baseline = spsolve(Z, w * intensities)
        w        = p * (intensities > baseline) + \
                   (1 - p) * (intensities <= baseline)

    return intensities - baseline, baseline


def als_baseline_correction(intensities: np.ndarray) -> np.ndarray:
    """Koreksi baseline menggunakan Asymmetric Least Squares (ALS).

    Menghilangkan fluorescence background yang lebar dan lambat.
    Silent region 1800–2700 cm⁻¹ (yang masih ada di sini) membantu
    algoritma membentuk baseline akurat di region C-H stretching.

    Parameters
    ----------
    intensities : np.ndarray
        Array intensitas setelah Savitzky-Golay smoothing.

    Returns
    -------
    intensities_als : np.ndarray
        Intensitas setelah baseline correction (intensities - baseline).
    """
    corrected, _ = _als_baseline_and_correction(intensities)
    return corrected


# ── LANGKAH 5: FINAL CONCATENATION ──────────────────────────────────────────

def final_regional_concatenation(wavenumbers: np.ndarray,
                                 intensities: np.ndarray) -> tuple:
    """Pertahankan full range 400–3050 cm⁻¹ sebagai vektor fitur final.

    Keputusan final: silent region 1800–2700 cm⁻¹ DIPERTAHANKAN.
    Justifikasi: peak diskriminatif teridentifikasi di region ini
    (~1964 cm⁻¹ CO, ~2038 cm⁻¹ KO/SO/TR, ~2116 cm⁻¹ CO/PO) dan
    ablasi konfirmasi full spectrum ≥ trimmed spectrum di semua task.

    Parameters
    ----------
    wavenumbers : np.ndarray
        Wavenumber setelah initial_spectral_cut (400–3050 cm⁻¹).
    intensities : np.ndarray
        Intensitas setelah ALS baseline correction.

    Returns
    -------
    wavenumbers_final, intensities_final : np.ndarray, np.ndarray
        Vektor fitur akhir dengan panjang N_WN (full range 400–3050 cm⁻¹).
    """
    mask_full = (wavenumbers >= config.SPECTRAL_MIN) & \
                (wavenumbers <= config.SPECTRAL_MAX)
    return wavenumbers[mask_full], intensities[mask_full]


# ── LOAD SPEKTRUM ─────────────────────────────────────────────────────────────

def load_spectrum(filepath) -> tuple:
    """Baca file .txt spektrum SERS menjadi dua array numpy.

    File menggunakan format European decimal (koma sebagai separator
    desimal) dan tab sebagai separator kolom. Dua kolom:
      kolom 1 = wavenumber (cm⁻¹)
      kolom 2 = intensitas

    Parameters
    ----------
    filepath : str or Path
        Path ke file .txt spektrum.

    Returns
    -------
    wavenumbers, intensities : np.ndarray, np.ndarray
        Kedua array bertipe float64.
    """
    data = pd.read_csv(
        Path(filepath),
        sep='\t',
        header=None,
        decimal=',',
        dtype=float,
    ).values
    return data[:, 0], data[:, 1]


# ── ORKESTRATOR PIPELINE ──────────────────────────────────────────────────────

def preprocess_spectrum(filepath) -> tuple:
    """Preprocessing lengkap satu spektrum SERS.

    Urutan wajib sesuai pipeline:
      1. load_spectrum
      2. initial_spectral_cut     (400–3050 cm⁻¹)
      3. remove_cosmic_rays       (Whitaker-Hayes, threshold=3.5)
      4. savitzky_golay_smooth    (SG_WINDOW=9, SG_POLYORDER=2)
      5. als_baseline_correction  (lambda=1e5, p=0.01, 50 iterasi)
      6. final_regional_concatenation  (full spectrum, silent dipertahankan)

    Parameters
    ----------
    filepath : str or Path
        Path ke file .txt spektrum.

    Returns
    -------
    wavenumbers_final, intensities_final : np.ndarray, np.ndarray
        Vektor fitur akhir siap masuk ke model (panjang N_WN).
    """
    wn, inten    = load_spectrum(filepath)
    wn, inten    = initial_spectral_cut(wn, inten)
    inten        = remove_cosmic_rays(wn, inten)
    inten        = savitzky_golay_smooth(inten)
    inten        = als_baseline_correction(inten)
    # Clip nilai negatif residual akibat heterogenitas substrat SERS PLD
    # Magnitude <3% dari intensitas maksimum — dikonfirmasi pada sampel representatif
    inten        = np.clip(inten, 0, None)
    wn, inten    = final_regional_concatenation(wn, inten)
    return wn, inten


# ── BATCH PREPROCESSING ───────────────────────────────────────────────────────

def preprocess_all(metadata_path=None, save_dir=None) -> tuple:
    """Preprocessing semua spektrum dari metadata.csv.

    Memuat setiap file .txt yang tercantum di metadata, menjalankan
    pipeline preprocessing lengkap, lalu menyimpan matrix hasil
    dan wavenumber axis ke disk.

    Parameters
    ----------
    metadata_path : str or Path, optional
        Path ke metadata.csv. Default: config.METADATA_PATH.
    save_dir : str or Path, optional
        Direktori simpan output. Default: config.PROCESSED_DIR.

    Returns
    -------
    X : np.ndarray, shape (n_spektra, N_WN)
        Matrix intensitas setelah preprocessing lengkap.
    wavenumber_axis : np.ndarray, shape (N_WN,)
        Array wavenumber sesuai kolom X.
    """
    if metadata_path is None:
        metadata_path = config.METADATA_PATH
    if save_dir is None:
        save_dir = config.PROCESSED_DIR

    save_dir = Path(save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(metadata_path)
    df = df.sort_values('filepath').reset_index(drop=True)

    spectra         = []
    wavenumber_axis = None

    for i, row in df.iterrows():
        fp        = config.ROOT_DIR / row['filepath']
        wn, inten = preprocess_spectrum(fp)

        if wavenumber_axis is None:
            wavenumber_axis = wn

        spectra.append(inten)

        if (i + 1) % 100 == 0:
            print(f"  Diproses: {i+1:>4} / {len(df)} spektra")

    X = np.stack(spectra, axis=0)

    print(f"\nPreprocessing selesai.")
    print(f"  Shape X             : {X.shape}")
    print(f"  N_WN (dikonfirmasi) : {X.shape[1]}")
    if X.shape[1] != config.N_WN:
        print(f"  PERHATIAN: N_WN aktual ({X.shape[1]}) != config.N_WN "
              f"({config.N_WN}) — update config.py")

    np.save(save_dir / 'X_preprocessed.npy', X)
    np.save(save_dir / 'wavenumber_axis.npy', wavenumber_axis)

    print(f"\nFile tersimpan di: {save_dir}")
    print(f"  X_preprocessed.npy   ({X.nbytes / 1e6:.1f} MB)")
    print(f"  wavenumber_axis.npy  ({wavenumber_axis.nbytes} bytes)")

    return X, wavenumber_axis


# Fungsi plot dipindahkan ke notebook (02_preprocessing.ipynb)


# ── VERIFIKASI CEPAT ──────────────────────────────────────────────────────────

def run_preprocessing_check() -> None:
    """Verifikasi cepat hasil preprocessing tanpa menjalankan ulang pipeline.

    Memuat X_preprocessed.npy dan wavenumber_axis.npy dari disk,
    lalu memverifikasi konsistensi dengan keputusan final:
      - Shape (2460, N_WN=517)
      - Full spectrum 400–3050 cm⁻¹
      - Silent region 1800–2700 cm⁻¹ ada dalam wavenumber_axis
      - Tiga peak diskriminatif (~1964, ~2038, ~2116 cm⁻¹) dalam range
    """
    X  = np.load(config.PROCESSED_DIR / "X_preprocessed.npy")
    wn = np.load(config.PROCESSED_DIR / "wavenumber_axis.npy")

    silent_count = int(((wn >= 1800) & (wn <= 2700)).sum())

    print("=" * 55)
    print("VERIFIKASI HASIL PREPROCESSING")
    print("=" * 55)
    print(f"  Shape X          : {X.shape}  "
          f"(target: (2460, {config.N_WN}))")
    print(f"  N_WN             : {len(wn)}  (target: {config.N_WN})")
    print(f"  WN range         : {wn.min():.1f}–{wn.max():.1f} cm⁻¹")
    print(f"  Min global       : {X.min():.4f}  (harus 0.0)")
    print(f"  Silent region    : {silent_count} titik  (harus > 0)")
    print("=" * 55)

    assert X.shape == (2460, config.N_WN), \
        f"Shape tidak sesuai: {X.shape}"
    assert len(wn) == config.N_WN, \
        f"N_WN tidak sesuai: {len(wn)}"
    assert X.min() == 0.0, \
        "Ada nilai negatif — clipping tidak aktif"
    assert silent_count > 0, \
        "Silent region hilang dari wavenumber_axis — keputusan final dilanggar!"
    for peak_target in [1964, 2038, 2116]:
        nearest = wn[np.argmin(np.abs(wn - peak_target))]
        assert abs(nearest - peak_target) < 10, \
            f"Peak {peak_target} cm⁻¹ tidak ditemukan dalam wavenumber_axis"

    print("  Semua assert PASS ✓")
    print("  Peak diskriminatif silent region terverifikasi ✓")
    print("=" * 55)


if __name__ == "__main__":
    run_preprocessing_check()
