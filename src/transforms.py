"""
src/transforms.py
Stage 4a: SNV (Standard Normal Variate) Transformer untuk pipeline EVOO SERS.

SNV adalah normalisasi per-spektrum yang menghilangkan variasi baseline
dan perbedaan intensitas skala antar pengukuran tanpa memerlukan
statistik dari populasi data.
"""

import sys
import numpy as np
from pathlib import Path
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.utils.validation import check_array

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


# ── KELAS SNVTransformer ──────────────────────────────────────────────────────

class SNVTransformer(BaseEstimator, TransformerMixin):
    """Standard Normal Variate (SNV) transformer kompatibel sklearn.Pipeline.

    SNV menormalisasi setiap spektrum secara independen:

        x_snv[i] = (x[i] - mean(x[i])) / std(x[i])

    sehingga setiap spektrum hasil memiliki mean = 0 dan std = 1.

    Mengapa tidak ada data leakage
    --------------------------------
    SNV bekerja per-spektrum (per-baris), bukan per-fitur (per-kolom).
    Tidak ada statistik yang dihitung dari populasi training, sehingga
    tidak ada informasi dari test set yang "bocor" ke training set.
    fit() tidak menyimpan parameter apapun dari X.

    Kapan digunakan dalam pipeline
    --------------------------------
    Stage 4 (post-split) di dalam sklearn.Pipeline, sebelum PCA.
    Di-fit dari training set saja, tetapi karena tidak ada parameter
    yang dipelajari, hasilnya identik apakah dipanggil pada train
    atau test set. Urutan: SNV -> PCA -> Classifier.

    Parameters
    ----------
    Tidak ada parameter — SNV sepenuhnya deterministik.

    Examples
    --------
    >>> snv = SNVTransformer()
    >>> X_snv = snv.fit_transform(X)
    >>> pipe = Pipeline([('snv', SNVTransformer()), ('pca', PCA(n_components=10))])
    """

    def fit(self, X, y=None):
        """Validasi input. Tidak ada parameter yang dipelajari dari data.

        Parameters
        ----------
        X : array-like, shape (n_samples, n_features)
            Matrix spektrum input.
        y : ignored

        Returns
        -------
        self
        """
        check_array(X)
        return self

    def transform(self, X, y=None):
        """Terapkan SNV normalisasi per-spektrum secara vectorized.

        Parameters
        ----------
        X : array-like, shape (n_samples, n_features)
            Matrix spektrum input.
        y : ignored

        Returns
        -------
        X_snv : np.ndarray, shape (n_samples, n_features)
            Spektrum ternormalisasi: mean=0, std=1 per baris.
            Baris dengan std=0 (spektrum konstan) dikembalikan sebagai nol.
        """
        X = check_array(X, dtype=np.float64)
        mean = X.mean(axis=1, keepdims=True)
        std  = X.std(axis=1, keepdims=True)
        std[std == 0] = 1  # hindari division by zero — baris nol tetap nol
        X_snv = (X - mean) / std
        return X_snv


# ── FUNGSI STANDALONE ─────────────────────────────────────────────────────────

def snv_transform(X: np.ndarray) -> np.ndarray:
    """Terapkan SNV normalisasi sebagai fungsi standalone (di luar Pipeline).

    Menerima array 1D (satu spektrum) atau 2D (banyak spektrum).
    Array 1D di-reshape ke (1, n_features) sebelum diproses,
    lalu dikembalikan ke shape asli.

    Parameters
    ----------
    X : np.ndarray, shape (n_features,) atau (n_samples, n_features)

    Returns
    -------
    X_snv : np.ndarray, shape sama dengan input.
    """
    X = np.asarray(X, dtype=np.float64)
    squeeze = X.ndim == 1
    if squeeze:
        X = X.reshape(1, -1)

    mean = X.mean(axis=1, keepdims=True)
    std  = X.std(axis=1, keepdims=True)
    std[std == 0] = 1
    X_snv = (X - mean) / std

    return X_snv.squeeze() if squeeze else X_snv


# ── UNIT TEST T4 ─────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import sys
    sys.path.insert(0, "D:/evoo_sers_pipeline")
    import config

    print("=" * 50)
    print("UNIT TEST T4 -- SNV TRANSFORMER")
    print("=" * 50)

    snv = SNVTransformer()

    # Test 1: Verifikasi matematika SNV pada satu spektrum
    spec    = np.array([[1.0, 2.0, 3.0, 4.0, 5.0]])
    result  = snv.fit_transform(spec)
    mean_ok = abs(result.mean()) < 1e-10
    std_ok  = abs(result.std() - 1.0) < 1e-10
    print(f"Test 1 -- Mean = 0  : {mean_ok}")
    print(f"Test 1 -- Std  = 1  : {std_ok}")
    print("T4 Test 1: PASS (OK)" if (mean_ok and std_ok)
          else "T4 Test 1: FAIL")

    # Test 2: Verifikasi multi-spektra (3 baris dengan skala berbeda)
    X_multi = np.array([
        [1.0,   2.0,   3.0,   4.0,   5.0],
        [10.0,  20.0,  30.0,  40.0,  50.0],
        [100.0, 200.0, 300.0, 400.0, 500.0],
    ])
    result2   = snv.fit_transform(X_multi)
    means_ok  = np.allclose(result2.mean(axis=1), 0, atol=1e-10)
    stds_ok   = np.allclose(result2.std(axis=1),  1, atol=1e-10)
    print(f"\nTest 2 -- Semua mean = 0: {means_ok}")
    print(f"Test 2 -- Semua std  = 1: {stds_ok}")
    print("T4 Test 2: PASS (OK)" if (means_ok and stds_ok)
          else "T4 Test 2: FAIL")

    # Test 3: Verifikasi kompatibilitas sklearn Pipeline
    from sklearn.pipeline import Pipeline
    from sklearn.decomposition import PCA
    pipe = Pipeline([
        ('snv', SNVTransformer()),
        ('pca', PCA(n_components=2)),
    ])
    X_test_pipe = np.random.randn(20, 10)
    try:
        pipe.fit(X_test_pipe)
        transformed = pipe.transform(X_test_pipe)
        print(f"\nTest 3 -- Pipeline shape: {transformed.shape}")
        print("T4 Test 3: PASS (OK)")
        t3_ok = True
    except Exception as e:
        print(f"T4 Test 3: FAIL -- {e}")
        t3_ok = False

    # Test 4: Verifikasi division by zero (spektrum konstan nol)
    X_zero  = np.zeros((3, 5))
    result4 = snv.fit_transform(X_zero)
    no_nan  = not np.isnan(result4).any()
    no_inf  = not np.isinf(result4).any()
    print(f"\nTest 4 -- Tidak ada NaN: {no_nan}")
    print(f"Test 4 -- Tidak ada Inf: {no_inf}")
    print("T4 Test 4: PASS (OK)" if (no_nan and no_inf)
          else "T4 Test 4: FAIL")

    # Test 5: Data nyata dari X_preprocessed.npy (2460 x 325)
    X_real       = np.load(config.PROCESSED_DIR / "X_preprocessed.npy")
    X_snv_real   = snv.fit_transform(X_real)
    means_real   = X_snv_real.mean(axis=1)
    stds_real    = X_snv_real.std(axis=1)
    mean_ok_real = np.allclose(means_real, 0, atol=1e-8)
    std_ok_real  = np.allclose(stds_real,  1, atol=1e-8)
    print(f"\nTest 5 -- Data nyata (2460, 325):")
    print(f"  Shape input : {X_real.shape}")
    print(f"  Shape output: {X_snv_real.shape}")
    print(f"  Semua mean ~ 0: {mean_ok_real}")
    print(f"  Semua std  ~ 1: {std_ok_real}")
    print("T4 Test 5: PASS (OK)" if (mean_ok_real and std_ok_real)
          else "T4 Test 5: FAIL")

    print("")
    print("=" * 50)
    all_pass = (mean_ok and std_ok and means_ok and stds_ok
                and t3_ok and no_nan and no_inf
                and mean_ok_real and std_ok_real)
    if all_pass:
        print("SEMUA T4 PASS -- SNVTransformer")
        print("siap digunakan di Pipeline (OK)")
    else:
        print("ADA T4 GAGAL -- periksa output di atas")
    print("=" * 50)
