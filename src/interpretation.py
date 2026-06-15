"""
src/interpretation.py
Stage 4d: Interpretasi model untuk Task 3A (LDA discriminant loading)
dan Task 1 (PCA-SHAP projection ke ruang wavenumber).

Semua plot menggunakan wavenumber_axis.npy sebagai sumbu x sehingga
hasil dapat langsung dicocokkan dengan peak kimia referensi.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib as mpl
from pathlib import Path
import sys
sys.path.insert(0, "D:/evoo_sers_pipeline")
import config


# ── FUNGSI 1 ──────────────────────────────────────────────────────────────────

def load_wavenumber_axis():
    """Load wavenumber_axis.npy sebagai lookup table untuk seluruh interpretasi.

    Returns
    -------
    wn_axis : np.ndarray, shape (N_WN,)
        Array wavenumber dalam cm⁻¹, sudah tanpa silent region 1800–2700 cm⁻¹.

    Raises
    ------
    FileNotFoundError
        Jika wavenumber_axis.npy belum dibuat (Stage 2 preprocessing belum selesai).
    ValueError
        Jika panjang axis tidak sesuai config.N_WN.
    """
    path = config.PROCESSED_DIR / "wavenumber_axis.npy"
    if not path.exists():
        raise FileNotFoundError(
            f"wavenumber_axis.npy tidak ditemukan di {path}. "
            "Pastikan Stage 2 preprocessing telah selesai."
        )
    wn_axis = np.load(path)
    if len(wn_axis) != config.N_WN:
        raise ValueError(
            f"Panjang wavenumber_axis={len(wn_axis)} "
            f"tidak sesuai config.N_WN={config.N_WN}. "
            "Periksa hasil Stage 2 preprocessing."
        )
    return wn_axis


# ── FUNGSI 2 ──────────────────────────────────────────────────────────────────

def lda_discriminant_loading(
    fitted_pipeline,
    wavenumber_axis,
    class_names,
    save_path=None,
):
    """Hitung dan plot LDA discriminant loading di ruang wavenumber.

    Formula proyeksi:
        w_wn_d = W_lda[:, d] @ P
    di mana W_lda = lda.scalings_ (n_components × n_discriminants)
    dan P = pca.components_ (n_components × N_WN).

    Parameters
    ----------
    fitted_pipeline : sklearn.Pipeline
        Pipeline SNV → PCA → LDA yang sudah di-fit.
    wavenumber_axis : np.ndarray, shape (N_WN,)
        Array wavenumber dari load_wavenumber_axis().
    class_names : list of str
        Nama kelas sesuai urutan label encoder.
    save_path : Path or str, optional
        Path untuk menyimpan figure. Direktori dibuat otomatis.

    Returns
    -------
    loadings_dict : dict
        {f'LD{d+1}': array (N_WN,)} — loading ternormalisasi per diskriminan.
    fig : matplotlib.figure.Figure
        Figure dengan n_discriminants subplot vertikal.
    """
    pca_model = fitted_pipeline.named_steps["pca"]
    lda_model = fitted_pipeline.named_steps["lda"]

    P     = pca_model.components_            # (n_components, N_WN)
    W_lda = lda_model.scalings_              # (n_components, n_discriminants)
    n_disc = W_lda.shape[1]                  # = n_classes - 1

    loadings_dict = {}
    for d in range(n_disc):
        w_wn     = W_lda[:, d] @ P           # (N_WN,)
        max_abs  = np.abs(w_wn).max()
        w_wn_norm = w_wn / max_abs if max_abs > 0 else w_wn
        loadings_dict[f"LD{d+1}"] = w_wn_norm

    fig, axes = plt.subplots(
        n_disc, 1,
        figsize=(14, 4 * n_disc),
        dpi=300,
        sharex=True,
    )
    if n_disc == 1:
        axes = [axes]

    wn_min = wavenumber_axis.min()
    wn_max = wavenumber_axis.max()

    for d, ax in enumerate(axes):
        loading = loadings_dict[f"LD{d+1}"]

        # Area positif dan negatif dengan warna berbeda
        ax.fill_between(
            wavenumber_axis, 0, loading,
            where=(loading > 0),
            color="#1f4e79", alpha=0.75, interpolate=True,
        )
        ax.fill_between(
            wavenumber_axis, 0, loading,
            where=(loading < 0),
            color="#D62728", alpha=0.75, interpolate=True,
        )
        ax.axhline(0, color="black", linewidth=0.6, linestyle="-")

        # Anotasi peak kimia referensi
        annotate_chemical_peaks(ax, wavenumber_axis)

        ax.set_xlim(wn_min, wn_max)
        ax.set_ylim(-1.15, 1.15)
        ax.set_title(f"LD{d+1}", fontsize=11, fontweight="bold", loc="left")
        ax.set_ylabel("Loading (normalized)", fontsize=9)
        ax.tick_params(axis="both", labelsize=8)
        ax.spines[["top", "right"]].set_visible(False)

    axes[-1].set_xlabel("Wavenumber (cm⁻¹)", fontsize=10)

    fig.suptitle(
        "LDA Discriminant Loading — Task 3A\nIdentifikasi Minyak Murni",
        fontsize=13, fontweight="bold", y=1.01,
    )
    plt.tight_layout()

    if save_path is not None:
        save_path = Path(save_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=300, bbox_inches="tight")
        print(f"LDA loading plot disimpan: {save_path}")

    return loadings_dict, fig


# ── FUNGSI 3 ──────────────────────────────────────────────────────────────────

def pca_shap_projection(
    fitted_pipeline,
    X_background,
    X_explain,
    wavenumber_axis,
    feature_names_out=None,
    n_background=50,
    save_path=None,
    task_name="",
):
    """Hitung SHAP di ruang PCA lalu proyeksikan ke ruang wavenumber.

    Formula proyeksi:
        shap_wn[i] = shap_values_pca[i] @ P
    di mana P = pca.components_ (n_components × N_WN).

    Parameters
    ----------
    fitted_pipeline : sklearn.Pipeline
        Pipeline SNV → PCA → SVM (atau LDA) yang sudah di-fit.
    X_background : np.ndarray
        Data background untuk KernelExplainer (diambil n_background baris pertama).
    X_explain : np.ndarray
        Data yang ingin dijelaskan.
    wavenumber_axis : np.ndarray, shape (N_WN,)
        Array wavenumber dari load_wavenumber_axis().
    feature_names_out : list, optional
        Nama fitur output (tidak digunakan untuk plot, hanya metadata).
    n_background : int
        Jumlah background samples untuk KernelExplainer.
    save_path : Path or str, optional
        Path untuk menyimpan figure.
    task_name : str
        Label untuk judul plot.

    Returns
    -------
    shap_wn : np.ndarray, shape (n_explain, N_WN)
        SHAP values yang sudah diproyeksikan ke ruang wavenumber.
    fig : matplotlib.figure.Figure
        Bar plot mean absolute SHAP per wavenumber.

    Raises
    ------
    ImportError
        Jika library shap belum terinstall.
    """
    try:
        import shap
    except ImportError:
        raise ImportError(
            "Library shap belum terinstall. "
            "Jalankan: pip install shap"
        )

    snv_transformer = fitted_pipeline.named_steps["snv"]
    pca_model       = fitted_pipeline.named_steps["pca"]
    classifier      = (
        fitted_pipeline.named_steps.get("svm")
        or fitted_pipeline.named_steps.get("lda")
    )

    # Transform ke ruang PCA
    X_bg  = X_background[:n_background]
    X_bg_snv  = snv_transformer.transform(X_bg)
    X_bg_pca  = pca_model.transform(X_bg_snv)
    X_ex_snv  = snv_transformer.transform(X_explain)
    X_ex_pca  = pca_model.transform(X_ex_snv)

    # Hitung SHAP di ruang PCA
    explainer        = shap.KernelExplainer(classifier.predict_proba, X_bg_pca)
    shap_values_pca  = explainer.shap_values(X_ex_pca, nsamples=100)

    # Pilih SHAP values yang relevan
    if isinstance(shap_values_pca, list):
        if len(shap_values_pca) == 2:
            # Binary: ambil kelas positif
            sv = np.asarray(shap_values_pca[1])
        else:
            # Multi-class: rata-ratakan abs semua kelas
            sv = np.mean(
                [np.abs(np.asarray(s)) for s in shap_values_pca],
                axis=0,
            )
    else:
        # Newer shap API: array langsung
        sv = np.asarray(shap_values_pca)
        if sv.ndim == 3:
            sv = np.mean(np.abs(sv), axis=-1)

    # Proyeksikan ke ruang wavenumber
    P        = pca_model.components_         # (n_components, N_WN)
    shap_wn  = sv @ P                        # (n_explain, N_WN)

    mean_abs_shap = np.abs(shap_wn).mean(axis=0)   # (N_WN,)

    # Plot
    norm   = mpl.colors.Normalize(
        vmin=mean_abs_shap.min(),
        vmax=mean_abs_shap.max(),
    )
    cmap   = mpl.colormaps["Blues"]
    colors = [cmap(norm(v)) for v in mean_abs_shap]

    fig, ax = plt.subplots(figsize=(14, 5), dpi=300)
    ax.bar(wavenumber_axis, mean_abs_shap, width=2.0,
           color=colors, linewidth=0)

    annotate_chemical_peaks(ax, wavenumber_axis)

    ax.set_xlabel("Wavenumber (cm⁻¹)", fontsize=11)
    ax.set_ylabel("Mean |SHAP| (projected)", fontsize=11)
    ax.set_title(
        f"PCA-SHAP Feature Importance — {task_name}",
        fontsize=13, fontweight="bold",
    )
    ax.spines[["top", "right"]].set_visible(False)
    plt.tight_layout()

    if save_path is not None:
        save_path = Path(save_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=300, bbox_inches="tight")
        print(f"PCA-SHAP plot disimpan: {save_path}")

    return shap_wn, fig


# ── FUNGSI 4 ──────────────────────────────────────────────────────────────────

def annotate_chemical_peaks(
    ax,
    wavenumber_axis,
    peak_reference=None,
    y_position_ratio=0.85,
    color="#555555",
):
    """Tambahkan anotasi peak kimia pada matplotlib axes yang sudah ada.

    Parameters
    ----------
    ax : matplotlib.axes.Axes
        Axes target anotasi.
    wavenumber_axis : np.ndarray
        Array wavenumber untuk menentukan range yang valid.
    peak_reference : dict, optional
        {wavenumber: label}. Default: config.PEAK_REFERENCE.
    y_position_ratio : float
        Posisi vertikal teks relatif terhadap ylim (0–1). Default 0.85.
    color : str
        Warna garis vertikal dan teks label.

    Returns
    -------
    ax : matplotlib.axes.Axes
        Axes yang sama setelah anotasi ditambahkan.

    Notes
    -----
    Peak dengan jarak < 20 cm⁻¹ dari peak yang sudah dianotasi
    dilewati untuk menghindari overlap teks.
    """
    if peak_reference is None:
        peak_reference = config.PEAK_REFERENCE

    wn_min = float(wavenumber_axis.min())
    wn_max = float(wavenumber_axis.max())

    ymin, ymax = ax.get_ylim()
    y_text = ymin + (ymax - ymin) * y_position_ratio

    annotated = []
    for peak_wn in sorted(peak_reference.keys()):
        if peak_wn < wn_min or peak_wn > wn_max:
            continue
        if any(abs(peak_wn - prev) < 20 for prev in annotated):
            continue

        ax.axvline(
            peak_wn, color=color, linestyle=":", alpha=0.5, linewidth=0.8,
        )
        ax.text(
            peak_wn, y_text, str(peak_wn),
            rotation=90, fontsize=7, color=color,
            va="top", ha="right",
        )
        annotated.append(peak_wn)

    return ax


# ── FUNGSI 5 ──────────────────────────────────────────────────────────────────

def plot_feature_importance_summary(
    loadings_or_shap,
    wavenumber_axis,
    method_name,
    top_n=10,
    save_path=None,
):
    """Plot ringkasan top-N wavenumber paling penting dari LDA loading atau SHAP.

    Parameters
    ----------
    loadings_or_shap : np.ndarray, shape (N_WN,)
        Nilai kepentingan per wavenumber (scalar, bisa negatif).
    wavenumber_axis : np.ndarray, shape (N_WN,)
        Array wavenumber untuk label sumbu y.
    method_name : str
        Nama metode untuk judul plot (misal "LDA LD1" atau "PCA-SHAP Task 1").
    top_n : int
        Jumlah top wavenumber yang ditampilkan.
    save_path : Path or str, optional
        Path untuk menyimpan figure.

    Returns
    -------
    fig : matplotlib.figure.Figure
        Horizontal bar chart top-N wavenumber.
    """
    importance = np.abs(loadings_or_shap)
    top_idx    = np.argsort(importance)[::-1][:top_n]

    # Urutkan berdasarkan wavenumber untuk keterbacaan
    sorted_order  = np.argsort(wavenumber_axis[top_idx])
    top_idx_sorted = top_idx[sorted_order]

    top_wn   = wavenumber_axis[top_idx_sorted]
    top_vals = importance[top_idx_sorted]

    # Buat label: tambahkan nama ikatan jika dekat peak referensi (±30 cm⁻¹)
    labels = []
    for wn in top_wn:
        label = f"{wn:.0f} cm⁻¹"
        for ref_wn, ref_label in config.PEAK_REFERENCE.items():
            if abs(wn - ref_wn) <= 30:
                label = f"{wn:.0f} ({ref_label})"
                break
        labels.append(label)

    norm   = mpl.colors.Normalize(
        vmin=top_vals.min(), vmax=top_vals.max()
    )
    cmap   = mpl.colormaps["Blues_r"]
    colors = [cmap(norm(v)) for v in top_vals]

    fig, ax = plt.subplots(figsize=(10, 6), dpi=300)
    ax.barh(labels, top_vals, color=colors)
    ax.invert_yaxis()

    ax.set_xlabel("Importance (magnitude)", fontsize=11)
    ax.set_ylabel("Wavenumber", fontsize=11)
    ax.set_title(
        f"Top {top_n} Wavenumber Paling Informatif — {method_name}",
        fontsize=12, fontweight="bold",
    )
    ax.spines[["top", "right"]].set_visible(False)
    plt.tight_layout()

    if save_path is not None:
        save_path = Path(save_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=300, bbox_inches="tight")
        print(f"Importance summary plot disimpan: {save_path}")

    return fig


# ── SMOKE TEST ────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import numpy as np
    import sys
    sys.path.insert(0, "D:/evoo_sers_pipeline")
    import config
    from sklearn.pipeline import Pipeline
    from sklearn.decomposition import PCA
    from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
    from sklearn.svm import SVC
    from src.transforms import SNVTransformer

    print("=" * 55)
    print("SMOKE TEST — src/interpretation.py")
    print("=" * 55)

    np.random.seed(config.RANDOM_STATE)
    N_WN   = config.N_WN
    wn_axis = load_wavenumber_axis()

    # Test 1: load_wavenumber_axis
    test1 = (
        len(wn_axis) == N_WN and
        wn_axis.min() >= 400 and
        wn_axis.max() <= 3050
    )
    print(f"Test 1 — wavenumber_axis "
          f"shape={wn_axis.shape}, "
          f"range=[{wn_axis.min():.0f},"
          f"{wn_axis.max():.0f}]: "
          f"{'PASS' if test1 else 'FAIL'}")

    # Test 2: LDA discriminant loading dengan data dummy 6 kelas
    X_dummy = np.random.randn(120, N_WN)
    y_dummy = np.repeat(
        ["Pure_EVOOB", "Pure_CO",
         "Pure_KO", "Pure_SO",
         "Pure_TR", "Pure_PO"], 20,
    )
    pipe_lda = Pipeline([
        ("snv", SNVTransformer()),
        ("pca", PCA(
            n_components=10,
            random_state=config.RANDOM_STATE)),
        ("lda", LinearDiscriminantAnalysis(
            priors=[1 / 6] * 6,
            solver="svd")),
    ])
    pipe_lda.fit(X_dummy, y_dummy)
    try:
        loadings, fig_lda = lda_discriminant_loading(
            pipe_lda,
            wn_axis,
            class_names=["Pure_EVOOB", "Pure_CO",
                         "Pure_KO", "Pure_SO",
                         "Pure_TR", "Pure_PO"],
            save_path=None,
        )
        n_disc    = len(loadings)
        shapes_ok = all(len(v) == N_WN for v in loadings.values())
        test2     = (n_disc == 5 and shapes_ok)
        print(f"Test 2 — LDA loading "
              f"n_discriminants={n_disc}, "
              f"shape per loading=({N_WN},): "
              f"{'PASS' if test2 else 'FAIL'}")
        plt.close(fig_lda)
    except Exception as e:
        print(f"Test 2 — FAIL: {e}")
        test2 = False

    # Test 3: Verifikasi formula proyeksi w_wn = w_LDA @ P
    pca_test = pipe_lda.named_steps["pca"]
    lda_test = pipe_lda.named_steps["lda"]
    P        = pca_test.components_
    W        = lda_test.scalings_
    w_wn_manual = W[:, 0] @ P
    test3 = len(w_wn_manual) == N_WN
    print(f"Test 3 — Formula w_wn = w_LDA @ P "
          f"shape=({len(w_wn_manual)},): "
          f"{'PASS' if test3 else 'FAIL'}")

    # Test 4: annotate_chemical_peaks
    fig_test, ax_test = plt.subplots(figsize=(10, 4))
    ax_test.plot(wn_axis, np.random.randn(N_WN))
    try:
        ax_annotated = annotate_chemical_peaks(ax_test, wn_axis)
        test4 = ax_annotated is not None
        print(f"Test 4 — annotate_chemical_peaks: "
              f"{'PASS' if test4 else 'FAIL'}")
        plt.close(fig_test)
    except Exception as e:
        print(f"Test 4 — FAIL: {e}")
        test4 = False

    # Test 5: plot_feature_importance_summary
    dummy_importance = np.abs(np.random.randn(N_WN))
    try:
        fig_imp = plot_feature_importance_summary(
            dummy_importance,
            wn_axis,
            method_name="Test LDA",
            top_n=10,
            save_path=None,
        )
        test5 = fig_imp is not None
        print(f"Test 5 — feature importance "
              f"summary plot: "
              f"{'PASS' if test5 else 'FAIL'}")
        plt.close(fig_imp)
    except Exception as e:
        print(f"Test 5 — FAIL: {e}")
        test5 = False

    # Test 6: Verifikasi silent region 1800-2700 tidak ada di wavenumber_axis
    silent_mask = (wn_axis > 1800) & (wn_axis < 2700)
    no_silent   = not silent_mask.any()
    test6       = no_silent
    print(f"Test 6 — Silent region "
          f"1800-2700 tidak ada di "
          f"wavenumber_axis: "
          f"{'PASS' if test6 else 'FAIL'}")

    print("")
    print("=" * 55)
    all_pass = all([test1, test2, test3, test4, test5, test6])
    if all_pass:
        print("SEMUA TEST PASS — "
              "interpretation.py siap v")
        print("Catatan: PCA-SHAP tidak")
        print("ditest karena memerlukan")
        print("library shap yang diinstall")
        print("terpisah. Test akan dilakukan")
        print("saat eksekusi Task 3A/1.")
    else:
        print("ADA TEST GAGAL — "
              "periksa output di atas")
    print("=" * 55)
