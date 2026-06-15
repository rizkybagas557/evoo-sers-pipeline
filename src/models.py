"""
src/models.py
Stage 4c: Pipeline ML untuk Task 3A (identifikasi minyak murni)
dan Task 1 (deteksi pemalsuan biner).
"""

import numpy as np
import pandas as pd
import json
import joblib
from pathlib import Path
from sklearn.base import clone
from sklearn.pipeline import Pipeline
from sklearn.decomposition import PCA
from sklearn.discriminant_analysis import (
    LinearDiscriminantAnalysis,
    QuadraticDiscriminantAnalysis,
)
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import (
    StratifiedGroupKFold,
    LeaveOneGroupOut,
)
from sklearn.metrics import f1_score, matthews_corrcoef, roc_auc_score
from sklearn.preprocessing import LabelEncoder
import sys
sys.path.insert(0, "D:/evoo_sers_pipeline")
import config
from src.transforms import SNVTransformer
from src.evaluation import (
    majority_vote_vial,
    compute_classification_metrics,
    compute_youden_threshold,
    apply_threshold,
    compute_sensitivity_specificity,
    print_evaluation_report,
)


# ── HELPERS ───────────────────────────────────────────────────────────────────

def _get_vial_true_labels(y_spektra, vial_ids):
    """Return {vial_id: true_label}. All spectra from same vial share one label."""
    result = {}
    for y, vid in zip(y_spektra, vial_ids):
        if vid not in result:
            result[vid] = y
    return result


def _encode_if_strings(y):
    """If y contains strings, encode to int. Returns (y_encoded, LabelEncoder or None)."""
    y = np.asarray(y)
    if y.dtype.kind in ("U", "S", "O"):
        le = LabelEncoder()
        return le.fit_transform(y), le
    return y, None


# ── FUNGSI 1 ──────────────────────────────────────────────────────────────────

def get_X_y_from_split(
    split_json_path,
    metadata_path,
    X_preprocessed_path,
    label_col,
    filter_condition=None,
):
    """Load data sesuai file split JSON dan opsional filter kondisi.

    Returns dict: X_train, X_test, y_train, y_test, groups_train,
                  vial_ids_train, vial_ids_test, meta_train, meta_test.
    """
    split_json_path = Path(split_json_path)
    metadata_path = Path(metadata_path)
    X_preprocessed_path = Path(X_preprocessed_path)

    with open(split_json_path, "r") as f:
        split_dict = json.load(f)

    meta = pd.read_csv(metadata_path)
    X = np.load(X_preprocessed_path)

    if filter_condition is not None:
        for col, val in filter_condition.items():
            meta = meta[meta[col] == val]

    meta = meta[meta[label_col].notna()].copy()

    train_vials = {vid for vid, part in split_dict.items() if part == "train"}
    test_vials  = {vid for vid, part in split_dict.items() if part == "test"}

    # Warn about vials in split but missing from metadata
    meta_vials = set(meta["vial_id"].unique())
    missing = set(split_dict.keys()) - meta_vials
    if missing:
        print(f"  WARNING: {len(missing)} vial dari split tidak ada di metadata")

    meta_train = meta[meta["vial_id"].isin(train_vials)].copy()
    meta_test  = meta[meta["vial_id"].isin(test_vials)].copy()

    # Anti-leakage check
    overlap = set(meta_train["vial_id"].unique()) & set(meta_test["vial_id"].unique())
    if overlap:
        raise ValueError(f"Anti-leakage violation! Vial di train DAN test: {overlap}")

    # Use original DataFrame index to select rows from X
    X_train = X[meta_train.index.values]
    X_test  = X[meta_test.index.values]

    y_train        = meta_train[label_col].values
    y_test         = meta_test[label_col].values
    groups_train   = meta_train["vial_id"].values
    vial_ids_train = meta_train["vial_id"].values
    vial_ids_test  = meta_test["vial_id"].values

    unique_tr, counts_tr = np.unique(y_train, return_counts=True)
    print(f"Split '{split_json_path.name}' [{label_col}]:")
    print(f"  Train: {X_train.shape[0]} spektra, "
          f"{len(np.unique(vial_ids_train))} vial")
    print(f"  Test : {X_test.shape[0]} spektra, "
          f"{len(np.unique(vial_ids_test))} vial")
    print(f"  Distribusi train: "
          f"{dict(zip(unique_tr.tolist(), counts_tr.tolist()))}")

    return {
        "X_train":        X_train,
        "X_test":         X_test,
        "y_train":        y_train,
        "y_test":         y_test,
        "groups_train":   groups_train,
        "vial_ids_train": vial_ids_train,
        "vial_ids_test":  vial_ids_test,
        "meta_train":     meta_train,
        "meta_test":      meta_test,
    }


# ── FUNGSI 2 ──────────────────────────────────────────────────────────────────

def find_optimal_pca_components(
    X_train,
    y_train,
    groups_train,
    model_type,
    cv_splitter,
    n_min=None,
    n_max=None,
):
    """Cari n_components PCA optimal via CV pada training set (level spektrum)."""
    if n_min is None:
        n_min = config.PCA_N_MIN
    if n_max is None:
        n_max = config.PCA_N_MAX
    n_max = min(n_max, X_train.shape[1] - 1)

    y_enc, _ = _encode_if_strings(y_train)
    n_classes = len(np.unique(y_enc))

    if model_type == "lda":
        base_model = LinearDiscriminantAnalysis(
            priors=[1 / n_classes] * n_classes if n_classes == 6 else None,
            solver="svd",
        )
    else:
        base_model = SVC(
            kernel="rbf",
            class_weight="balanced",
            probability=True,
            random_state=config.RANDOM_STATE,
        )

    print(f"PCA search [{model_type}]: n={n_min}..{n_max}")
    print(f"{'n':>4} | {'Mean Macro-F1':>14}")
    print("-" * 22)

    cv_scores = {}
    for n in range(n_min, n_max + 1):
        pipe_temp = Pipeline([
            ("snv", SNVTransformer()),
            ("pca", PCA(n_components=n, random_state=config.RANDOM_STATE)),
            ("clf", clone(base_model)),
        ])
        fold_scores = []
        for tr_idx, val_idx in cv_splitter.split(X_train, y_enc, groups_train):
            try:
                pipe_temp.fit(X_train[tr_idx], y_enc[tr_idx])
                y_pred = pipe_temp.predict(X_train[val_idx])
                fold_scores.append(
                    f1_score(y_enc[val_idx], y_pred, average="macro", zero_division=0)
                )
            except Exception:
                fold_scores.append(0.0)
        cv_scores[n] = float(np.mean(fold_scores))

    n_optimal = max(cv_scores, key=cv_scores.get)
    for n, score in sorted(cv_scores.items()):
        marker = " <-- optimal" if n == n_optimal else ""
        print(f"{n:>4} | {score:>14.4f}{marker}")
    print(f"n_optimal = {n_optimal}")

    return n_optimal, cv_scores


# ── FUNGSI 3 ──────────────────────────────────────────────────────────────────

def build_pipeline(model_name, n_pca, task):
    """Buat sklearn Pipeline (SNV → PCA → Classifier) sesuai model dan task."""
    snv  = SNVTransformer()
    pca  = PCA(n_components=n_pca, random_state=config.RANDOM_STATE)
    task = str(task).lower()
    name = str(model_name).lower()

    if task == "3a":
        if name == "lda":
            clf = LinearDiscriminantAnalysis(priors=[1 / 6] * 6, solver="svd")
        elif name == "svm":
            clf = SVC(kernel="rbf", class_weight="balanced",
                      probability=True, random_state=config.RANDOM_STATE)
        elif name == "knn":
            clf = KNeighborsClassifier()
        elif name == "qda":
            clf = QuadraticDiscriminantAnalysis()
        else:
            raise ValueError(f"Model '{name}' tidak dikenal untuk task '3a'")

    elif task == "1":
        if name == "svm":
            clf = SVC(kernel="rbf", class_weight="balanced",
                      probability=True, random_state=config.RANDOM_STATE)
        elif name == "rf":
            clf = RandomForestClassifier(
                class_weight="balanced",
                random_state=config.RANDOM_STATE,
                n_estimators=100,
            )
        elif name == "lda":
            clf = LinearDiscriminantAnalysis(solver="svd")
        elif name == "knn":
            clf = KNeighborsClassifier()
        elif name == "lr":
            clf = LogisticRegression(
                class_weight="balanced",
                random_state=config.RANDOM_STATE,
                max_iter=1000,
            )
        else:
            raise ValueError(f"Model '{name}' tidak dikenal untuk task '1'")
    else:
        raise ValueError(f"Task '{task}' tidak dikenal, gunakan '3a' atau '1'")

    return Pipeline([("snv", snv), ("pca", pca), (name, clf)])


# ── FUNGSI 4 ──────────────────────────────────────────────────────────────────

def run_cv_task3a(X_train, y_train, groups_train, vial_ids_train, n_pca):
    """CV Task 3A: StratifiedGroupKFold k=4, metrik di level vial.

    Label string diencode ke int agar majority_vote_vial bekerja.
    Returns dict {model_name: metrics, 'label_encoder': le, 'class_names': list}.
    """
    le    = LabelEncoder()
    y_enc = le.fit_transform(y_train)
    n_cls = len(le.classes_)

    cv        = StratifiedGroupKFold(n_splits=config.CV_FOLD_TASK3A)
    use_logo  = False

    for tr_idx, _ in cv.split(X_train, y_enc, groups_train):
        vials_tr = groups_train[tr_idx]
        for cls in range(n_cls):
            cls_mask   = y_enc[tr_idx] == cls
            n_cls_vial = len(np.unique(vials_tr[cls_mask]))
            if n_cls_vial < 2:
                use_logo = True
                break
        if use_logo:
            break

    if use_logo:
        print("WARNING: Fallback ke LOVO-CV (ada kelas <2 vial di satu fold)")
        cv = LeaveOneGroupOut()
    else:
        print(f"CV Task 3A: StratifiedGroupKFold k={config.CV_FOLD_TASK3A}")

    results = {}
    for model_name in ("lda", "svm", "knn", "qda"):
        print(f"\n  CV [{model_name.upper()}]...")
        pipe = build_pipeline(model_name, n_pca, "3a")

        fold_f1  = []
        fold_mcc = []

        for fold_i, (tr_idx, val_idx) in enumerate(
            cv.split(X_train, y_enc, groups_train)
        ):
            pipe_fold = clone(pipe)
            try:
                pipe_fold.fit(X_train[tr_idx], y_enc[tr_idx])
                preds  = pipe_fold.predict(X_train[val_idx])
                probas = pipe_fold.predict_proba(X_train[val_idx])
                vid_val = vial_ids_train[val_idx]

                vp, _ = majority_vote_vial(preds, probas, vid_val)
                vt     = _get_vial_true_labels(y_enc[val_idx], vid_val)

                vids_u    = list(vp.keys())
                yp_vial   = np.array([vp[v] for v in vids_u])
                yt_vial   = np.array([vt[v] for v in vids_u])

                fold_f1.append(
                    f1_score(yt_vial, yp_vial, average="macro", zero_division=0)
                )
                fold_mcc.append(matthews_corrcoef(yt_vial, yp_vial))

            except Exception as exc:
                print(f"    fold {fold_i+1} gagal: {exc}")
                fold_f1.append(0.0)
                fold_mcc.append(0.0)

        results[model_name] = {
            "macro_f1_mean": float(np.mean(fold_f1)),
            "macro_f1_std":  float(np.std(fold_f1)),
            "mcc_mean":      float(np.mean(fold_mcc)),
            "mcc_std":       float(np.std(fold_mcc)),
            "fold_macro_f1": fold_f1,
            "fold_mcc":      fold_mcc,
            "n_folds":       len(fold_f1),
        }
        print(
            f"    Macro-F1 = {results[model_name]['macro_f1_mean']:.4f}"
            f" ± {results[model_name]['macro_f1_std']:.4f}  "
            f"MCC = {results[model_name]['mcc_mean']:.4f}"
            f" ± {results[model_name]['mcc_std']:.4f}"
        )

    results["label_encoder"] = le
    results["class_names"]   = list(le.classes_)
    return results


# ── FUNGSI 5 ──────────────────────────────────────────────────────────────────

def run_cv_task1(X_train, y_train, groups_train, vial_ids_train, n_pca):
    """CV Task 1: StratifiedGroupKFold k=5 + Youden's J theta* dari SVM.

    Returns dict {model_name: metrics, 'theta_star': float}.
    """
    y_train = np.asarray(y_train, dtype=int)
    cv      = StratifiedGroupKFold(n_splits=config.CV_FOLD_TASK1)
    print(f"CV Task 1: StratifiedGroupKFold k={config.CV_FOLD_TASK1}")

    cv_proba_svm = []
    cv_true_svm  = []
    results      = {}

    for model_name in ("svm", "rf", "lda", "knn", "lr"):
        print(f"\n  CV [{model_name.upper()}]...")
        pipe = build_pipeline(model_name, n_pca, "1")

        fold_f1  = []
        fold_mcc = []
        fold_auc = []

        for fold_i, (tr_idx, val_idx) in enumerate(
            cv.split(X_train, y_train, groups_train)
        ):
            pipe_fold = clone(pipe)
            try:
                pipe_fold.fit(X_train[tr_idx], y_train[tr_idx])
                preds  = pipe_fold.predict(X_train[val_idx])
                probas = pipe_fold.predict_proba(X_train[val_idx])
                vid_val = vial_ids_train[val_idx]

                vp, vpr = majority_vote_vial(preds, probas, vid_val)
                vt       = _get_vial_true_labels(y_train[val_idx], vid_val)

                vids_u      = list(vp.keys())
                yp_vial     = np.array([vp[v]    for v in vids_u])
                yt_vial     = np.array([vt[v]    for v in vids_u])
                yproba_vial = np.array([vpr[v][1] for v in vids_u])

                fold_f1.append(
                    f1_score(yt_vial, yp_vial, average="macro", zero_division=0)
                )
                fold_mcc.append(matthews_corrcoef(yt_vial, yp_vial))

                if len(np.unique(yt_vial)) > 1:
                    fold_auc.append(float(roc_auc_score(yt_vial, yproba_vial)))
                else:
                    fold_auc.append(0.0)

                if model_name == "svm":
                    cv_proba_svm.append(yproba_vial)
                    cv_true_svm.append(yt_vial)

            except Exception as exc:
                print(f"    fold {fold_i+1} gagal: {exc}")
                fold_f1.append(0.0)
                fold_mcc.append(0.0)
                fold_auc.append(0.0)

        results[model_name] = {
            "macro_f1_mean": float(np.mean(fold_f1)),
            "macro_f1_std":  float(np.std(fold_f1)),
            "mcc_mean":      float(np.mean(fold_mcc)),
            "mcc_std":       float(np.std(fold_mcc)),
            "auc_roc_mean":  float(np.mean(fold_auc)),
            "auc_roc_std":   float(np.std(fold_auc)),
            "fold_macro_f1": fold_f1,
            "fold_mcc":      fold_mcc,
            "fold_auc_roc":  fold_auc,
            "n_folds":       len(fold_f1),
        }
        print(
            f"    Macro-F1 = {results[model_name]['macro_f1_mean']:.4f}"
            f" ± {results[model_name]['macro_f1_std']:.4f}  "
            f"MCC = {results[model_name]['mcc_mean']:.4f}"
            f" ± {results[model_name]['mcc_std']:.4f}  "
            f"AUC = {results[model_name]['auc_roc_mean']:.4f}"
            f" ± {results[model_name]['auc_roc_std']:.4f}"
        )

    theta_star = 0.5
    if cv_proba_svm:
        theta_star, _ = compute_youden_threshold(cv_proba_svm, cv_true_svm)
        print(f"\n  SVM Youden theta* = {theta_star:.4f}")
    results["theta_star"] = theta_star

    return results


# ── FUNGSI 6 ──────────────────────────────────────────────────────────────────

def train_final_model(pipeline, X_train, y_train, save_path=None):
    """Latih pipeline pada seluruh training set dan opsional simpan ke disk."""
    pipeline.fit(X_train, y_train)
    if save_path is not None:
        save_path = Path(save_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(pipeline, save_path)
        print(f"Model disimpan: {save_path}")
    return pipeline


# ── FUNGSI 7 ──────────────────────────────────────────────────────────────────

def evaluate_on_test(
    fitted_pipeline,
    X_test,
    y_test,
    vial_ids_test,
    task,
    theta_star=None,
    class_names=None,
):
    """Evaluasi model pada test set, agregasi ke level vial.

    Untuk Task 1 dengan theta_star: gunakan Youden threshold.
    Untuk Task 3A: label string diencode sebelum majority_vote_vial.
    """
    task   = str(task).lower()
    y_test = np.asarray(y_test)

    probas = fitted_pipeline.predict_proba(X_test)
    preds  = fitted_pipeline.predict(X_test)

    # Encode string predictions agar majority_vote_vial bekerja
    is_str = preds.dtype.kind in ("U", "S", "O")
    if is_str:
        all_labels = np.unique(
            np.concatenate([y_test.astype(str), preds.astype(str)])
        )
        le         = LabelEncoder().fit(all_labels)
        preds_enc  = le.transform(preds)
        y_test_enc = le.transform(y_test.astype(str))
        if class_names is None:
            class_names = list(le.classes_)
    else:
        preds_enc  = preds.astype(int)
        y_test_enc = y_test.astype(int)

    vp, vpr = majority_vote_vial(preds_enc, probas, vial_ids_test)
    vt       = _get_vial_true_labels(y_test_enc, vial_ids_test)

    vids_u    = list(vp.keys())
    yp_vial   = np.array([vp[v] for v in vids_u])
    yt_vial   = np.array([vt[v] for v in vids_u])

    if task == "1":
        yproba_vial  = np.array([vpr[v][1] for v in vids_u])
        task_label   = "Task 1"

        if theta_star is not None:
            yp_vial    = apply_threshold(yproba_vial, theta_star)
            task_label = f"Task 1 (theta*={theta_star:.4f})"

        metrics = compute_classification_metrics(
            yt_vial, yp_vial, yproba_vial,
            task_name=task_label,
            class_names=class_names,
        )
        if theta_star is not None:
            metrics["theta_star"] = theta_star

    else:
        metrics = compute_classification_metrics(
            yt_vial, yp_vial,
            task_name="Task 3A",
            class_names=class_names,
        )

    print_evaluation_report(
        metrics,
        task_name=metrics.get("task_name", task),
        theta_star=theta_star,
    )
    return metrics


# ── SMOKE TEST ────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import sys
    sys.path.insert(0, "D:/evoo_sers_pipeline")
    import config
    import numpy as np

    print("=" * 55)
    print("SMOKE TEST — src/models.py")
    print("=" * 55)

    # Test 1: build_pipeline Task 3A LDA
    pipe_lda = build_pipeline("lda", 10, "3a")
    test1 = (
        hasattr(pipe_lda, "fit") and
        len(pipe_lda.steps) == 3 and
        pipe_lda.steps[0][0] == "snv" and
        pipe_lda.steps[1][0] == "pca" and
        pipe_lda.steps[2][0] == "lda"
    )
    print(f"Test 1 — Pipeline Task3A LDA "
          f"(3 steps SNV>PCA>LDA): "
          f"{'PASS' if test1 else 'FAIL'}")

    # Test 2: build_pipeline Task 1 SVM
    pipe_svm = build_pipeline("svm", 10, "1")
    test2 = (
        pipe_svm.steps[2][0] == "svm" and
        pipe_svm.steps[2][1].class_weight == "balanced"
    )
    print(f"Test 2 — Pipeline Task1 SVM "
          f"class_weight=balanced: "
          f"{'PASS' if test2 else 'FAIL'}")

    # Test 3: LDA priors seragam Task 3A
    lda_model = pipe_lda.steps[2][1]
    prior_ok = (
        lda_model.priors is not None and
        len(lda_model.priors) == 6 and
        abs(sum(lda_model.priors) - 1.0) < 1e-10
    )
    print(f"Test 3 — LDA prior seragam "
          f"6 kelas sum=1.0: "
          f"{'PASS' if prior_ok else 'FAIL'}")

    # Test 4: Pipeline bisa fit data dummy
    np.random.seed(config.RANDOM_STATE)
    X_dummy = np.random.randn(60, 325)
    y_dummy_3a = np.repeat(
        ["Pure_EVOOB", "Pure_CO", "Pure_KO",
         "Pure_SO", "Pure_TR", "Pure_PO"],
        10,
    )
    try:
        pipe_lda.fit(X_dummy, y_dummy_3a)
        pred = pipe_lda.predict(X_dummy[:6])
        test4 = len(pred) == 6
        print(f"Test 4 — Pipeline fit+predict "
              f"data dummy: "
              f"{'PASS' if test4 else 'FAIL'}")
    except Exception as e:
        print(f"Test 4 — FAIL: {e}")

    # Test 5: get_X_y_from_split Task 3A
    try:
        data = get_X_y_from_split(
            config.SPLITS_DIR / "split_task3a.json",
            config.METADATA_PATH,
            config.PROCESSED_DIR / "X_preprocessed.npy",
            label_col="label_full",
        )
        test5 = (
            data["X_train"].shape[1] == 325 and
            data["X_test"].shape[1] == 325 and
            len(data["vial_ids_test"]) > 0
        )
        print(f"Test 5 — get_X_y_from_split "
              f"Task3A shape benar: "
              f"{'PASS' if test5 else 'FAIL'}")
        print(f"  Train spektra: {data['X_train'].shape[0]}")
        print(f"  Test spektra : {data['X_test'].shape[0]}")
        print(f"  Kelas unik   : {np.unique(data['y_train'])}")
    except Exception as e:
        print(f"Test 5 — FAIL: {e}")

    # Test 6: get_X_y_from_split Task 1
    try:
        data1 = get_X_y_from_split(
            config.SPLITS_DIR / "split_120vials_base.json",
            config.METADATA_PATH,
            config.PROCESSED_DIR / "X_preprocessed.npy",
            label_col="label_binary",
        )
        n_train_pure = (data1["y_train"] == 0).sum()
        n_train_camp = (data1["y_train"] == 1).sum()
        rasio = n_train_camp / max(n_train_pure, 1)
        # Rasio ekspektasi 7.9 bukan 11.0
        # karena EVOOB memiliki 2 drop/vial
        # menghasilkan 24 spektra vs campuran
        # yang rata-rata ~17 spektra/vial
        # Rasio level vial = 1:11
        # Rasio level spektrum = 1:7.9
        test6 = (
            data1["X_train"].shape[1] == 325 and
            abs(rasio - 8.0) < 2.0
        )
        print(f"Test 6 — get_X_y_from_split "
              f"Task1 imbalance ~1:11: "
              f"{'PASS' if test6 else 'FAIL'}")
        print(f"  Train pure  : {n_train_pure}")
        print(f"  Train camp  : {n_train_camp}")
        print(f"  Rasio       : 1:{rasio:.1f}")
    except Exception as e:
        print(f"Test 6 — FAIL: {e}")

    print("")
    print("=" * 55)
    print("Smoke test selesai.")
    print("Fungsi CV dan evaluasi test set")
    print("akan diverifikasi saat eksekusi")
    print("Task 3A dan Task 1.")
    print("=" * 55)
