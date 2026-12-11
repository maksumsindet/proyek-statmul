"""Supervised learning pipelines, evaluation metrics, and Plotly visualizations."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import (
    AdaBoostClassifier,
    AdaBoostRegressor,
    BaggingClassifier,
    BaggingRegressor,
    GradientBoostingClassifier,
    GradientBoostingRegressor,
    RandomForestClassifier,
    RandomForestRegressor,
)
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    precision_score,
    r2_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, PolynomialFeatures, SplineTransformer, StandardScaler
from sklearn.svm import SVC, SVR
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

from src.styles import CHART_COLORS, PALETTE, apply_chart_theme

CLASSIFICATION_ALGORITHMS: list[str] = [
    "Random Forest Classifier",
    "Decision Tree Classifier",
    "Support Vector Machine (SVC)",
    "AdaBoost Classifier",
    "Bagging Classifier",
    "Gradient Boosting Classifier",
    "Logistic Regression",
]

REGRESSION_ALGORITHMS: list[str] = [
    "Random Forest Regressor",
    "Decision Tree Regressor",
    "Support Vector Regression (SVR)",
    "Regresi Nonlinear (Polinomial / Spline)",
    "AdaBoost Regressor",
    "Bagging Regressor",
    "Gradient Boosting Regressor",
]

ALGORITHM_NOTES: dict[str, str] = {
    "Random Forest Classifier": (
        "Ensemble berbasis banyak pohon keputusan dengan bootstrap aggregating dan pemilihan "
        "fitur acak untuk menekan variansi serta risiko overfitting."
    ),
    "Decision Tree Classifier": (
        "Model pohon keputusan tunggal yang mempartisi ruang fitur secara hierarkis berdasarkan "
        "kriteria Gini atau Entropy sehingga aturan prediksinya mudah diinterpretasikan."
    ),
    "Support Vector Machine (SVC)": (
        "Mencari hyperplane pemisah dengan margin maksimal di ruang fitur asli maupun "
        "berdimensi lebih tinggi melalui fungsi kernel."
    ),
    "AdaBoost Classifier": (
        "Metode boosting sekuensial yang menaikkan bobot observasi salah klasifikasi pada "
        "iterasi berikutnya agar pohon lemah saling melengkapi."
    ),
    "Bagging Classifier": (
        "Melatih beberapa pohon keputusan pada sampel bootstrap yang berbeda lalu "
        "menggabungkan suara mayoritas untuk menstabilkan prediksi."
    ),
    "Gradient Boosting Classifier": (
        "Membangun pohon secara bertahap untuk meminimalkan fungsi rugi gradien sehingga "
        "mampu menangkap pola nonlinear yang kompleks."
    ),
    "Logistic Regression": (
        "Model probabilistik linear yang memetakan kombinasi linear fitur ke peluang kelas "
        "menggunakan fungsi logit atau softmax."
    ),
    "Random Forest Regressor": (
        "Rata-rata prediksi dari banyak pohon regresi teracak untuk menghasilkan estimasi "
        "numerik yang stabil terhadap outlier fitur."
    ),
    "Decision Tree Regressor": (
        "Mempartisi data menjadi wilayah homogen dan memprediksi rata-rata nilai target pada "
        "setiap daun pohon."
    ),
    "Support Vector Regression (SVR)": (
        "Memasang fungsi regresi di dalam pita toleransi epsilon dengan penalti untuk deviasi "
        "di luar margin serta dukungan kernel nonlinear."
    ),
    "Regresi Nonlinear (Polinomial / Spline)": (
        "Mengubah fitur numerik menjadi basis polinomial atau B-spline lalu mengestimasi "
        "hubungan lengkung menggunakan regresi teratur Ridge."
    ),
    "AdaBoost Regressor": (
        "Menggabungkan beberapa pohon regresi secara adaptif dengan memberi bobot lebih besar "
        "pada observasi bererror tinggi."
    ),
    "Bagging Regressor": (
        "Merata-ratakan keluaran dari banyak estimator regresi berbasis sampel bootstrap guna "
        "mengurangi variansi prediksi."
    ),
    "Gradient Boosting Regressor": (
        "Memasang pohon regresi secara bertahap terhadap residual negatif model sebelumnya "
        "untuk meningkatkan akurasi numerik."
    ),
}


def get_algorithm_notes(algo_name: str) -> str:
    """Return concise Indonesian methodological note for a supervised algorithm."""
    return ALGORITHM_NOTES.get(algo_name, "Algoritma pembelajaran terawasi berbasis CPU.")


def _build_estimator(
    task: str,
    algo_name: str,
    params: dict[str, Any],
    random_state: int,
) -> Any:
    """Instantiate scikit-learn estimator from UI parameter dictionary."""
    if task == "Klasifikasi":
        if algo_name == "Random Forest Classifier":
            max_depth = params.get("max_depth")
            return RandomForestClassifier(
                n_estimators=int(params.get("n_estimators", 100)),
                max_depth=None if max_depth in (None, 0) else int(max_depth),
                criterion=params.get("criterion", "gini"),
                random_state=random_state,
            )
        if algo_name == "Decision Tree Classifier":
            max_depth = params.get("max_depth")
            return DecisionTreeClassifier(
                max_depth=None if max_depth in (None, 0) else int(max_depth),
                min_samples_split=int(params.get("min_samples_split", 2)),
                criterion=params.get("criterion", "gini"),
                random_state=random_state,
            )
        if algo_name == "Support Vector Machine (SVC)":
            return SVC(
                C=float(params.get("C", 1.0)),
                kernel=params.get("kernel", "rbf"),
                gamma=params.get("gamma", "scale"),
                probability=True,
                random_state=random_state,
            )
        if algo_name == "AdaBoost Classifier":
            return AdaBoostClassifier(
                n_estimators=int(params.get("n_estimators", 50)),
                learning_rate=float(params.get("learning_rate", 1.0)),
                random_state=random_state,
            )
        if algo_name == "Bagging Classifier":
            return BaggingClassifier(
                n_estimators=int(params.get("n_estimators", 30)),
                max_samples=float(params.get("max_samples", 0.8)),
                random_state=random_state,
            )
        if algo_name == "Gradient Boosting Classifier":
            return GradientBoostingClassifier(
                n_estimators=int(params.get("n_estimators", 100)),
                learning_rate=float(params.get("learning_rate", 0.1)),
                max_depth=int(params.get("max_depth", 3)),
                random_state=random_state,
            )
        if algo_name == "Logistic Regression":
            return LogisticRegression(
                C=float(params.get("C", 1.0)),
                max_iter=int(params.get("max_iter", 500)),
                random_state=random_state,
            )
    else:
        if algo_name == "Random Forest Regressor":
            max_depth = params.get("max_depth")
            return RandomForestRegressor(
                n_estimators=int(params.get("n_estimators", 100)),
                max_depth=None if max_depth in (None, 0) else int(max_depth),
                random_state=random_state,
            )
        if algo_name == "Decision Tree Regressor":
            max_depth = params.get("max_depth")
            return DecisionTreeRegressor(
                max_depth=None if max_depth in (None, 0) else int(max_depth),
                min_samples_split=int(params.get("min_samples_split", 2)),
                random_state=random_state,
            )
        if algo_name == "Support Vector Regression (SVR)":
            return SVR(
                C=float(params.get("C", 1.0)),
                kernel=params.get("kernel", "rbf"),
                epsilon=float(params.get("epsilon", 0.1)),
            )
        if algo_name == "Regresi Nonlinear (Polinomial / Spline)":
            return Ridge(alpha=float(params.get("alpha", 1.0)))
        if algo_name == "AdaBoost Regressor":
            return AdaBoostRegressor(
                n_estimators=int(params.get("n_estimators", 50)),
                learning_rate=float(params.get("learning_rate", 1.0)),
                random_state=random_state,
            )
        if algo_name == "Bagging Regressor":
            return BaggingRegressor(
                n_estimators=int(params.get("n_estimators", 30)),
                max_samples=float(params.get("max_samples", 0.8)),
                random_state=random_state,
            )
        if algo_name == "Gradient Boosting Regressor":
            return GradientBoostingRegressor(
                n_estimators=int(params.get("n_estimators", 100)),
                learning_rate=float(params.get("learning_rate", 0.1)),
                max_depth=int(params.get("max_depth", 3)),
                random_state=random_state,
            )

    raise ValueError(f"Algoritma '{algo_name}' tidak dikenali untuk tugas '{task}'.")


def _extract_feature_importance(pipeline: Pipeline) -> pd.DataFrame | None:
    """Extract feature importance or absolute coefficients from fitted pipeline."""
    pre = pipeline.named_steps["preprocessor"]
    model = pipeline.named_steps["model"]
    try:
        feature_names = list(pre.get_feature_names_out())
    except Exception:
        return None

    # Expand feature names if nonlinear basis step exists
    if "nonlinear_basis" in pipeline.named_steps:
        basis = pipeline.named_steps["nonlinear_basis"]
        try:
            feature_names = list(basis.get_feature_names_out(feature_names))
        except Exception:
            pass

    importances: np.ndarray | None = None
    if hasattr(model, "feature_importances_"):
        importances = np.asarray(model.feature_importances_, dtype=float)
    elif hasattr(model, "coef_"):
        coef = np.asarray(model.coef_, dtype=float)
        importances = np.mean(np.abs(coef), axis=0) if coef.ndim > 1 else np.abs(coef)

    if importances is None or len(importances) != len(feature_names):
        return None

    fi_df = pd.DataFrame({"Fitur": feature_names, "Kepentingan": importances})
    fi_df = fi_df.sort_values("Kepentingan", ascending=False).head(15).reset_index(drop=True)
    return fi_df


def run_supervised_analysis(
    df: pd.DataFrame,
    target_col: str,
    feature_cols: list[str],
    task: str,
    algo_name: str,
    params: dict[str, Any],
    test_size: float = 0.2,
    random_state: int = 42,
    impute_strategy: str = "median",
    scale_numeric: bool = True,
) -> dict[str, Any]:
    """Run leak-free supervised preprocessing, train/test split, fitting, and evaluation."""
    if not feature_cols:
        raise ValueError("Pilih minimal satu variabel fitur sebelum menjalankan model.")
    if target_col in feature_cols:
        raise ValueError("Variabel target tidak boleh ikut dipilih sebagai variabel fitur.")

    work_df = df[feature_cols + [target_col]].copy()
    initial_rows = len(work_df)
    work_df = work_df.dropna(subset=[target_col])
    dropped_target_na = initial_rows - len(work_df)

    if impute_strategy == "hapus_baris":
        before_drop = len(work_df)
        work_df = work_df.dropna()
        dropped_feature_na = before_drop - len(work_df)
    else:
        dropped_feature_na = 0

    if len(work_df) < 10:
        raise ValueError(
            f"Observasi valid terlalu sedikit ({len(work_df)} baris). Minimal diperlukan 10 baris valid."
        )

    X = work_df[feature_cols]
    y = work_df[target_col]

    if task == "Klasifikasi":
        if pd.api.types.is_float_dtype(y) and y.nunique() > 20:
            raise ValueError(
                f"Variabel '{target_col}' bertipe numerik kontinu dengan {y.nunique()} nilai unik. "
                "Pilih tugas Regresi atau pilih kolom kategori sebagai target."
            )
        y = y.astype(str)
        n_classes = int(y.nunique())
        if n_classes < 2:
            raise ValueError("Klasifikasi membutuhkan minimal 2 kelas target yang berbeda.")

        class_counts = y.value_counts()
        n_test_est = max(1, int(round(len(work_df) * test_size)))
        can_stratify = bool(class_counts.min() >= 2 and n_test_est >= n_classes)
        stratify_arg = y if can_stratify else None
        split_note = (
            "Stratified split aktif untuk menjaga proporsi kelas."
            if can_stratify
            else "Stratified split dilewati karena ada kelas dengan jumlah sampel sangat kecil."
        )
    else:
        y_num = pd.to_numeric(y, errors="coerce")
        if y_num.isna().any():
            raise ValueError(
                f"Variabel target '{target_col}' mengandung nilai non-numerik sehingga tidak dapat dijalankan sebagai Regresi."
            )
        y = y_num.astype(float)
        stratify_arg = None
        split_note = "Pembagian acak data latih dan data uji."

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=float(test_size),
        random_state=int(random_state),
        stratify=stratify_arg,
    )

    num_cols = X_train.select_dtypes(include=["number"]).columns.tolist()
    cat_cols = [c for c in feature_cols if c not in num_cols]

    transformers: list[tuple[str, Any, list[str]]] = []
    if num_cols:
        num_steps: list[tuple[str, Any]] = []
        if impute_strategy in ("median", "mean"):
            num_steps.append(("imputer", SimpleImputer(strategy=impute_strategy)))
        if scale_numeric:
            num_steps.append(("scaler", StandardScaler()))
        if not num_steps:
            num_steps.append(("imputer", SimpleImputer(strategy="median")))
        transformers.append(("num", Pipeline(num_steps), num_cols))

    if cat_cols:
        cat_pipe = Pipeline(
            [
                ("imputer", SimpleImputer(strategy="most_frequent")),
                ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
            ]
        )
        transformers.append(("cat", cat_pipe, cat_cols))

    preprocessor = ColumnTransformer(transformers=transformers, verbose_feature_names_out=False)

    steps: list[tuple[str, Any]] = [("preprocessor", preprocessor)]
    if task == "Regresi" and algo_name == "Regresi Nonlinear (Polinomial / Spline)":
        basis_type = params.get("basis", "Polinomial")
        degree = int(params.get("degree", 2))
        if basis_type == "B-Spline":
            steps.append(
                ("nonlinear_basis", SplineTransformer(n_knots=int(params.get("n_knots", 5)), degree=degree))
            )
        else:
            steps.append(("nonlinear_basis", PolynomialFeatures(degree=degree, include_bias=False)))

    estimator = _build_estimator(task, algo_name, params, random_state=int(random_state))
    steps.append(("model", estimator))

    pipeline = Pipeline(steps)
    pipeline.fit(X_train, y_train)

    y_pred = pipeline.predict(X_test)
    fi_df = _extract_feature_importance(pipeline)

    result: dict[str, Any] = {
        "task": task,
        "algorithm": algo_name,
        "target_col": target_col,
        "feature_cols": list(feature_cols),
        "params": dict(params),
        "test_size": float(test_size),
        "n_total_used": int(len(work_df)),
        "n_train": int(len(X_train)),
        "n_test": int(len(X_test)),
        "dropped_target_na": int(dropped_target_na),
        "dropped_feature_na": int(dropped_feature_na),
        "split_note": split_note,
        "scale_numeric": bool(scale_numeric),
        "impute_strategy": impute_strategy,
        "feature_importance": fi_df,
    }

    if task == "Klasifikasi":
        labels = sorted(y.unique().tolist())
        acc = float(accuracy_score(y_test, y_pred))
        prec = float(precision_score(y_test, y_pred, average="weighted", zero_division=0))
        rec = float(recall_score(y_test, y_pred, average="weighted", zero_division=0))
        f1_w = float(f1_score(y_test, y_pred, average="weighted", zero_division=0))
        f1_m = float(f1_score(y_test, y_pred, average="macro", zero_division=0))

        cm = confusion_matrix(y_test, y_pred, labels=labels)
        report_dict = classification_report(
            y_test, y_pred, labels=labels, output_dict=True, zero_division=0
        )
        report_df = pd.DataFrame(report_dict).T.reset_index().rename(columns={"index": "Kelas / Ringkasan"})

        roc_auc_val: float | None = None
        roc_data: dict[str, Any] | None = None
        pred_df = X_test.copy()
        pred_df[f"Aktual ({target_col})"] = y_test.values
        pred_df[f"Prediksi ({target_col})"] = y_pred
        pred_df["Status_Prediksi"] = np.where(y_test.values == y_pred, "Benar", "Salah")

        if hasattr(pipeline, "predict_proba"):
            proba = pipeline.predict_proba(X_test)
            model_classes = [str(c) for c in pipeline.classes_]
            for idx, cls_name in enumerate(model_classes):
                pred_df[f"Prob_{cls_name}"] = np.round(proba[:, idx], 4)

            if len(model_classes) == 2 and y_test.nunique() == 2:
                pos_label = model_classes[1]
                y_bin = (y_test.values == pos_label).astype(int)
                roc_auc_val = float(roc_auc_score(y_bin, proba[:, 1]))
                fpr, tpr, _ = roc_curve(y_bin, proba[:, 1])
                roc_data = {"fpr": fpr, "tpr": tpr, "auc": roc_auc_val, "pos_label": pos_label}
            elif len(model_classes) > 2 and y_test.nunique() == len(model_classes):
                try:
                    roc_auc_val = float(
                        roc_auc_score(y_test, proba, multi_class="ovr", labels=model_classes)
                    )
                except Exception:
                    roc_auc_val = None

        result.update(
            {
                "metrics": {
                    "Accuracy": acc,
                    "Precision (Weighted)": prec,
                    "Recall (Weighted)": rec,
                    "F1-Score (Weighted)": f1_w,
                    "F1-Score (Macro)": f1_m,
                    "ROC-AUC": roc_auc_val,
                },
                "labels": labels,
                "confusion_matrix": cm,
                "classification_report": report_df,
                "roc_data": roc_data,
                "predictions_df": pred_df.reset_index(drop=True),
            }
        )
    else:
        y_true_arr = np.asarray(y_test, dtype=float)
        y_pred_arr = np.asarray(y_pred, dtype=float)
        residuals = y_true_arr - y_pred_arr

        r2 = float(r2_score(y_true_arr, y_pred_arr))
        n_test = len(y_true_arr)
        n_feat_transformed = len(fi_df) if fi_df is not None else len(feature_cols)
        if n_test - n_feat_transformed - 1 > 0:
            adj_r2: float | None = float(1.0 - (1.0 - r2) * (n_test - 1) / (n_test - n_feat_transformed - 1))
        else:
            adj_r2 = None

        rmse = float(np.sqrt(mean_squared_error(y_true_arr, y_pred_arr)))
        mae = float(mean_absolute_error(y_true_arr, y_pred_arr))

        nonzero_mask = np.abs(y_true_arr) > 1e-9
        if np.any(nonzero_mask):
            mape: float | None = float(
                np.mean(np.abs((y_true_arr[nonzero_mask] - y_pred_arr[nonzero_mask]) / y_true_arr[nonzero_mask]))
                * 100.0
            )
        else:
            mape = None

        pred_df = X_test.copy()
        pred_df[f"Aktual ({target_col})"] = y_true_arr
        pred_df[f"Prediksi ({target_col})"] = np.round(y_pred_arr, 4)
        pred_df["Residual"] = np.round(residuals, 4)
        pred_df["Abs_Error"] = np.round(np.abs(residuals), 4)

        result.update(
            {
                "metrics": {
                    "R2": r2,
                    "Adjusted R2": adj_r2,
                    "RMSE": rmse,
                    "MAE": mae,
                    "MAPE (%)": mape,
                },
                "y_test": y_true_arr,
                "y_pred": y_pred_arr,
                "residuals": residuals,
                "predictions_df": pred_df.reset_index(drop=True),
            }
        )

    return result


def plot_confusion_matrix(cm: np.ndarray, labels: list[str]) -> go.Figure:
    """Create annotated confusion matrix heatmap."""
    fig = px.imshow(
        cm,
        x=labels,
        y=labels,
        text_auto=True,
        color_continuous_scale=[[0.0, "#F7F5F0"], [0.5, "#6096BA"], [1.0, "#124559"]],
        aspect="auto",
    )
    fig.update_traces(textfont=dict(size=14, family="IBM Plex Mono, monospace"))
    fig.update_coloraxes(showscale=False)
    return apply_chart_theme(
        fig,
        title="Confusion Matrix pada Data Uji",
        x_title="Kelas Prediksi",
        y_title="Kelas Aktual",
        height=400,
    )


def plot_roc_curve(roc_data: dict[str, Any]) -> go.Figure:
    """Create binary ROC curve figure."""
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=roc_data["fpr"],
            y=roc_data["tpr"],
            mode="lines",
            name=f"ROC (AUC = {roc_data['auc']:.3f})",
            line=dict(color=PALETTE["primary"], width=3),
        )
    )
    fig.add_trace(
        go.Scatter(
            x=[0, 1],
            y=[0, 1],
            mode="lines",
            name="Acuan Acak (0,50)",
            line=dict(color=PALETTE["ink_secondary"], width=1.5, dash="dash"),
        )
    )
    return apply_chart_theme(
        fig,
        title=f"Kurva ROC (Kelas Positif: {roc_data['pos_label']})",
        x_title="False Positive Rate (1 - Spesifisitas)",
        y_title="True Positive Rate (Sensitivitas)",
        height=400,
    )


def plot_actual_vs_predicted(y_true: np.ndarray, y_pred: np.ndarray) -> go.Figure:
    """Create scatter plot of actual vs predicted continuous target values."""
    min_val = float(min(np.min(y_true), np.min(y_pred)))
    max_val = float(max(np.max(y_true), np.max(y_pred)))

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=y_true,
            y=y_pred,
            mode="markers",
            name="Observasi Uji",
            marker=dict(color=PALETTE["primary"], size=8, opacity=0.78),
        )
    )
    fig.add_trace(
        go.Scatter(
            x=[min_val, max_val],
            y=[min_val, max_val],
            mode="lines",
            name="Garis Ideal (y = y_hat)",
            line=dict(color=PALETTE["accent"], width=2, dash="dash"),
        )
    )
    return apply_chart_theme(
        fig,
        title="Nilai Aktual vs Prediksi pada Data Uji",
        x_title="Nilai Aktual",
        y_title="Nilai Prediksi",
        height=410,
    )


def plot_residuals(y_pred: np.ndarray, residuals: np.ndarray) -> go.Figure:
    """Create residual vs predicted plot with zero reference line."""
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=y_pred,
            y=residuals,
            mode="markers",
            name="Residual",
            marker=dict(color=CHART_COLORS[2], size=8, opacity=0.78),
        )
    )
    fig.add_hline(y=0.0, line_dash="dash", line_color=PALETTE["accent"], line_width=2)
    return apply_chart_theme(
        fig,
        title="Sebaran Residual terhadap Nilai Prediksi",
        x_title="Nilai Prediksi",
        y_title="Residual (Aktual - Prediksi)",
        height=410,
    )


def plot_feature_importance(fi_df: pd.DataFrame) -> go.Figure:
    """Create horizontal bar chart of top feature importances."""
    ordered = fi_df.sort_values("Kepentingan", ascending=True)
    fig = go.Figure(
        go.Bar(
            x=ordered["Kepentingan"],
            y=ordered["Fitur"],
            orientation="h",
            marker_color=PALETTE["primary"],
        )
    )
    return apply_chart_theme(
        fig,
        title="Peringkat Kontribusi Fitur Model (Maks. 15 Fitur)",
        x_title="Skor Kepentingan / Magnitudo Koefisien",
        y_title="Fitur",
        height=max(340, min(520, 28 * len(ordered) + 120)),
    )
