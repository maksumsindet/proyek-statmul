"""Supervised Learning page (03 Supervised Learning) for StatML Studio."""

from __future__ import annotations

from typing import Any

import pandas as pd
import streamlit as st

from src.data_utils import infer_supervised_task
from src.styles import (
    navigate_to,
    render_empty_state,
    render_metric_strip,
    render_page_header,
    render_section_header,
    stretch_kwargs,
)
from src.supervised import (
    CLASSIFICATION_ALGORITHMS,
    REGRESSION_ALGORITHMS,
    get_algorithm_notes,
    plot_actual_vs_predicted,
    plot_confusion_matrix,
    plot_feature_importance,
    plot_residuals,
    plot_roc_curve,
    run_supervised_analysis,
)


def _render_algorithm_params(task: str, algo_name: str) -> dict[str, Any]:
    """Render basic parameter controls matching the selected supervised algorithm."""
    params: dict[str, Any] = {}
    p1, p2, p3 = st.columns(3)

    if algo_name in ("Random Forest Classifier", "Random Forest Regressor"):
        with p1:
            params["n_estimators"] = st.slider("Jumlah pohon (n_estimators)", 20, 300, 100, 10, key="sup_rf_n")
        with p2:
            depth_val = st.slider("Kedalaman maks. (0 = tanpa batas)", 0, 25, 0, 1, key="sup_rf_depth")
            params["max_depth"] = None if depth_val == 0 else depth_val
        if task == "Klasifikasi":
            with p3:
                params["criterion"] = st.selectbox("Kriteria pemecahan", ["gini", "entropy"], key="sup_rf_crit")

    elif algo_name in ("Decision Tree Classifier", "Decision Tree Regressor"):
        with p1:
            depth_val = st.slider("Kedalaman maks. (0 = tanpa batas)", 0, 25, 5, 1, key="sup_dt_depth")
            params["max_depth"] = None if depth_val == 0 else depth_val
        with p2:
            params["min_samples_split"] = st.slider("Min. sampel split", 2, 20, 2, 1, key="sup_dt_split")
        if task == "Klasifikasi":
            with p3:
                params["criterion"] = st.selectbox("Kriteria pemecahan", ["gini", "entropy"], key="sup_dt_crit")

    elif algo_name == "Support Vector Machine (SVC)":
        with p1:
            params["kernel"] = st.selectbox("Kernel", ["rbf", "linear", "poly"], key="sup_svc_kernel")
        with p2:
            params["C"] = st.number_input("Parameter regularisasi (C)", 0.05, 50.0, 1.0, 0.25, key="sup_svc_c")
        with p3:
            params["gamma"] = st.selectbox("Gamma", ["scale", "auto"], key="sup_svc_gamma")

    elif algo_name == "Support Vector Regression (SVR)":
        with p1:
            params["kernel"] = st.selectbox("Kernel", ["rbf", "linear", "poly"], key="sup_svr_kernel")
        with p2:
            params["C"] = st.number_input("Parameter regularisasi (C)", 0.05, 50.0, 1.0, 0.25, key="sup_svr_c")
        with p3:
            params["epsilon"] = st.number_input("Margin toleransi (epsilon)", 0.01, 5.0, 0.1, 0.05, key="sup_svr_eps")

    elif algo_name == "Regresi Nonlinear (Polinomial / Spline)":
        with p1:
            params["basis"] = st.selectbox("Fungsi basis", ["Polinomial", "B-Spline"], key="sup_nl_basis")
        with p2:
            params["degree"] = st.slider("Derajat (degree)", 2, 5, 2, 1, key="sup_nl_deg")
        with p3:
            if params["basis"] == "B-Spline":
                params["n_knots"] = st.slider("Jumlah knots", 3, 10, 5, 1, key="sup_nl_knots")
            else:
                params["alpha"] = st.number_input("Regularisasi Ridge (alpha)", 0.01, 50.0, 1.0, 0.25, key="sup_nl_alpha")

    elif algo_name in ("AdaBoost Classifier", "AdaBoost Regressor"):
        with p1:
            params["n_estimators"] = st.slider("Jumlah estimator", 10, 200, 50, 10, key="sup_ada_n")
        with p2:
            params["learning_rate"] = st.slider("Learning rate", 0.05, 2.0, 1.0, 0.05, key="sup_ada_lr")

    elif algo_name in ("Bagging Classifier", "Bagging Regressor"):
        with p1:
            params["n_estimators"] = st.slider("Jumlah estimator", 10, 150, 30, 5, key="sup_bag_n")
        with p2:
            params["max_samples"] = st.slider("Proporsi sampel bootstrap", 0.3, 1.0, 0.8, 0.05, key="sup_bag_ms")

    elif algo_name in ("Gradient Boosting Classifier", "Gradient Boosting Regressor"):
        with p1:
            params["n_estimators"] = st.slider("Jumlah pohon", 20, 250, 100, 10, key="sup_gb_n")
        with p2:
            params["learning_rate"] = st.slider("Learning rate", 0.01, 0.5, 0.1, 0.01, key="sup_gb_lr")
        with p3:
            params["max_depth"] = st.slider("Kedalaman pohon", 1, 8, 3, 1, key="sup_gb_depth")

    elif algo_name == "Logistic Regression":
        with p1:
            params["C"] = st.number_input("Inverse regularization (C)", 0.05, 50.0, 1.0, 0.25, key="sup_lr_c")
        with p2:
            params["max_iter"] = st.slider("Iterasi maksimal", 100, 2000, 500, 100, key="sup_lr_iter")

    return params


def _format_metric(val: float | None, decimals: int = 4) -> str:
    if val is None:
        return "N/A"
    return f"{val:.{decimals}f}"


def render_supervised_page() -> None:
    """Render Supervised Learning configuration, execution, and interactive evaluation."""
    render_page_header(
        index_label="Modul 03 / Pembelajaran Terawasi",
        title="Supervised Learning: Klasifikasi dan Regresi",
        subtitle=(
            "Pilih variabel target dan fitur, tentukan jenis tugas serta algoritma, "
            "atur proporsi data latih dan uji, lalu jalankan evaluasi model."
        ),
    )

    df: pd.DataFrame | None = st.session_state.get("df")
    if df is None:
        render_empty_state(
            title="Dataset belum tersedia",
            body=(
                "Unggah file CSV atau muat dataset contoh pada modul Unggah Data terlebih dahulu "
                "sebelum menjalankan pemodelan Supervised Learning."
            ),
            cta_label="Buka Modul Unggah Data",
            target_page="02 Unggah Data",
            key="sup_empty_upload_btn",
        )
        return

    render_section_header("Konfigurasi Pemodelan")
    all_cols = df.columns.tolist()

    c_var1, c_var2 = st.columns([1.0, 1.4], gap="large")
    with c_var1:
        target_col = st.selectbox(
            "Variabel Target (Y)",
            options=all_cols,
            index=len(all_cols) - 1,
            key="sup_target_col",
        )
        rec_task, rec_reason = infer_supervised_task(df[target_col])
        task_index = 0 if rec_task == "Klasifikasi" else 1
        task = st.radio(
            "Jenis Tugas Supervised",
            options=["Klasifikasi", "Regresi"],
            index=task_index,
            horizontal=True,
            key=f"sup_task_{target_col}",
            help=rec_reason,
        )
        st.caption(f"Rekomendasi otomatis: {rec_task}. {rec_reason}")

    with c_var2:
        available_features = [c for c in all_cols if c != target_col]
        feature_cols = st.multiselect(
            "Variabel Fitur / Prediktor (X)",
            options=available_features,
            default=available_features,
            key=f"sup_features_{target_col}",
        )

    algo_options = CLASSIFICATION_ALGORITHMS if task == "Klasifikasi" else REGRESSION_ALGORITHMS
    algo_name = st.selectbox(
        f"Pilih Algoritma {task}",
        options=algo_options,
        index=0,
        key=f"sup_algo_{task}",
    )
    st.caption(get_algorithm_notes(algo_name))

    with st.expander("Pengaturan Parameter Algoritma dan Pembagian Data", expanded=True):
        params = _render_algorithm_params(task, algo_name)

        s1, s2, s3, s4 = st.columns(4)
        with s1:
            train_pct = st.slider("Proporsi Data Training (%)", 60, 90, 80, 5, key="sup_train_pct")
        with s2:
            impute_label = st.selectbox(
                "Penanganan Missing Value",
                options=["Imputasi Median", "Imputasi Mean", "Hapus Baris"],
                index=0,
                key="sup_impute",
            )
        with s3:
            needs_scale = algo_name in (
                "Support Vector Machine (SVC)",
                "Support Vector Regression (SVR)",
                "Logistic Regression",
                "Regresi Nonlinear (Polinomial / Spline)",
            )
            scale_numeric = st.checkbox(
                "Standardisasi Fitur Numerik",
                value=needs_scale,
                key=f"sup_scale_{algo_name}",
            )
        with s4:
            random_state = st.number_input("Random Seed", 0, 9999, 42, 1, key="sup_seed")

    impute_map = {
        "Imputasi Median": "median",
        "Imputasi Mean": "mean",
        "Hapus Baris": "hapus_baris",
    }

    if st.button("Jalankan Analisis Supervised", key="sup_run_btn", type="primary"):
        with st.spinner("Melatih model dan menghitung metrik evaluasi..."):
            try:
                res = run_supervised_analysis(
                    df=df,
                    target_col=target_col,
                    feature_cols=feature_cols,
                    task=task,
                    algo_name=algo_name,
                    params=params,
                    test_size=(100 - train_pct) / 100.0,
                    random_state=int(random_state),
                    impute_strategy=impute_map[impute_label],
                    scale_numeric=scale_numeric,
                )
                st.session_state["supervised_result"] = res

                # Record concise summary in session history
                metrics = res["metrics"]
                primary_metric = (
                    f"Accuracy={metrics['Accuracy']:.4f}, F1={metrics['F1-Score (Weighted)']:.4f}"
                    if task == "Klasifikasi"
                    else f"R2={metrics['R2']:.4f}, RMSE={metrics['RMSE']:.4f}"
                )
                history = st.session_state.get("experiment_history", [])
                history.append(
                    {
                        "Tipe": f"Supervised ({task})",
                        "Algoritma": algo_name,
                        "Target / Fitur": f"Y: {target_col} ({len(feature_cols)} fitur)",
                        "Ukuran Sampel": f"Train {res['n_train']} / Test {res['n_test']}",
                        "Ringkasan Metrik": primary_metric,
                    }
                )
                st.session_state["experiment_history"] = history
                st.success(f"Analisis {algo_name} selesai dijalankan.")
            except Exception as exc:
                st.error(f"Gagal menjalankan pemodelan: {exc}")

    res = st.session_state.get("supervised_result")
    if not res:
        st.info(
            "Atur variabel target, fitur, algoritma, dan proporsi data di atas, lalu tekan "
            "'Jalankan Analisis Supervised' untuk melihat hasil evaluasi."
        )
        return

    render_section_header(f"Hasil Evaluasi: {res['algorithm']}")
    st.caption(
        f"Data latih: {res['n_train']:,} observasi | Data uji: {res['n_test']:,} observasi | "
        f"{res['split_note']}"
    )

    metrics = res["metrics"]
    if res["task"] == "Klasifikasi":
        render_metric_strip(
            [
                ("Accuracy", _format_metric(metrics["Accuracy"]), "Proporsi prediksi benar"),
                ("Precision (Weighted)", _format_metric(metrics["Precision (Weighted)"]), "Ketepatan kelas"),
                ("Recall (Weighted)", _format_metric(metrics["Recall (Weighted)"]), "Cakupan kelas"),
                ("F1-Score (Weighted)", _format_metric(metrics["F1-Score (Weighted)"]), "Harmonik P & R"),
                ("ROC-AUC", _format_metric(metrics["ROC-AUC"]), "Area di bawah kurva ROC"),
            ]
        )

        col_v1, col_v2 = st.columns(2, gap="large")
        with col_v1:
            fig_cm = plot_confusion_matrix(res["confusion_matrix"], res["labels"])
            st.plotly_chart(fig_cm, theme=None, **stretch_kwargs(st.plotly_chart))
        with col_v2:
            if res["roc_data"] is not None:
                fig_roc = plot_roc_curve(res["roc_data"])
                st.plotly_chart(fig_roc, theme=None, **stretch_kwargs(st.plotly_chart))
            elif res["feature_importance"] is not None:
                fig_fi = plot_feature_importance(res["feature_importance"])
                st.plotly_chart(fig_fi, theme=None, **stretch_kwargs(st.plotly_chart))
            else:
                st.markdown("##### Laporan Klasifikasi per Kelas")
                st.dataframe(res["classification_report"].round(4), hide_index=True, **stretch_kwargs(st.dataframe))

        if res["roc_data"] is not None and res["feature_importance"] is not None:
            fig_fi = plot_feature_importance(res["feature_importance"])
            st.plotly_chart(fig_fi, theme=None, **stretch_kwargs(st.plotly_chart))

        with st.expander("Laporan Klasifikasi Detail per Kelas", expanded=False):
            st.dataframe(res["classification_report"].round(4), hide_index=True, **stretch_kwargs(st.dataframe))

    else:
        render_metric_strip(
            [
                ("R-Squared (R2)", _format_metric(metrics["R2"]), "Variansi target dijelaskan"),
                ("Adjusted R2", _format_metric(metrics["Adjusted R2"]), "Terkoreksi jumlah fitur"),
                ("RMSE", _format_metric(metrics["RMSE"]), "Akar rata-rata kuadrat galat"),
                ("MAE", _format_metric(metrics["MAE"]), "Rata-rata galat absolut"),
                ("MAPE (%)", _format_metric(metrics["MAPE (%)"], decimals=2), "Galat persentase absolut"),
            ]
        )

        col_r1, col_r2 = st.columns(2, gap="large")
        with col_r1:
            fig_avp = plot_actual_vs_predicted(res["y_test"], res["y_pred"])
            st.plotly_chart(fig_avp, theme=None, **stretch_kwargs(st.plotly_chart))
        with col_r2:
            fig_res = plot_residuals(res["y_pred"], res["residuals"])
            st.plotly_chart(fig_res, theme=None, **stretch_kwargs(st.plotly_chart))

        if res["feature_importance"] is not None:
            fig_fi = plot_feature_importance(res["feature_importance"])
            st.plotly_chart(fig_fi, theme=None, **stretch_kwargs(st.plotly_chart))

    st.markdown("##### Pratinjau Hasil Prediksi pada Data Uji")
    st.dataframe(res["predictions_df"].head(30), hide_index=True, **stretch_kwargs(st.dataframe))

    st.button(
        "Buka Modul Hasil untuk Unduh CSV",
        key="sup_go_results",
        type="secondary",
        on_click=navigate_to,
        args=("05 Hasil dan Unduh",),
    )
