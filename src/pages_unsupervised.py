"""Unsupervised Learning page (04 Unsupervised Learning) for StatML Studio."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import streamlit as st
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import MinMaxScaler, StandardScaler

from src.styles import (
    navigate_to,
    render_empty_state,
    render_metric_strip,
    render_page_header,
    render_section_header,
    stretch_kwargs,
)
from src.unsupervised import (
    CLUSTERING_ALGORITHMS,
    get_clustering_notes,
    plot_algorithm_diagnostic,
    plot_cluster_profile_heatmap,
    plot_cluster_scatter_2d,
    plot_cluster_sizes,
    run_unsupervised_analysis,
    suggest_dbscan_eps,
)


def _preview_scaled_matrix(
    df: pd.DataFrame,
    feature_cols: list[str],
    scaling_method: str,
) -> np.ndarray | None:
    """Build quick scaled matrix for DBSCAN eps suggestion."""
    if not feature_cols:
        return None
    X = SimpleImputer(strategy="median").fit_transform(df[feature_cols].to_numpy(dtype=float))
    if scaling_method == "StandardScaler":
        return StandardScaler().fit_transform(X)
    if scaling_method == "MinMaxScaler":
        return MinMaxScaler().fit_transform(X)
    return X


def _render_clustering_params(
    algo_name: str,
    n_rows: int,
    suggested_eps: float,
) -> dict[str, Any]:
    """Render basic parameter controls matching the selected clustering algorithm."""
    params: dict[str, Any] = {}
    max_k = max(2, min(12, n_rows - 1))
    default_k = min(3, max_k)
    p1, p2, p3 = st.columns(3)

    if algo_name == "K-Means (Baseline)":
        with p1:
            params["n_clusters"] = st.slider("Jumlah cluster (k)", 2, max_k, default_k, 1, key="uns_km_k")
        with p2:
            params["init"] = st.selectbox("Inisialisasi centroid", ["k-means++", "random"], key="uns_km_init")
        with p3:
            params["max_iter"] = st.slider("Iterasi maksimal", 50, 500, 300, 50, key="uns_km_iter")

    elif algo_name == "Agglomerative Clustering (Hierarchical)":
        with p1:
            params["n_clusters"] = st.slider("Jumlah cluster", 2, max_k, default_k, 1, key="uns_agg_k")
        with p2:
            params["linkage"] = st.selectbox("Metode linkage", ["ward", "complete", "average", "single"], key="uns_agg_link")

    elif algo_name == "Fuzzy C-Means / FCM (Advanced)":
        with p1:
            params["n_clusters"] = st.slider("Jumlah cluster (c)", 2, max_k, default_k, 1, key="uns_fcm_k")
        with p2:
            params["m"] = st.slider("Derajat fuzziness (m)", 1.2, 3.5, 2.0, 0.1, key="uns_fcm_m")
        with p3:
            params["max_iter"] = st.slider("Iterasi maksimal", 50, 300, 150, 25, key="uns_fcm_iter")

    elif algo_name == "Gaussian Mixture Model / GMM - EM (Advanced)":
        with p1:
            params["n_clusters"] = st.slider("Jumlah komponen Gaussian", 2, max_k, default_k, 1, key="uns_gmm_k")
        with p2:
            params["covariance_type"] = st.selectbox(
                "Tipe kovarians", ["full", "tied", "diag", "spherical"], key="uns_gmm_cov"
            )
        with p3:
            params["max_iter"] = st.slider("Iterasi EM maksimal", 50, 400, 200, 25, key="uns_gmm_iter")

    elif algo_name == "DBSCAN (Advanced)":
        with p1:
            params["eps"] = st.number_input(
                "Radius ketetanggaan (eps)",
                min_value=0.01,
                max_value=50.0,
                value=float(suggested_eps),
                step=0.05,
                key=f"uns_db_eps_{suggested_eps}",
                help="Nilai awal diestimasi dari persentil ke-80 jarak k-NN.",
            )
        with p2:
            params["min_samples"] = st.slider("Minimal sampel inti (minPts)", 2, min(25, n_rows), 5, 1, key="uns_db_min")
        with p3:
            params["metric"] = st.selectbox("Metrik jarak", ["euclidean", "manhattan"], key="uns_db_met")

    elif algo_name == "Graph-Based Louvain Clustering (Advanced)":
        with p1:
            params["n_neighbors"] = st.slider(
                "Jumlah tetangga k-NN", 3, min(30, max(3, n_rows - 1)), min(10, max(3, n_rows - 1)), 1, key="uns_lv_knn"
            )
        with p2:
            params["resolution"] = st.slider("Resolusi komunitas", 0.3, 2.5, 1.0, 0.1, key="uns_lv_res")
        with p3:
            params["weight_mode"] = st.selectbox("Bobot edge graf", ["RBF", "Inverse Distance"], key="uns_lv_w")

    elif algo_name == "Mean-Shift / Seeking Clustering (Advanced)":
        with p1:
            params["auto_bandwidth"] = st.checkbox("Estimasi bandwidth otomatis", value=True, key="uns_ms_auto")
        with p2:
            if params["auto_bandwidth"]:
                params["quantile"] = st.slider("Quantile estimasi bandwidth", 0.05, 0.6, 0.25, 0.05, key="uns_ms_q")
            else:
                params["bandwidth"] = st.number_input("Bandwidth manual", 0.1, 20.0, 1.5, 0.1, key="uns_ms_bw")
        with p3:
            params["bin_seeding"] = st.checkbox("Aktifkan bin seeding", value=False, key="uns_ms_bin")

    return params


def _fmt_metric(val: Any) -> str:
    if val is None:
        return "N/A"
    if isinstance(val, int):
        return f"{val:,}"
    if isinstance(val, float):
        return f"{val:.4f}"
    return str(val)


def render_unsupervised_page() -> None:
    """Render Unsupervised Learning configuration, execution, and cluster visualizations."""
    render_page_header(
        index_label="Modul 04 / Pembelajaran Tak Terawasi",
        title="Unsupervised Learning: Baseline dan Advanced Clustering",
        subtitle=(
            "Pilih fitur numerik, tentukan algoritma clustering (termasuk metode Advanced Clustering "
            "seperti Fuzzy C-Means, GMM, DBSCAN, Graph-Based Louvain, dan Mean-Shift), lalu evaluasi struktur cluster."
        ),
    )

    df: pd.DataFrame | None = st.session_state.get("df")
    if df is None:
        render_empty_state(
            title="Dataset belum tersedia",
            body=(
                "Unggah file CSV atau muat dataset contoh pada modul Unggah Data terlebih dahulu "
                "sebelum menjalankan analisis clustering."
            ),
            cta_label="Buka Modul Unggah Data",
            target_page="02 Unggah Data",
            key="uns_empty_upload_btn",
        )
        return

    numeric_cols = df.select_dtypes(include=["number"]).columns.tolist()
    if not numeric_cols:
        st.error(
            "Dataset aktif tidak memiliki variabel numerik. Algoritma clustering memerlukan "
            "minimal satu kolom numerik."
        )
        return

    render_section_header("Konfigurasi Clustering")
    feature_cols = st.multiselect(
        "Pilih Fitur Numerik untuk Clustering",
        options=numeric_cols,
        default=numeric_cols,
        key="uns_features",
    )

    algo_name = st.selectbox(
        "Pilih Algoritma Clustering",
        options=CLUSTERING_ALGORITHMS,
        index=2,  # Default to Fuzzy C-Means / FCM (Advanced)
        key="uns_algo_select",
    )
    st.caption(get_clustering_notes(algo_name))

    with st.expander("Pengaturan Parameter Algoritma dan Preprocessing", expanded=True):
        c_prep1, c_prep2, c_prep3 = st.columns(3)
        with c_prep1:
            scaling_label = st.selectbox(
                "Metode Scaling Fitur",
                options=["StandardScaler (Z-Score)", "MinMaxScaler (0-1)", "Tanpa Scaling"],
                index=0,
                key="uns_scaling",
            )
        with c_prep2:
            impute_label = st.selectbox(
                "Penanganan Missing Value",
                options=["Imputasi Median", "Imputasi Mean", "Hapus Baris"],
                index=0,
                key="uns_impute",
            )
        with c_prep3:
            random_state = st.number_input("Random Seed", 0, 9999, 42, 1, key="uns_seed")

        scaling_map = {
            "StandardScaler (Z-Score)": "StandardScaler",
            "MinMaxScaler (0-1)": "MinMaxScaler",
            "Tanpa Scaling": "None",
        }
        impute_map = {
            "Imputasi Median": "median",
            "Imputasi Mean": "mean",
            "Hapus Baris": "hapus_baris",
        }

        suggested_eps = 0.5
        if algo_name == "DBSCAN (Advanced)" and feature_cols:
            X_preview = _preview_scaled_matrix(df, feature_cols, scaling_map[scaling_label])
            if X_preview is not None:
                suggested_eps = suggest_dbscan_eps(X_preview, k=5)

        params = _render_clustering_params(algo_name, len(df), suggested_eps)

    if st.button("Jalankan Analisis Clustering", key="uns_run_btn", type="primary"):
        with st.spinner("Menjalankan algoritma clustering dan menghitung metrik validasi..."):
            try:
                res = run_unsupervised_analysis(
                    df=df,
                    feature_cols=feature_cols,
                    algo_name=algo_name,
                    params=params,
                    impute_strategy=impute_map[impute_label],
                    scaling_method=scaling_map[scaling_label],
                    random_state=int(random_state),
                )
                st.session_state["unsupervised_result"] = res

                sil_val = res["metrics"]["Silhouette Score"]
                sil_txt = f"{sil_val:.4f}" if sil_val is not None else "N/A"
                history = st.session_state.get("experiment_history", [])
                history.append(
                    {
                        "Tipe": "Unsupervised (Clustering)",
                        "Algoritma": algo_name,
                        "Target / Fitur": f"{len(feature_cols)} fitur numerik",
                        "Ukuran Sampel": f"{res['n_samples']} observasi",
                        "Ringkasan Metrik": f"Cluster={res['n_clusters_found']}, Silhouette={sil_txt}",
                    }
                )
                st.session_state["experiment_history"] = history
                st.success(f"Analisis {algo_name} selesai dijalankan.")
            except Exception as exc:
                st.error(f"Gagal menjalankan clustering: {exc}")

    res = st.session_state.get("unsupervised_result")
    if not res:
        st.info(
            "Pilih fitur numerik dan algoritma clustering di atas, lalu tekan "
            "'Jalankan Analisis Clustering' untuk melihat keanggotaan cluster dan metrik evaluasi."
        )
        return

    render_section_header(f"Hasil Clustering: {res['algorithm']}")
    st.caption(
        f"Observasi dianalisis: {res['n_samples']:,} | Scaling: {res['scaling_method']} | "
        f"{res['metric_note']}"
    )

    m = res["metrics"]
    render_metric_strip(
        [
            ("Jumlah Cluster", _fmt_metric(m["Jumlah Cluster"]), "Cluster valid terbentuk"),
            ("Silhouette Score", _fmt_metric(m["Silhouette Score"]), "Rentang -1 hingga 1 (lebih tinggi lebih baik)"),
            ("Davies-Bouldin Index", _fmt_metric(m["Davies-Bouldin Index"]), "Lebih rendah lebih terpisah"),
            ("Calinski-Harabasz", _fmt_metric(m["Calinski-Harabasz Index"]), "Lebih tinggi lebih padat"),
        ]
    )

    if res["algo_metrics"]:
        extra_items = [
            (k, _fmt_metric(v), "Metrik spesifik algoritma")
            for k, v in res["algo_metrics"].items()
        ]
        render_metric_strip(extra_items)

    c1, c2 = st.columns([1.3, 1.0], gap="large")
    with c1:
        fig_scatter = plot_cluster_scatter_2d(
            res["coords_2d"], res["labels"], res["axis_labels"], res["centers_2d"]
        )
        st.plotly_chart(fig_scatter, theme=None, **stretch_kwargs(st.plotly_chart))
    with c2:
        fig_sizes = plot_cluster_sizes(res["labels"])
        st.plotly_chart(fig_sizes, theme=None, **stretch_kwargs(st.plotly_chart))

    c3, c4 = st.columns([1.15, 1.0], gap="large")
    with c3:
        fig_heat = plot_cluster_profile_heatmap(res["profile_df"], res["feature_cols"])
        st.plotly_chart(fig_heat, theme=None, **stretch_kwargs(st.plotly_chart))
    with c4:
        fig_diag = plot_algorithm_diagnostic(res["diagnostic_data"])
        if fig_diag is not None:
            st.plotly_chart(fig_diag, theme=None, **stretch_kwargs(st.plotly_chart))

    st.markdown("##### Profil Rata-Rata Fitur per Cluster")
    st.dataframe(res["profile_df"], hide_index=True, **stretch_kwargs(st.dataframe))

    st.markdown("##### Pratinjau Keanggotaan Cluster per Observasi")
    st.dataframe(res["result_df"].head(30), hide_index=True, **stretch_kwargs(st.dataframe))

    st.button(
        "Buka Modul Hasil untuk Unduh CSV",
        key="uns_go_results",
        type="secondary",
        on_click=navigate_to,
        args=("05 Hasil dan Unduh",),
    )
