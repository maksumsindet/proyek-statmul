"""Results and CSV Export page (05 Hasil dan Unduh) for StatML Studio."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from src.styles import (
    navigate_to,
    render_empty_state,
    render_metric_strip,
    render_page_header,
    render_section_header,
    stretch_kwargs,
)
from src.supervised import plot_actual_vs_predicted, plot_confusion_matrix
from src.unsupervised import plot_cluster_scatter_2d


def _fmt(val: float | int | None, dec: int = 4) -> str:
    if val is None:
        return "N/A"
    if isinstance(val, int):
        return f"{val:,}"
    return f"{val:.{dec}f}"


def render_results_page() -> None:
    """Render consolidated analysis results, model comparison history, and CSV downloads."""
    render_page_header(
        index_label="Modul 05 / Evaluasi & Ekspor",
        title="Hasil Analisis dan Unduh Laporan CSV",
        subtitle=(
            "Tinjau ringkasan evaluasi model Supervised dan Unsupervised Learning, "
            "bandingkan riwayat eksperimen, dan unduh hasil prediksi maupun keanggotaan cluster dalam format CSV."
        ),
    )

    sup_res = st.session_state.get("supervised_result")
    uns_res = st.session_state.get("unsupervised_result")
    history = st.session_state.get("experiment_history", [])

    if sup_res is None and uns_res is None and not history:
        render_empty_state(
            title="Belum ada hasil analisis yang tersedia",
            body=(
                "Jalankan minimal satu analisis pada modul Supervised Learning atau Unsupervised Learning "
                "untuk menampilkan tabel evaluasi dan mengaktifkan tombol unduh CSV."
            ),
            cta_label="Buka Supervised Learning",
            target_page="03 Supervised Learning",
            key="res_empty_sup_btn",
        )
        st.button(
            "Atau Buka Unsupervised Learning",
            key="res_empty_uns_btn",
            type="secondary",
            on_click=navigate_to,
            args=("04 Unsupervised Learning",),
        )
        return

    tab_sup, tab_uns, tab_hist = st.tabs(
        [
            "Ringkasan Supervised Learning",
            "Ringkasan Unsupervised Learning",
            "Riwayat Perbandingan Model",
        ]
    )

    with tab_sup:
        if sup_res is None:
            st.info("Belum ada hasil Supervised Learning pada sesi ini.")
            st.button(
                "Jalankan Supervised Learning",
                key="res_tab_go_sup",
                type="secondary",
                on_click=navigate_to,
                args=("03 Supervised Learning",),
            )
        else:
            render_section_header(f"Model Terakhir: {sup_res['algorithm']} ({sup_res['task']})")
            st.caption(
                f"Target: {sup_res['target_col']} | Fitur: {', '.join(sup_res['feature_cols'])} | "
                f"Train {sup_res['n_train']} / Test {sup_res['n_test']}"
            )
            m = sup_res["metrics"]
            if sup_res["task"] == "Klasifikasi":
                render_metric_strip(
                    [
                        ("Accuracy", _fmt(m["Accuracy"]), "Proporsi benar"),
                        ("Precision", _fmt(m["Precision (Weighted)"]), "Weighted average"),
                        ("Recall", _fmt(m["Recall (Weighted)"]), "Weighted average"),
                        ("F1-Score", _fmt(m["F1-Score (Weighted)"]), "Weighted average"),
                        ("ROC-AUC", _fmt(m["ROC-AUC"]), "Area kurva ROC"),
                    ]
                )
                fig_main = plot_confusion_matrix(sup_res["confusion_matrix"], sup_res["labels"])
            else:
                render_metric_strip(
                    [
                        ("R2", _fmt(m["R2"]), "Koefisien determinasi"),
                        ("Adjusted R2", _fmt(m["Adjusted R2"]), "Terkoreksi jumlah fitur"),
                        ("RMSE", _fmt(m["RMSE"]), "Root Mean Squared Error"),
                        ("MAE", _fmt(m["MAE"]), "Mean Absolute Error"),
                        ("MAPE (%)", _fmt(m["MAPE (%)"], 2), "Mean Absolute Percentage Error"),
                    ]
                )
                fig_main = plot_actual_vs_predicted(sup_res["y_test"], sup_res["y_pred"])

            st.plotly_chart(fig_main, theme=None, **stretch_kwargs(st.plotly_chart))

            pred_df: pd.DataFrame = sup_res["predictions_df"]
            st.markdown("##### Tabel Hasil Prediksi Data Uji")
            st.dataframe(pred_df.head(50), hide_index=True, **stretch_kwargs(st.dataframe))

            csv_bytes = pred_df.to_csv(index=False).encode("utf-8")
            st.download_button(
                label="Unduh Hasil Prediksi Supervised (CSV)",
                data=csv_bytes,
                file_name=f"hasil_supervised_{sup_res['task'].lower()}.csv",
                mime="text/csv",
                key="download_sup_csv",
            )

    with tab_uns:
        if uns_res is None:
            st.info("Belum ada hasil Unsupervised Learning pada sesi ini.")
            st.button(
                "Jalankan Unsupervised Learning",
                key="res_tab_go_uns",
                type="secondary",
                on_click=navigate_to,
                args=("04 Unsupervised Learning",),
            )
        else:
            render_section_header(f"Clustering Terakhir: {uns_res['algorithm']}")
            st.caption(
                f"Fitur ({len(uns_res['feature_cols'])}): {', '.join(uns_res['feature_cols'])} | "
                f"Observasi: {uns_res['n_samples']:,} | Scaling: {uns_res['scaling_method']}"
            )
            m = uns_res["metrics"]
            render_metric_strip(
                [
                    ("Jumlah Cluster", _fmt(m["Jumlah Cluster"], 0), "Cluster valid"),
                    ("Silhouette Score", _fmt(m["Silhouette Score"]), "Kualitas separasi cluster"),
                    ("Davies-Bouldin Index", _fmt(m["Davies-Bouldin Index"]), "Lebih rendah lebih baik"),
                    ("Calinski-Harabasz", _fmt(m["Calinski-Harabasz Index"]), "Lebih tinggi lebih baik"),
                ]
            )

            fig_sc = plot_cluster_scatter_2d(
                uns_res["coords_2d"],
                uns_res["labels"],
                uns_res["axis_labels"],
                uns_res["centers_2d"],
            )
            st.plotly_chart(fig_sc, theme=None, **stretch_kwargs(st.plotly_chart))

            st.markdown("##### Ringkasan Profil Tiap Cluster")
            st.dataframe(uns_res["profile_df"], hide_index=True, **stretch_kwargs(st.dataframe))

            res_df: pd.DataFrame = uns_res["result_df"]
            st.markdown("##### Tabel Keanggotaan Cluster")
            st.dataframe(res_df.head(50), hide_index=True, **stretch_kwargs(st.dataframe))

            csv_uns = res_df.to_csv(index=False).encode("utf-8")
            st.download_button(
                label="Unduh Hasil Keanggotaan Clustering (CSV)",
                data=csv_uns,
                file_name="hasil_clustering_unsupervised.csv",
                mime="text/csv",
                key="download_uns_csv",
            )

    with tab_hist:
        render_section_header("Riwayat Eksperimen Sesi Ini")
        if not history:
            st.info("Belum ada riwayat eksperimen yang tercatat.")
        else:
            hist_df = pd.DataFrame(history)
            st.dataframe(hist_df, hide_index=True, **stretch_kwargs(st.dataframe))
            c_h1, c_h2 = st.columns([1.0, 1.0])
            with c_h1:
                st.download_button(
                    label="Unduh Ringkasan Evaluasi Model (CSV)",
                    data=hist_df.to_csv(index=False).encode("utf-8"),
                    file_name="riwayat_perbandingan_model.csv",
                    mime="text/csv",
                    key="download_history_csv",
                )
            with c_h2:
                if st.button("Bersihkan Riwayat Eksperimen", key="clear_history_btn", type="secondary"):
                    st.session_state["experiment_history"] = []
                    st.rerun()
