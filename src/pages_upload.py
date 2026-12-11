"""Upload Data page (02 Unggah Data) for StatML Studio."""

from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src.data_utils import (
    SAMPLE_DATASETS,
    build_column_summary,
    load_csv_bytes,
    load_sample_dataset,
)
from src.styles import (
    PALETTE,
    apply_chart_theme,
    navigate_to,
    render_empty_state,
    render_metric_strip,
    render_page_header,
    render_section_header,
    stretch_kwargs,
)


def _set_active_dataset(df: pd.DataFrame, meta: dict) -> None:
    """Store validated dataset and clear stale model results."""
    st.session_state["df"] = df
    st.session_state["data_meta"] = meta
    st.session_state["supervised_result"] = None
    st.session_state["unsupervised_result"] = None


def render_upload_page() -> None:
    """Render CSV upload, sample dataset loader, preview, and variable diagnostics."""
    render_page_header(
        index_label="Modul 02 / Input & Eksplorasi Awal",
        title="Unggah dan Inspeksi Dataset",
        subtitle=(
            "Unggah file CSV berbatas maksimal 5 MB, 5.000 baris, dan 30 variabel, "
            "atau muat dataset contoh untuk menguji alur Supervised dan Unsupervised Learning."
        ),
    )

    col_up, col_sample = st.columns([1.25, 1.0], gap="large")

    with col_up:
        st.markdown("#### Unggah File CSV Baru")
        delimiter_choice = st.selectbox(
            "Pemisah kolom (delimiter)",
            options=["Otomatis", "Koma (,)", "Titik Koma (;)", "Tab (\\t)"],
            index=0,
            key="upload_delimiter_choice",
        )
        uploaded = st.file_uploader(
            "Pilih file dataset (.csv)",
            type=["csv"],
            key="csv_file_uploader",
            help="Mendukung format CSV standar dengan batas ukuran 5 MB, 5.000 baris, dan 30 kolom.",
        )
        if uploaded is not None:
            sig = (uploaded.name, uploaded.size, delimiter_choice)
            if st.session_state.get("last_upload_sig") != sig:
                with st.spinner("Membaca dan memvalidasi berkas CSV..."):
                    df_new, err, meta = load_csv_bytes(
                        uploaded.getvalue(), uploaded.name, delimiter_choice=delimiter_choice
                    )
                if err:
                    st.error(f"Validasi gagal: {err}")
                elif df_new is not None:
                    st.session_state["last_upload_sig"] = sig
                    _set_active_dataset(df_new, meta)
                    st.success(
                        f"Dataset '{meta['filename']}' berhasil dimuat "
                        f"({meta['rows']:,} baris x {meta['cols']} variabel)."
                    )

    with col_sample:
        st.markdown("#### Atau Muat Dataset Contoh")
        sample_key = st.selectbox(
            "Pilih dataset contoh untuk pengujian",
            options=list(SAMPLE_DATASETS.keys()),
            key="sample_dataset_select",
        )
        sample_info = SAMPLE_DATASETS[sample_key]
        st.caption(f"{sample_info['description']} Rekomendasi: {sample_info['recommended']}")
        if st.button(
            "Muat Dataset Contoh",
            key="load_sample_btn",
            type="secondary",
            **stretch_kwargs(st.button),
        ):
            with st.spinner("Memuat dataset contoh..."):
                df_sample, err, meta = load_sample_dataset(sample_key)
            if err:
                st.error(err)
            elif df_sample is not None:
                st.session_state["last_upload_sig"] = None
                _set_active_dataset(df_sample, meta)
                st.success(
                    f"Dataset contoh '{meta['filename']}' berhasil dimuat "
                    f"({meta['rows']:,} baris x {meta['cols']} variabel)."
                )

    df: pd.DataFrame | None = st.session_state.get("df")
    meta: dict = st.session_state.get("data_meta") or {}

    if df is None:
        render_empty_state(
            title="Belum ada dataset yang dimuat",
            body=(
                "Unggah berkas CSV pada panel sebelah kiri atau pilih salah satu dataset contoh "
                "di sebelah kanan untuk melihat pratinjau data, ringkasan variabel, dan statistik deskriptif."
            ),
            cta_label="Kembali ke Beranda",
            target_page="01 Beranda",
            key="upload_empty_back_btn",
        )
        return

    render_section_header(f"Ringkasan Dataset Aktif: {meta.get('filename', 'Dataset')}")
    render_metric_strip(
        [
            ("Jumlah Observasi", f"{meta.get('rows', len(df)):,}", "Maks. 5.000 baris"),
            ("Jumlah Variabel", f"{meta.get('cols', df.shape[1])}", "Maks. 30 variabel"),
            (
                "Total Missing Values",
                f"{meta.get('missing_total', 0):,}",
                f"{meta.get('missing_pct', 0.0):.2f}% dari seluruh sel",
            ),
            (
                "Komposisi Variabel",
                f"{len(meta.get('numeric_cols', []))} Num / {len(meta.get('categorical_cols', []))} Kat",
                f"Delimiter: '{meta.get('delimiter', ',')}'",
            ),
        ]
    )

    tab_preview, tab_vars, tab_stats = st.tabs(
        ["Pratinjau Dataset", "Ringkasan Variabel dan Missing Values", "Statistik Deskriptif"]
    )

    with tab_preview:
        n_preview = st.slider(
            "Jumlah baris ditampilkan",
            min_value=5,
            max_value=min(100, len(df)),
            value=min(20, len(df)),
            key="preview_rows_slider",
        )
        st.dataframe(df.head(n_preview), **stretch_kwargs(st.dataframe))

    with tab_vars:
        summary_df = build_column_summary(df)
        st.dataframe(summary_df, hide_index=True, **stretch_kwargs(st.dataframe))

        missing_df = summary_df[summary_df["Missing Value"] > 0]
        if not missing_df.empty:
            fig_miss = go.Figure(
                go.Bar(
                    x=missing_df["Variabel"],
                    y=missing_df["Missing Value"],
                    marker_color=PALETTE["accent"],
                    text=missing_df["Missing Value"],
                    textposition="outside",
                )
            )
            fig_miss = apply_chart_theme(
                fig_miss,
                title="Distribusi Missing Values per Variabel",
                x_title="Variabel",
                y_title="Jumlah Missing Value",
                height=340,
            )
            st.plotly_chart(fig_miss, theme=None, **stretch_kwargs(st.plotly_chart))
        else:
            st.info("Tidak ditemukan missing value pada dataset ini.")

    with tab_stats:
        num_cols = meta.get("numeric_cols", [])
        cat_cols = meta.get("categorical_cols", [])
        if num_cols:
            st.markdown("##### Statistik Deskriptif Variabel Numerik")
            st.dataframe(df[num_cols].describe().T.round(4), **stretch_kwargs(st.dataframe))
        if cat_cols:
            st.markdown("##### Ringkasan Variabel Kategorik")
            cat_rows = []
            for c in cat_cols:
                top_val = df[c].mode(dropna=True)
                mode_str = str(top_val.iloc[0]) if not top_val.empty else "-"
                freq = int((df[c] == top_val.iloc[0]).sum()) if not top_val.empty else 0
                cat_rows.append(
                    {
                        "Variabel": c,
                        "Kategori Unik": int(df[c].nunique(dropna=True)),
                        "Modus": mode_str,
                        "Frekuensi Modus": freq,
                    }
                )
            st.dataframe(pd.DataFrame(cat_rows), hide_index=True, **stretch_kwargs(st.dataframe))

    render_section_header("Langkah Berikutnya")
    act1, act2 = st.columns(2)
    with act1:
        st.button(
            "Lanjut ke Supervised Learning",
            key="upload_go_sup",
            type="primary",
            **stretch_kwargs(st.button),
            on_click=navigate_to,
            args=("03 Supervised Learning",),
        )
    with act2:
        st.button(
            "Lanjut ke Unsupervised Learning",
            key="upload_go_unsup",
            type="secondary",
            **stretch_kwargs(st.button),
            on_click=navigate_to,
            args=("04 Unsupervised Learning",),
        )
