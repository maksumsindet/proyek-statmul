"""Main entrypoint for StatML Studio Streamlit application."""

from __future__ import annotations

import streamlit as st

from src.pages_home import render_home_page
from src.pages_results import render_results_page
from src.pages_supervised import render_supervised_page
from src.pages_upload import render_upload_page
from src.pages_unsupervised import render_unsupervised_page
from src.styles import inject_styles

PAGES = [
    "01 Beranda",
    "02 Unggah Data",
    "03 Supervised Learning",
    "04 Unsupervised Learning",
    "05 Hasil dan Unduh",
]

st.set_page_config(
    page_title="StatML Studio | Pembelajaran Mesin Statistika UNY",
    layout="wide",
    initial_sidebar_state="expanded",
)

inject_styles()

# Initialize session state keys once
for key, default in (
    ("page", "01 Beranda"),
    ("pending_page", None),
    ("df", None),
    ("data_meta", None),
    ("supervised_result", None),
    ("unsupervised_result", None),
    ("experiment_history", []),
):
    if key not in st.session_state:
        st.session_state[key] = default

# Apply pending CTA navigation before instantiating sidebar radio
if st.session_state["pending_page"] in PAGES:
    st.session_state["page"] = st.session_state["pending_page"]
    st.session_state["pending_page"] = None

with st.sidebar:
    st.html(
        """
        <div class="sidebar-brand">
            <div class="sidebar-brand-title">StatML Studio</div>
            <div class="sidebar-brand-meta">Tim E | Statistika FMIPA UNY</div>
        </div>
        """
    )

    selected_page = st.radio(
        "Navigasi Modul",
        options=PAGES,
        key="page",
        label_visibility="collapsed",
    )

    meta = st.session_state.get("data_meta")
    sup_res = st.session_state.get("supervised_result")
    uns_res = st.session_state.get("unsupervised_result")

    ds_txt = (
        f"{meta['filename']} ({meta['rows']:,} x {meta['cols']})"
        if meta
        else "Belum ada dataset"
    )
    sup_txt = sup_res["algorithm"] if sup_res else "Belum dijalankan"
    uns_txt = uns_res["algorithm"] if uns_res else "Belum dijalankan"

    st.html(
        f"""
        <div class="sidebar-status">
            <div class="sidebar-status-title">Status Sesi</div>
            <div><strong>Dataset:</strong> {ds_txt}</div>
            <div><strong>Supervised:</strong> {sup_txt}</div>
            <div><strong>Unsupervised:</strong> {uns_txt}</div>
        </div>
        """
    )

if selected_page == "01 Beranda":
    render_home_page()
elif selected_page == "02 Unggah Data":
    render_upload_page()
elif selected_page == "03 Supervised Learning":
    render_supervised_page()
elif selected_page == "04 Unsupervised Learning":
    render_unsupervised_page()
elif selected_page == "05 Hasil dan Unduh":
    render_results_page()
