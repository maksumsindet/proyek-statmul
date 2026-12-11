"""Home page (01 Beranda) for StatML Studio."""

from __future__ import annotations

import streamlit as st

from src.styles import navigate_to, render_page_header, render_section_header, stretch_kwargs

TEAM_MEMBERS = [
    (
        "24031030001",
        "Muhammad Dahron Mustofa Maksum",
        "Arsitektur Aplikasi, Modul Fuzzy C-Means, Pipeline Unsupervised, dan Integrasi Deployment",
    ),
    (
        "24031030002",
        "Chitra Rumaisha Ulfa",
        "Modul Graph-Based Louvain Clustering, Validasi Dataset, dan Dokumentasi Pengguna",
    ),
    (
        "24031030009",
        "Muhammad Ridlolloh",
        "Modul Supervised Learning Klasifikasi dan Pipeline Preprocessing Data",
    ),
    (
        "24031030028",
        "Jesica Meilia Mutiara Anjani",
        "Modul Gaussian Mixture Model (GMM - EM) dan Visualisasi Evaluasi Model",
    ),
    (
        "24031030029",
        "Sakti Mahamboro",
        "Modul Supervised Learning Regresi, Ekspor Hasil CSV, dan Pengujian Dataset",
    ),
]


def render_home_page() -> None:
    """Render application overview, direct navigation, constraints, and Tim E roster."""
    render_page_header(
        index_label="Modul 01 / Pembelajaran Mesin Statistika UNY",
        title="StatML Studio",
        subtitle=(
            "Aplikasi web interaktif untuk menjalankan analisis Supervised Learning "
            "(Klasifikasi dan Regresi) serta Unsupervised Learning (Baseline dan Advanced Clustering) "
            "berbasis CPU tanpa perlu menulis kode program secara langsung."
        ),
    )

    col_main, col_specs = st.columns([1.35, 1.0], gap="large")

    with col_main:
        st.html(
            """
            <div class="paper-card">
                <h4>Alur Kerja Analisis</h4>
                <p>
                    Unggah dataset CSV Anda atau muat salah satu dataset contoh yang tersedia,
                    periksa ringkasan variabel dan missing value, lalu pilih metode Supervised
                    Learning atau Unsupervised Learning beserta parameternya. Seluruh hasil evaluasi,
                    grafik, dan tabel prediksi maupun keanggotaan cluster dapat diunduh kembali
                    dalam format CSV pada modul Hasil.
                </p>
            </div>
            """
        )

        st.markdown("#### Navigasi Cepat Modul")
        nav_c1, nav_c2 = st.columns(2)
        with nav_c1:
            st.button(
                "02 Unggah Dataset CSV",
                key="home_go_upload",
                type="primary",
                **stretch_kwargs(st.button),
                on_click=navigate_to,
                args=("02 Unggah Data",),
            )
            st.button(
                "04 Analisis Unsupervised Learning",
                key="home_go_unsup",
                type="secondary",
                **stretch_kwargs(st.button),
                on_click=navigate_to,
                args=("04 Unsupervised Learning",),
            )
        with nav_c2:
            st.button(
                "03 Analisis Supervised Learning",
                key="home_go_sup",
                type="secondary",
                **stretch_kwargs(st.button),
                on_click=navigate_to,
                args=("03 Supervised Learning",),
            )
            st.button(
                "05 Ringkasan Hasil dan Unduh CSV",
                key="home_go_res",
                type="secondary",
                **stretch_kwargs(st.button),
                on_click=navigate_to,
                args=("05 Hasil dan Unduh",),
            )

    with col_specs:
        st.html(
            """
            <div class="table-scroll-wrap">
                <table class="editorial-table">
                    <thead>
                        <tr>
                            <th>Ketentuan Sistem</th>
                            <th>Spesifikasi</th>
                        </tr>
                    </thead>
                    <tbody>
                        <tr>
                            <td>Format Input</td>
                            <td class="mono-val">CSV (koma / titik koma)</td>
                        </tr>
                        <tr>
                            <td>Ukuran File Maksimal</td>
                            <td class="mono-val">5 MB</td>
                        </tr>
                        <tr>
                            <td>Observasi Maksimal</td>
                            <td class="mono-val">5.000 baris</td>
                        </tr>
                        <tr>
                            <td>Variabel Maksimal</td>
                            <td class="mono-val">30 kolom</td>
                        </tr>
                        <tr>
                            <td>Komputasi</td>
                            <td class="mono-val">CPU-only (Streamlit Cloud)</td>
                        </tr>
                    </tbody>
                </table>
            </div>
            """
        )

    render_section_header("Cakupan Metode Analisis")
    m1, m2, m3 = st.columns(3, gap="medium")
    with m1:
        st.html(
            """
            <div class="paper-card">
                <h4>Supervised: Klasifikasi</h4>
                <p>
                    Random Forest, Decision Tree, Support Vector Machine (SVC),
                    AdaBoost, Bagging, Gradient Boosting, dan Logistic Regression
                    lengkap dengan Confusion Matrix serta Kurva ROC.
                </p>
            </div>
            """
        )
    with m2:
        st.html(
            """
            <div class="paper-card">
                <h4>Supervised: Regresi</h4>
                <p>
                    Random Forest, Decision Tree, Support Vector Regression (SVR),
                    Regresi Nonlinear (Polinomial / B-Spline), AdaBoost, Bagging,
                    dan Gradient Boosting dengan evaluasi R2, RMSE, MAE, dan MAPE.
                </p>
            </div>
            """
        )
    with m3:
        st.html(
            """
            <div class="paper-card">
                <h4>Unsupervised Clustering</h4>
                <p>
                    K-Means dan Agglomerative sebagai baseline, serta metode Advanced
                    Clustering: Fuzzy C-Means (FCM), GMM (EM), DBSCAN, Graph-Based
                    Louvain, dan Mean-Shift.
                </p>
            </div>
            """
        )

    render_section_header("Anggota Kelompok (Tim E) - Program Sarjana Statistika UNY")
    rows_html = "".join(
        f"<tr><td class='mono-val'>{nim}</td><td>{nama}</td><td>{tugas}</td></tr>"
        for nim, nama, tugas in TEAM_MEMBERS
    )
    st.html(
        f"""
        <div class="table-scroll-wrap">
            <table class="editorial-table">
                <thead>
                    <tr>
                        <th>NIM</th>
                        <th>Nama Anggota</th>
                        <th>Pembagian Tugas</th>
                    </tr>
                </thead>
                <tbody>
                    {rows_html}
                </tbody>
            </table>
        </div>
        """
    )
