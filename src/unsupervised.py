"""Unsupervised clustering pipelines (Baseline and Advanced Clustering) and Plotly charts."""

from __future__ import annotations

from typing import Any

import networkx as nx
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from sklearn.cluster import DBSCAN, AgglomerativeClustering, KMeans, MeanShift, estimate_bandwidth
from sklearn.decomposition import PCA
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    calinski_harabasz_score,
    davies_bouldin_score,
    silhouette_samples,
    silhouette_score,
)
from sklearn.mixture import GaussianMixture
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import MinMaxScaler, StandardScaler

from src.fcm import FuzzyCMeans
from src.styles import CHART_COLORS, PALETTE, apply_chart_theme

CLUSTERING_ALGORITHMS: list[str] = [
    "K-Means (Baseline)",
    "Agglomerative Clustering (Hierarchical)",
    "Fuzzy C-Means / FCM (Advanced)",
    "Gaussian Mixture Model / GMM - EM (Advanced)",
    "DBSCAN (Advanced)",
    "Graph-Based Louvain Clustering (Advanced)",
    "Mean-Shift / Seeking Clustering (Advanced)",
]

CLUSTERING_NOTES: dict[str, str] = {
    "K-Means (Baseline)": (
        "Algoritma partisi berbasis centroid yang meminimalkan jumlah kuadrat jarak dalam cluster "
        "(WCSS) secara iteratif."
    ),
    "Agglomerative Clustering (Hierarchical)": (
        "Pengelompokan hierarkis bottom-up yang menggabungkan pasangan cluster terdekat "
        "berdasarkan metode linkage tertentu."
    ),
    "Fuzzy C-Means / FCM (Advanced)": (
        "Soft clustering (Bezdek, 1981) di mana setiap observasi memiliki derajat keanggotaan "
        "kontinu terhadap seluruh cluster dengan bobot fuzziness m."
    ),
    "Gaussian Mixture Model / GMM - EM (Advanced)": (
        "Model probabilistik berbasis campuran distribusi Gaussian yang diestimasi dengan "
        "algoritma Expectation-Maximization (EM)."
    ),
    "DBSCAN (Advanced)": (
        "Density-based clustering yang menemukan cluster berbentuk bebas sekaligus menandai "
        "titik pencilan sebagai noise (-1) tanpa menentukan jumlah cluster di awal."
    ),
    "Graph-Based Louvain Clustering (Advanced)": (
        "Membangun graf kemiripan k-NN antar observasi lalu memaksimalkan modularitas jaringan "
        "untuk mendeteksi komunitas secara otomatis."
    ),
    "Mean-Shift / Seeking Clustering (Advanced)": (
        "Mode-seeking clustering non-parametrik yang menggeser setiap titik menuju puncak "
        "kepadatan fungsi kernel sesuai parameter bandwidth."
    ),
}


def get_clustering_notes(algo_name: str) -> str:
    """Return concise Indonesian methodological note for a clustering algorithm."""
    return CLUSTERING_NOTES.get(algo_name, "Algoritma unsupervised learning berbasis CPU.")


def suggest_dbscan_eps(X_scaled: np.ndarray, k: int = 5) -> float:
    """Suggest a sensible DBSCAN eps from the 80th percentile of k-NN distances."""
    n = len(X_scaled)
    if n < 3:
        return 0.5
    k_eff = min(max(2, int(k)), n - 1)
    nn = NearestNeighbors(n_neighbors=k_eff + 1)
    nn.fit(X_scaled)
    distances, _ = nn.kneighbors(X_scaled)
    k_dist = distances[:, -1]
    eps = float(np.percentile(k_dist, 80))
    return round(max(eps, 0.05), 3)


def _compute_internal_metrics(
    X_scaled: np.ndarray,
    labels: np.ndarray,
) -> tuple[float | None, float | None, float | None, np.ndarray | None, str]:
    """Compute Silhouette, Davies-Bouldin, and Calinski-Harabasz safely."""
    non_noise_mask = labels != -1
    X_eval = X_scaled[non_noise_mask]
    labels_eval = labels[non_noise_mask]
    unique_labels = np.unique(labels_eval)

    if len(unique_labels) < 2:
        return (
            None,
            None,
            None,
            None,
            "Metrik validasi internal tidak dihitung karena jumlah cluster valid kurang dari 2.",
        )

    if len(unique_labels) >= len(X_eval):
        return (
            None,
            None,
            None,
            None,
            "Metrik validasi internal tidak dihitung karena setiap observasi membentuk cluster sendiri.",
        )

    sil = float(silhouette_score(X_eval, labels_eval))
    dbi = float(davies_bouldin_score(X_eval, labels_eval))
    chi = float(calinski_harabasz_score(X_eval, labels_eval))
    sil_samples = silhouette_samples(X_eval, labels_eval)

    note = (
        "Metrik dievaluasi pada observasi non-noise."
        if np.any(~non_noise_mask)
        else "Metrik dievaluasi pada seluruh observasi."
    )
    return sil, dbi, chi, sil_samples, note


def run_unsupervised_analysis(
    df: pd.DataFrame,
    feature_cols: list[str],
    algo_name: str,
    params: dict[str, Any],
    impute_strategy: str = "median",
    scaling_method: str = "StandardScaler",
    random_state: int = 42,
) -> dict[str, Any]:
    """Run clustering pipeline, internal evaluation, 2D projection, and profile tables."""
    if not feature_cols:
        raise ValueError("Pilih minimal satu fitur numerik untuk analisis clustering.")

    non_numeric = [c for c in feature_cols if not pd.api.types.is_numeric_dtype(df[c])]
    if non_numeric:
        raise ValueError(
            f"Algoritma clustering membutuhkan fitur numerik. Kolom non-numerik terdeteksi: {', '.join(non_numeric)}."
        )

    work_df = df.copy()
    feat_df = work_df[feature_cols].copy()

    if impute_strategy == "hapus_baris":
        valid_mask = feat_df.notna().all(axis=1)
        dropped_na = int((~valid_mask).sum())
        work_df = work_df.loc[valid_mask].reset_index(drop=True)
        X_raw = work_df[feature_cols].to_numpy(dtype=float)
    else:
        dropped_na = 0
        imputer = SimpleImputer(strategy=impute_strategy)
        X_raw = imputer.fit_transform(feat_df.to_numpy(dtype=float))

    n_samples, n_features = X_raw.shape
    if n_samples < 6:
        raise ValueError(
            f"Observasi valid terlalu sedikit ({n_samples} baris). Minimal diperlukan 6 baris untuk clustering."
        )

    if scaling_method == "StandardScaler":
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X_raw)
    elif scaling_method == "MinMaxScaler":
        scaler = MinMaxScaler()
        X_scaled = scaler.fit_transform(X_raw)
    else:
        X_scaled = X_raw.copy()

    algo_metrics: dict[str, Any] = {}
    extra_cols: dict[str, np.ndarray] = {}
    diagnostic_data: dict[str, Any] = {}
    centers_scaled: np.ndarray | None = None

    if algo_name == "K-Means (Baseline)":
        k = min(int(params.get("n_clusters", 3)), n_samples - 1)
        km = KMeans(
            n_clusters=k,
            init=params.get("init", "k-means++"),
            max_iter=int(params.get("max_iter", 300)),
            n_init="auto",
            random_state=int(random_state),
        )
        labels = km.fit_predict(X_scaled)
        centers_scaled = km.cluster_centers_
        algo_metrics["WCSS (Inertia)"] = float(km.inertia_)

        # Elbow curve for k=2..min(8, n-1)
        max_k_elbow = min(8, n_samples - 1)
        if max_k_elbow >= 2:
            ks = list(range(2, max_k_elbow + 1))
            inertias = [
                float(KMeans(n_clusters=ki, n_init="auto", random_state=int(random_state)).fit(X_scaled).inertia_)
                for ki in ks
            ]
            diagnostic_data = {"type": "elbow", "ks": ks, "inertias": inertias, "chosen_k": k}

    elif algo_name == "Agglomerative Clustering (Hierarchical)":
        k = min(int(params.get("n_clusters", 3)), n_samples - 1)
        agg = AgglomerativeClustering(
            n_clusters=k,
            linkage=params.get("linkage", "ward"),
        )
        labels = agg.fit_predict(X_scaled)
        algo_metrics["Linkage"] = params.get("linkage", "ward")

    elif algo_name == "Fuzzy C-Means / FCM (Advanced)":
        k = min(int(params.get("n_clusters", 3)), n_samples - 1)
        fcm = FuzzyCMeans(
            n_clusters=k,
            m=float(params.get("m", 2.0)),
            max_iter=int(params.get("max_iter", 150)),
            error=1e-5,
            random_state=int(random_state),
        )
        fcm.fit(X_scaled)
        labels = fcm.labels_
        centers_scaled = fcm.centers_
        algo_metrics["Partition Coefficient (PC)"] = fcm.partition_coefficient_
        algo_metrics["Partition Entropy (PE)"] = fcm.partition_entropy_
        algo_metrics["Xie-Beni Index (XB)"] = fcm.xie_beni_
        algo_metrics["Iterasi Konvergensi"] = fcm.n_iter_

        assert fcm.u_ is not None
        for cid in range(k):
            extra_cols[f"Derajat_Cluster_{cid}"] = np.round(fcm.u_[:, cid], 4)
        extra_cols["Keanggotaan_Maks"] = np.round(np.max(fcm.u_, axis=1), 4)
        diagnostic_data = {
            "type": "fcm",
            "max_membership": np.max(fcm.u_, axis=1),
            "objective_history": fcm.objective_history_,
        }

    elif algo_name == "Gaussian Mixture Model / GMM - EM (Advanced)":
        k = min(int(params.get("n_clusters", 3)), n_samples - 1)
        gmm = GaussianMixture(
            n_components=k,
            covariance_type=params.get("covariance_type", "full"),
            max_iter=int(params.get("max_iter", 200)),
            random_state=int(random_state),
        )
        labels = gmm.fit_predict(X_scaled)
        probs = gmm.predict_proba(X_scaled)
        centers_scaled = gmm.means_
        algo_metrics["AIC"] = float(gmm.aic(X_scaled))
        algo_metrics["BIC"] = float(gmm.bic(X_scaled))
        algo_metrics["Lower Bound (Log-Lik)"] = float(gmm.lower_bound_)
        for cid in range(k):
            extra_cols[f"Prob_Cluster_{cid}"] = np.round(probs[:, cid], 4)
        extra_cols["Prob_Maks"] = np.round(np.max(probs, axis=1), 4)
        diagnostic_data = {"type": "gmm", "max_prob": np.max(probs, axis=1)}

    elif algo_name == "DBSCAN (Advanced)":
        eps = float(params.get("eps", suggest_dbscan_eps(X_scaled)))
        min_samples = min(int(params.get("min_samples", 5)), n_samples)
        metric = params.get("metric", "euclidean")
        db = DBSCAN(eps=eps, min_samples=min_samples, metric=metric)
        labels = db.fit_predict(X_scaled)

        n_noise = int(np.sum(labels == -1))
        algo_metrics["Observasi Noise (-1)"] = n_noise
        algo_metrics["Persentase Noise (%)"] = round((n_noise / n_samples) * 100.0, 2)

        k_eff = min(max(2, min_samples), n_samples - 1)
        nn = NearestNeighbors(n_neighbors=k_eff + 1, metric=metric)
        nn.fit(X_scaled)
        distances, _ = nn.kneighbors(X_scaled)
        k_dist_sorted = np.sort(distances[:, -1])
        diagnostic_data = {
            "type": "dbscan",
            "k_dist": k_dist_sorted,
            "eps": eps,
            "k_eff": k_eff,
        }

    elif algo_name == "Graph-Based Louvain Clustering (Advanced)":
        k_knn = min(int(params.get("n_neighbors", 10)), n_samples - 1)
        resolution = float(params.get("resolution", 1.0))
        weight_mode = params.get("weight_mode", "RBF")

        nn = NearestNeighbors(n_neighbors=k_knn + 1, metric="euclidean")
        nn.fit(X_scaled)
        dists, indices = nn.kneighbors(X_scaled)

        nonzero_dists = dists[:, 1:].ravel()
        sigma = float(np.median(nonzero_dists)) if len(nonzero_dists) else 1.0
        sigma = max(sigma, 1e-6)

        G = nx.Graph()
        G.add_nodes_from(range(n_samples))
        for i in range(n_samples):
            for j_pos in range(1, k_knn + 1):
                j = int(indices[i, j_pos])
                d = float(dists[i, j_pos])
                if weight_mode == "RBF":
                    w = float(np.exp(-(d ** 2) / (2.0 * (sigma ** 2))))
                else:
                    w = float(1.0 / (1.0 + d))
                if G.has_edge(i, j):
                    G[i][j]["weight"] = max(G[i][j]["weight"], w)
                else:
                    G.add_edge(i, j, weight=w)

        communities = nx.community.louvain_communities(
            G, weight="weight", resolution=resolution, seed=int(random_state)
        )
        labels = np.zeros(n_samples, dtype=int)
        for cid, comm in enumerate(communities):
            for node in comm:
                labels[node] = cid

        modularity = float(nx.community.modularity(G, communities, weight="weight"))
        algo_metrics["Modularity (Q)"] = modularity
        algo_metrics["Jumlah Edge Graf"] = int(G.number_of_edges())
        algo_metrics["Kepadatan Graf"] = float(nx.density(G))

    elif algo_name == "Mean-Shift / Seeking Clustering (Advanced)":
        quantile = float(params.get("quantile", 0.25))
        auto_bw = params.get("auto_bandwidth", True)
        if auto_bw:
            bw = float(
                estimate_bandwidth(
                    X_scaled,
                    quantile=quantile,
                    n_samples=min(n_samples, 500),
                    random_state=int(random_state),
                )
            )
            if bw <= 1e-6:
                bw = 1.0
        else:
            bw = float(params.get("bandwidth", 1.0))

        ms = MeanShift(bandwidth=bw, bin_seeding=bool(params.get("bin_seeding", False)))
        labels = ms.fit_predict(X_scaled)
        centers_scaled = ms.cluster_centers_
        algo_metrics["Bandwidth Digunakan"] = round(bw, 4)

    else:
        raise ValueError(f"Algoritma clustering '{algo_name}' tidak dikenali.")

    sil, dbi, chi, sil_samples, metric_note = _compute_internal_metrics(X_scaled, labels)
    if not diagnostic_data and sil_samples is not None:
        diagnostic_data = {
            "type": "silhouette",
            "sil_samples": sil_samples,
            "labels": labels[labels != -1],
            "sil_avg": sil,
        }

    # 2D coordinates for scatter visualization
    centers_2d: np.ndarray | None = None
    if n_features == 1:
        rng = np.random.default_rng(int(random_state))
        coords_2d = np.column_stack([X_scaled[:, 0], rng.normal(0.0, 0.08, size=n_samples)])
        axis_labels = (f"{feature_cols[0]} (Terskala)", "Jitter Visual")
        if centers_scaled is not None:
            centers_2d = np.column_stack([centers_scaled[:, 0], np.zeros(len(centers_scaled))])
    elif n_features == 2:
        coords_2d = X_scaled.copy()
        axis_labels = (feature_cols[0], feature_cols[1])
        if centers_scaled is not None:
            centers_2d = centers_scaled.copy()
    else:
        pca = PCA(n_components=2, random_state=int(random_state))
        coords_2d = pca.fit_transform(X_scaled)
        var_ratio = pca.explained_variance_ratio_ * 100.0
        axis_labels = (
            f"PC1 ({var_ratio[0]:.1f}% variansi)",
            f"PC2 ({var_ratio[1]:.1f}% variansi)",
        )
        if centers_scaled is not None:
            centers_2d = pca.transform(centers_scaled)

    result_df = work_df.copy()
    result_df["Cluster"] = [
        "Noise (-1)" if int(lbl) == -1 else f"Cluster {int(lbl)}" for lbl in labels
    ]
    for cname, col_vals in extra_cols.items():
        result_df[cname] = col_vals

    # Cluster profile summary (using original feature scale for interpretability)
    profile_src = work_df[feature_cols].copy()
    profile_src["Cluster"] = result_df["Cluster"]
    counts = profile_src["Cluster"].value_counts()
    means = profile_src.groupby("Cluster")[feature_cols].mean().round(4)
    profile_df = means.reset_index()
    profile_df.insert(1, "Jumlah", profile_df["Cluster"].map(counts))
    profile_df.insert(
        2, "Proporsi (%)", (profile_df["Jumlah"] / len(profile_src) * 100.0).round(2)
    )

    n_valid_clusters = int(len([c for c in np.unique(labels) if c != -1]))

    return {
        "algorithm": algo_name,
        "feature_cols": list(feature_cols),
        "params": dict(params),
        "impute_strategy": impute_strategy,
        "scaling_method": scaling_method,
        "n_samples": int(n_samples),
        "dropped_na": int(dropped_na),
        "n_clusters_found": n_valid_clusters,
        "metrics": {
            "Jumlah Cluster": n_valid_clusters,
            "Silhouette Score": sil,
            "Davies-Bouldin Index": dbi,
            "Calinski-Harabasz Index": chi,
        },
        "algo_metrics": algo_metrics,
        "metric_note": metric_note,
        "labels": labels,
        "coords_2d": coords_2d,
        "centers_2d": centers_2d,
        "axis_labels": axis_labels,
        "profile_df": profile_df,
        "result_df": result_df,
        "diagnostic_data": diagnostic_data,
    }


def plot_cluster_scatter_2d(
    coords_2d: np.ndarray,
    labels: np.ndarray,
    axis_labels: tuple[str, str],
    centers_2d: np.ndarray | None = None,
) -> go.Figure:
    """Create 2D cluster scatter plot with optional centroids and noise styling."""
    fig = go.Figure()
    unique_lbls = sorted(np.unique(labels).tolist())
    color_idx = 0

    for lbl in unique_lbls:
        mask = labels == lbl
        if int(lbl) == -1:
            name = "Noise (-1)"
            color = "#7A8490"
            symbol = "x"
        else:
            name = f"Cluster {int(lbl)}"
            color = CHART_COLORS[color_idx % len(CHART_COLORS)]
            color_idx += 1
            symbol = "circle"

        fig.add_trace(
            go.Scatter(
                x=coords_2d[mask, 0],
                y=coords_2d[mask, 1],
                mode="markers",
                name=f"{name} (n={int(np.sum(mask))})",
                marker=dict(color=color, size=8, opacity=0.82, symbol=symbol),
            )
        )

    if centers_2d is not None and len(centers_2d) > 0:
        fig.add_trace(
            go.Scatter(
                x=centers_2d[:, 0],
                y=centers_2d[:, 1],
                mode="markers",
                name="Pusat Cluster",
                marker=dict(
                    color="#FFFFFF",
                    size=13,
                    symbol="diamond",
                    line=dict(color=PALETTE["ink"], width=2),
                ),
            )
        )

    return apply_chart_theme(
        fig,
        title="Visualisasi Keanggotaan Cluster (Proyeksi 2D)",
        x_title=axis_labels[0],
        y_title=axis_labels[1],
        height=440,
    )


def plot_cluster_sizes(labels: np.ndarray) -> go.Figure:
    """Create bar chart showing observation counts per cluster."""
    ser = pd.Series(
        ["Noise (-1)" if int(lbl) == -1 else f"Cluster {int(lbl)}" for lbl in labels]
    )
    counts = ser.value_counts().sort_index()
    colors = [
        "#7A8490" if name == "Noise (-1)" else CHART_COLORS[i % len(CHART_COLORS)]
        for i, name in enumerate(counts.index)
    ]
    fig = go.Figure(
        go.Bar(
            x=counts.index.tolist(),
            y=counts.values.tolist(),
            marker_color=colors,
            text=counts.values.tolist(),
            textposition="outside",
        )
    )
    return apply_chart_theme(
        fig,
        title="Distribusi Jumlah Observasi Tiap Cluster",
        x_title="Cluster",
        y_title="Jumlah Observasi",
        height=390,
    )


def plot_cluster_profile_heatmap(profile_df: pd.DataFrame, feature_cols: list[str]) -> go.Figure:
    """Plot standardized (z-score) cluster centroid profile heatmap for interpretation."""
    mat = profile_df[feature_cols].to_numpy(dtype=float)
    if len(mat) > 1:
        col_mean = np.mean(mat, axis=0)
        col_std = np.std(mat, axis=0)
        col_std = np.where(col_std < 1e-9, 1.0, col_std)
        z_mat = np.round((mat - col_mean) / col_std, 2)
    else:
        z_mat = np.zeros_like(mat)

    fig = px.imshow(
        z_mat,
        x=feature_cols,
        y=profile_df["Cluster"].tolist(),
        text_auto=True,
        color_continuous_scale=[[0.0, "#B54708"], [0.5, "#F7F5F0"], [1.0, "#124559"]],
        zmin=-2.0,
        zmax=2.0,
        aspect="auto",
    )
    return apply_chart_theme(
        fig,
        title="Profil Rata-Rata Fitur Tiap Cluster (Skor Relatif Z-Score)",
        x_title="Variabel Fitur",
        y_title="Cluster",
        height=380,
    )


def plot_algorithm_diagnostic(diag: dict[str, Any]) -> go.Figure | None:
    """Create algorithm-specific diagnostic chart (FCM, DBSCAN, Elbow, or Silhouette)."""
    if not diag:
        return None

    dtype = diag.get("type")
    if dtype == "fcm":
        fig = go.Figure(
            go.Histogram(
                x=diag["max_membership"],
                nbinsx=20,
                marker_color=PALETTE["primary"],
                name="Derajat Keanggotaan Maksimum",
            )
        )
        return apply_chart_theme(
            fig,
            title="Distribusi Derajat Keanggotaan Maksimum (FCM)",
            x_title="Nilai Keanggotaan Maksimum (u_max)",
            y_title="Frekuensi Observasi",
            height=370,
        )

    if dtype == "gmm":
        fig = go.Figure(
            go.Histogram(
                x=diag["max_prob"],
                nbinsx=20,
                marker_color=PALETTE["primary"],
                name="Probabilitas Posterior Maksimum",
            )
        )
        return apply_chart_theme(
            fig,
            title="Distribusi Probabilitas Posterior Maksimum (GMM - EM)",
            x_title="Probabilitas Maksimum",
            y_title="Frekuensi Observasi",
            height=370,
        )

    if dtype == "dbscan":
        k_dist = diag["k_dist"]
        fig = go.Figure()
        fig.add_trace(
            go.Scatter(
                x=list(range(len(k_dist))),
                y=k_dist,
                mode="lines",
                name=f"Jarak {diag['k_eff']}-NN Terurut",
                line=dict(color=PALETTE["primary"], width=2.5),
            )
        )
        fig.add_hline(
            y=diag["eps"],
            line_dash="dash",
            line_color=PALETTE["accent"],
            line_width=2,
            annotation_text=f"eps = {diag['eps']}",
        )
        return apply_chart_theme(
            fig,
            title=f"Kurva Jarak {diag['k_eff']}-Nearest Neighbor untuk Evaluasi eps",
            x_title="Indeks Observasi Terurut",
            y_title="Jarak k-NN",
            height=370,
        )

    if dtype == "elbow":
        fig = go.Figure()
        fig.add_trace(
            go.Scatter(
                x=diag["ks"],
                y=diag["inertias"],
                mode="lines+markers",
                name="WCSS (Inertia)",
                line=dict(color=PALETTE["primary"], width=2.5),
                marker=dict(size=8),
            )
        )
        fig.add_vline(
            x=diag["chosen_k"],
            line_dash="dash",
            line_color=PALETTE["accent"],
            line_width=2,
        )
        return apply_chart_theme(
            fig,
            title="Referensi Kurva Elbow K-Means (k = 2 hingga 8)",
            x_title="Jumlah Cluster (k)",
            y_title="WCSS (Inertia)",
            height=370,
        )

    if dtype == "silhouette":
        sil_vals = diag["sil_samples"]
        lbls = diag["labels"]
        df_sil = pd.DataFrame({"Cluster": [f"Cluster {int(l)}" for l in lbls], "Silhouette": sil_vals})
        mean_sil = df_sil.groupby("Cluster")["Silhouette"].mean().reset_index()
        fig = go.Figure(
            go.Bar(
                x=mean_sil["Cluster"],
                y=mean_sil["Silhouette"],
                marker_color=PALETTE["primary"],
                text=np.round(mean_sil["Silhouette"], 3),
                textposition="outside",
            )
        )
        fig.add_hline(y=diag["sil_avg"], line_dash="dash", line_color=PALETTE["accent"], line_width=2)
        return apply_chart_theme(
            fig,
            title="Rata-Rata Silhouette Score per Cluster",
            x_title="Cluster",
            y_title="Silhouette Score",
            height=370,
        )

    return None
