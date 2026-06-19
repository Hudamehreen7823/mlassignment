"""
ml_engine.py
-------------
Unsupervised K-Means clustering to group students into engagement profiles:
"High Engagement", "Passive/Unstable", and "At-Risk".

The number of K-Means clusters is configurable via the UI (k may be >3).
After clustering, clusters are ranked by their mean Attendance_Percentage
(secondary tie-break on Join_Latency_Minutes and Disconnection_Count) and
mapped onto the 3 business-facing engagement profiles by splitting the
ranked clusters into 3 roughly-equal tiers.
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

logger = logging.getLogger("ml_engine")
logger.setLevel(logging.INFO)

FEATURE_COLUMNS = [
    "Unique_Minutes",
    "Attendance_Percentage",
    "Join_Latency_Minutes",
    "Disconnection_Count",
]

PROFILE_TIERS = ["High Engagement", "Passive/Unstable", "At-Risk"]


def run_clustering(df: pd.DataFrame, n_clusters: int = 3, random_state: int = 42) -> pd.DataFrame:
    """
    Run K-Means on engagement features and assign each row an
    'Engagement_Profile' label plus a 'Needs_Followup' boolean flag.

    Parameters
    ----------
    df : DataFrame containing FEATURE_COLUMNS (one row per student-topic).
    n_clusters : number of K-Means clusters (>= 2). Clamped to the number
                 of available samples if the dataset is very small.
    random_state : seed for reproducibility.

    Returns
    -------
    DataFrame: a copy of df with two new columns:
        - Cluster (raw K-Means label, int)
        - Engagement_Profile (one of PROFILE_TIERS)
        - Needs_Followup (bool)
    """
    df = df.copy()

    n_samples = len(df)
    if n_samples == 0:
        df["Cluster"] = pd.Series(dtype=int)
        df["Engagement_Profile"] = pd.Series(dtype=str)
        df["Needs_Followup"] = pd.Series(dtype=bool)
        return df

    # K-Means requires n_clusters <= n_samples
    effective_k = max(1, min(n_clusters, n_samples))
    if effective_k != n_clusters:
        logger.warning(
            "Requested %d clusters but only %d sample(s) available; using k=%d.",
            n_clusters, n_samples, effective_k,
        )

    X = df[FEATURE_COLUMNS].fillna(0.0).to_numpy()

    if effective_k == 1 or n_samples < 2:
        df["Cluster"] = 0
    else:
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X)

        kmeans = KMeans(n_clusters=effective_k, random_state=random_state, n_init=10)
        df["Cluster"] = kmeans.fit_predict(X_scaled)

    df["Engagement_Profile"] = _map_clusters_to_profiles(df)
    df["Needs_Followup"] = df["Engagement_Profile"].isin(["At-Risk", "Passive/Unstable"])

    logger.info(
        "Clustering complete (k=%d). Profile distribution:\n%s",
        effective_k, df["Engagement_Profile"].value_counts().to_string(),
    )
    return df


def _map_clusters_to_profiles(df: pd.DataFrame) -> pd.Series:
    """
    Rank clusters by mean Attendance_Percentage (desc), with
    Join_Latency_Minutes (asc) and Disconnection_Count (asc) as tie-breakers
    -- i.e. "best behaving" cluster ranks first. Then split the ranked
    cluster list into up to 3 tiers and map to PROFILE_TIERS.
    """
    cluster_stats = (
        df.groupby("Cluster")[
            ["Attendance_Percentage", "Join_Latency_Minutes", "Disconnection_Count"]
        ]
        .mean()
        .sort_values(
            by=["Attendance_Percentage", "Join_Latency_Minutes", "Disconnection_Count"],
            ascending=[False, True, True],
        )
    )

    ranked_clusters = list(cluster_stats.index)
    n_clusters = len(ranked_clusters)

    # Split ranked clusters into up to 3 tiers (best -> worst)
    tiers = np.array_split(ranked_clusters, min(3, n_clusters))

    cluster_to_profile = {}
    for tier_idx, tier_clusters in enumerate(tiers):
        profile_label = PROFILE_TIERS[min(tier_idx, len(PROFILE_TIERS) - 1)]
        for cluster_id in tier_clusters:
            cluster_to_profile[cluster_id] = profile_label

    return df["Cluster"].map(cluster_to_profile)
