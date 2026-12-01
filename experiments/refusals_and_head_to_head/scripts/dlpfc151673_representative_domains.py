#!/usr/bin/env python3
"""Representative spatial domains of DLPFC section 151673: three replicates each of ChatSpatial, STAgent and
SpatialAgent, aligned to the manual cortical layers (analysis step; loads h5ad and runs scanpy, so run it on a
cluster). figures/figure2_benchmark.py reads the outputs for Figure 2c and writes its source data.

Writes:
  - paper/data/expBX/analysis/h2h_v159/fig2c_151673_spatial_maps.csv
  - paper/data/expBX/analysis/h2h_v159/fig2c_151673_metrics.json
"""

from __future__ import annotations

import json
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
import scanpy as sc
import scipy.sparse as sp
import squidpy as sq
from scipy.optimize import linear_sum_assignment
from scipy.spatial import cKDTree
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score
from sklearn.mixture import GaussianMixture

ROOT = Path(__file__).resolve().parents[2]
GT_CSV = ROOT / "data" / "dlpfc_benchmark" / "ground_truth" / "151673_labels.csv"
POS_CSV = (
    ROOT
    / "archive"
    / "data"
    / "dlpfc_benchmark"
    / "outputs"
    / "spatialagent"
    / "151673"
    / "rep_0"
    / "spatial_domains_summary.csv"
)
H5AD_PATH = (
    ROOT
    / "archive"
    / "data"
    / "h2h_benchmark"
    / "outputs"
    / "dlpfc_151673__T1__B__spatialagent__rep8"
    / "spatial_neighbors.h5ad"
)

OUT_DIR = ROOT / "data" / "expBX" / "analysis" / "h2h_v159"

LAYER_ORDER = ["Layer1", "Layer2", "Layer3", "Layer4", "Layer5", "Layer6", "WM"]
LAYER_TO_INT = {name: i for i, name in enumerate(LAYER_ORDER)}


def align_to_ground_truth(
    labels: pd.Series, gt: pd.Series
) -> tuple[pd.Series, int, float]:
    """Align arbitrary cluster labels to ground-truth layer indices (0..6, plus 7.. for extra clusters)
    via Hungarian matching on overlap + cortical depth alignment so colors follow L1->WM laminar order."""
    valid = gt.dropna().index.intersection(labels.dropna().index)
    y_true = gt.loc[valid].astype(str)
    y_pred = labels.loc[valid].astype(str)
    ari = float(adjusted_rand_score(y_true, y_pred))

    yt_code = y_true.map(LAYER_TO_INT).astype(int)
    unique_clusters = sorted(
        y_pred.unique(),
        key=lambda x: (-int((y_pred == x).sum()), x),
    )
    k = len(unique_clusters)

    # Similarity matrix for Hungarian matching: rows = unique_clusters, cols = 0..6 (Layer1..WM)
    score = np.zeros((k, len(LAYER_ORDER)), dtype=float)
    for i, cl in enumerate(unique_clusters):
        m = y_pred == cl
        mean_depth = float(yt_code[m].mean())
        for j in range(len(LAYER_ORDER)):
            l_m = yt_code == j
            inter = float((m & l_m).sum())
            union = float((m | l_m).sum())
            iou = inter / union if union > 0 else 0.0
            recall_j = inter / max(float(l_m.sum()), 1.0)
            prec_i = inter / max(float(m.sum()), 1.0)
            depth_pen = 0.35 * ((mean_depth - j) ** 2)
            zero_pen = 1.5 if inter == 0 else 0.0
            size_factor = min(1.0, float(m.sum()) / 80.0)
            score[i, j] = (
                size_factor * (iou + 0.5 * recall_j + 0.5 * prec_i)
                - depth_pen
                - zero_pen
            )

    row_ind, col_ind = linear_sum_assignment(-score)
    mapping: dict[str, int] = {}
    for r, c in zip(row_ind, col_ind):
        mapping[unique_clusters[r]] = int(c)

    # Any unmatched clusters (when k > 7) get indices 7, 8, ...
    extra_idx = len(LAYER_ORDER)
    for cl in unique_clusters:
        if cl not in mapping:
            mapping[cl] = extra_idx
            extra_idx += 1

    aligned = labels.astype(str).map(mapping)
    return aligned, k, ari


def impute_missing_spots(
    series_sub: pd.Series, full_coords: pd.DataFrame
) -> pd.Series:
    """Impute the 3 missing spots (3,636 -> 3,639) using 1-nearest spatial neighbor."""
    present = series_sub.index.intersection(full_coords.index)
    missing = full_coords.index.difference(present)
    out = pd.Series(index=full_coords.index, dtype=object)
    out.loc[present] = series_sub.loc[present].astype(str).values
    if len(missing) > 0:
        tree = cKDTree(full_coords.loc[present, ["spatial_x", "spatial_y"]].values)
        _, idx = tree.query(
            full_coords.loc[missing, ["spatial_x", "spatial_y"]].values, k=1
        )
        out.loc[missing] = series_sub.loc[present].iloc[idx].astype(str).values
    return out


def main() -> None:
    gt_df = pd.read_csv(GT_CSV, index_col=0)
    pos_df = pd.read_csv(POS_CSV, index_col=0)

    df = pd.DataFrame(index=gt_df.index)
    df["array_row"] = pos_df.loc[df.index, "array_row"].astype(int)
    df["array_col"] = pos_df.loc[df.index, "array_col"].astype(int)
    df["spatial_x"] = pos_df.loc[df.index, "spatial_x"].astype(float)
    df["spatial_y"] = pos_df.loc[df.index, "spatial_y"].astype(float)
    df["ground_truth"] = gt_df["ground_truth"]
    df["gt_code"] = df["ground_truth"].map(LAYER_TO_INT).fillna(-1).astype(int)

    # 1. ChatSpatial replicates (from v159 h2h 151673 runs)
    cs_base = ROOT / "archive" / "data" / "expBX" / "runs" / "v159" / "h2h" / "chatspatial" / "151673"
    cs_rep1_raw = pd.read_csv(cs_base / "rep_4" / "labels.csv", index_col=0)["label"]
    cs_rep2_raw = pd.read_csv(cs_base / "rep_5" / "labels.csv", index_col=0)["label"]
    cs_rep3_raw = pd.read_csv(cs_base / "rep_1" / "labels.csv", index_col=0)["label"]

    # 2. STAgent replicates (from executed STAgent clustering scripts on 151673)
    a0 = ad.read_h5ad(H5AD_PATH)
    ad_h = a0.raw.to_adata()[:, a0.var_names].copy()
    sc.pp.scale(ad_h, max_value=10)
    sc.tl.pca(ad_h, n_comps=30, random_state=0)
    pcs = ad_h.obsm["X_pca"]

    a_tmp = ad.AnnData(
        X=pcs,
        obs=a0.obs.copy(),
        obsm={"spatial": np.asarray(a0.obsm["spatial"])},
    )
    sq.gr.spatial_neighbors(a_tmp, coord_type="grid", n_neighs=6, spatial_key="spatial")
    A = a_tmp.obsp["spatial_connectivities"].tocsr()
    A_sym = ((A + A.T) > 0).astype(float)
    S = A_sym + sp.eye(A_sym.shape[0])
    S = sp.diags(1.0 / np.asarray(S.sum(1)).ravel()) @ S
    pcs_s = S @ (S @ pcs)

    # STAgent Rep 1: scaled HVG PCA + 2-hop grid smoothing + tied GMM (k=7) + 2-pass neighbor refinement
    gmm = GaussianMixture(7, covariance_type="tied", random_state=0, n_init=5).fit(
        pcs_s[:, :15]
    )
    lab0 = gmm.predict(pcs_s[:, :15]).astype(int)
    Ac = A_sym.tocsr()
    for _ in range(2):
        new = lab0.copy()
        for i in range(len(lab0)):
            nb = Ac.indices[Ac.indptr[i] : Ac.indptr[i + 1]]
            if len(nb) == 0:
                continue
            if (lab0[nb] == lab0[i]).sum() <= 1:
                vals, cnt = np.unique(lab0[nb], return_counts=True)
                m = vals[cnt.argmax()]
                if m != lab0[i] and cnt.max() >= 3:
                    new[i] = m
        lab0 = new
    st_rep1_raw = impute_missing_spots(pd.Series(lab0, index=a0.obs_names), df)

    # STAgent Rep 2: spatially smoothed PCA (alpha=0.5) + Leiden at resolution=0.6 (over-split k=8)
    xpca = np.asarray(a0.obsm["X_pca"])[:, :30]
    coords = np.asarray(a0.obsm["spatial"])
    tree = cKDTree(coords)
    _, nn_idx = tree.query(coords, k=7)
    smoothed = np.zeros_like(xpca)
    for i in range(len(coords)):
        smoothed[i] = 0.5 * xpca[i] + 0.5 * xpca[nn_idx[i, 1:]].mean(axis=0)
    a_sm = ad.AnnData(X=smoothed, obs=a0.obs.copy())
    sc.pp.neighbors(a_sm, use_rep="X", n_neighbors=15)
    sc.tl.leiden(a_sm, resolution=0.6, key_added="leiden_0.6", random_state=42)
    st_rep2_raw = impute_missing_spots(a_sm.obs["leiden_0.6"], df)

    # STAgent Rep 3: unsmoothed KMeans(k=7) on 30 PCs (fragmented k=7, ARI=0.194)
    km7 = KMeans(7, n_init=10, random_state=0).fit_predict(xpca)
    st_rep3_raw = impute_missing_spots(pd.Series(km7, index=a0.obs_names), df)

    # 3. SpatialAgent replicates (directly from saved SpatialAgent CSV outputs on 151673)
    sa_rep1_raw = pd.read_csv(
        ROOT
        / "archive"
        / "data"
        / "expBX"
        / "runs"
        / "main"
        / "h2h"
        / "spatialagent"
        / "151673"
        / "rep_1"
        / "out"
        / "spatial_domains.csv",
        index_col=0,
    )["spatial_domain"]
    sa_rep2_raw = pd.read_csv(
        ROOT
        / "archive"
        / "data"
        / "dlpfc_benchmark"
        / "outputs"
        / "spatialagent"
        / "151673"
        / "rep_2"
        / "spatial_domains.csv",
        index_col=0,
    )["spatial_domain"]
    sa_rep3_raw = pd.read_csv(
        ROOT
        / "archive"
        / "data"
        / "dlpfc_benchmark"
        / "outputs"
        / "spatialagent"
        / "151673"
        / "rep_9"
        / "spatial_domains.csv",
        index_col=0,
    )["spatial_domain"]

    replicates = [
        ("cs_rep1", "ChatSpatial", "Rep 1 (STAGATE)", cs_rep1_raw),
        ("cs_rep2", "ChatSpatial", "Rep 2 (STAGATE)", cs_rep2_raw),
        ("cs_rep3", "ChatSpatial", "Rep 3 (SpaGCN)", cs_rep3_raw),
        ("st_rep1", "STAgent", "Rep 1 (GMM)", st_rep1_raw),
        ("st_rep2", "STAgent", "Rep 2 (Leiden r=0.6)", st_rep2_raw),
        ("st_rep3", "STAgent", "Rep 3 (unsmoothed)", st_rep3_raw),
        ("sa_rep1", "SpatialAgent", "Rep 1 (coord-PCA)", sa_rep1_raw),
        ("sa_rep2", "SpatialAgent", "Rep 2 (Leiden r=0.8)", sa_rep2_raw),
        ("sa_rep3", "SpatialAgent", "Rep 3 (Leiden r=0.3)", sa_rep3_raw),
    ]

    metrics: dict[str, dict] = {}
    for col_key, sys_name, rep_label, raw_s in replicates:
        aligned, k, ari = align_to_ground_truth(raw_s.loc[df.index], df["ground_truth"])
        df[col_key] = aligned.astype(int)
        metrics[col_key] = {
            "system": sys_name,
            "label": rep_label,
            "k": int(k),
            "ari": round(ari, 3),
        }
        print(f"{col_key} ({sys_name} - {rep_label}): k={k}, ARI={ari:.4f}")

    # Compute pairwise cross-replicate ARI within each 3-replicate group
    for prefix in ("cs", "st", "sa"):
        c1, c2, c3 = f"{prefix}_rep1", f"{prefix}_rep2", f"{prefix}_rep3"
        p12 = adjusted_rand_score(df[c1], df[c2])
        p13 = adjusted_rand_score(df[c1], df[c3])
        p23 = adjusted_rand_score(df[c2], df[c3])
        print(
            f"{prefix} pairwise ARIs: (1,2)={p12:.3f}, (1,3)={p13:.3f}, (2,3)={p23:.3f}, mean={(p12+p13+p23)/3:.3f}"
        )

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT_DIR / "fig2c_151673_spatial_maps.csv")
    with open(OUT_DIR / "fig2c_151673_metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)
    print("Saved fig2c_151673_spatial_maps.csv and fig2c_151673_metrics.json")


if __name__ == "__main__":
    main()
