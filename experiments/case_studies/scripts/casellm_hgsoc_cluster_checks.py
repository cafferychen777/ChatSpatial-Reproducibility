#!/usr/bin/env python
"""HGSOC: do the CNV clusters differ in tumor content and form spatially contiguous regions? (small CSVs; local)

Per patient, on the clustered (tumor-enriched) spots of spots/{pid}.csv:
  Kruskal-Wallis test of the RCTD tumor-cell proportion across CNV clusters, epsilon^2 = (H - k + 1) / (n - k),
  and the mean tumor-cell proportion of each cluster;
  neighbour agreement: fraction of each spot's 6 nearest clustered spots (Euclidean, spot coordinates) with the same
  cluster, against 1,000 random permutations of the cluster labels (seed 0).
Usage: casellm_hgsoc_cluster_checks.py TABLE_DIR OUT_CSV
"""
import sys

import numpy as np
import pandas as pd
from scipy import stats
from scipy.spatial import cKDTree

T, OUT = sys.argv[1], sys.argv[2]
rng = np.random.default_rng(0)
rows = []
for p in [f"P{i}" for i in range(1, 9)]:
    d = pd.read_csv(f"{T}/spots/{p}.csv", index_col=0, dtype={"cnv_clusters": str})
    c = d[d["cnv_clusters"].notna()]
    groups = [g["RCTD_Tumour_cells"].to_numpy() for _, g in c.groupby("cnv_clusters")]
    H, pk = stats.kruskal(*groups)
    n, k = len(c), len(groups)
    nn = cKDTree(c[["spatial_x", "spatial_y"]].to_numpy()).query(c[["spatial_x", "spatial_y"]].to_numpy(), k=7)[1][:, 1:]
    lab = c["cnv_clusters"].to_numpy()
    same = (lab[nn] == lab[:, None]).mean()
    perm = np.array([(lp[nn] == lp[:, None]).mean() for lp in (rng.permutation(lab) for _ in range(1000))])
    perm_p = (int((perm >= same).sum()) + 1) / (len(perm) + 1)
    rows.append({"patient": p, "n_clustered": n, "n_clusters": k, "kruskal_H": H, "kruskal_p": pk,
                 "epsilon2_tumor": (H - k + 1) / (n - k),
                 "cluster_mean_tumor": c.groupby("cnv_clusters")["RCTD_Tumour_cells"].mean().round(3).to_dict(),
                 "nn6_same_cluster": same, "nn6_perm_mean": perm.mean(), "nn6_perm_max": perm.max(),
                 "nn6_perm_p": perm_p})
r = pd.DataFrame(rows)
r.to_csv(OUT, index=False)
print(r.to_string())
