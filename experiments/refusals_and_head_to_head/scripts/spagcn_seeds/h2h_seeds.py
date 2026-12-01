"""Seed distribution of SpaGCN on the Fig. 2 head-to-head inputs.

Variants (12 DLPFC sections; n_domains = 7, plus 5 where the agent asked for 5):
  OLD  exactly what ChatSpatial 1.5.9 passed to detect_spatial_domains_ez_mode
       (log1p X of the fixture's HVGs; logged again inside ez_mode), dumped by
       run_wrapper.py --input h2h --dump under the installed chatspatial 1.5.9
  NEW  exactly what 1.7.0 (fix/audit-2026-11 6cfea3c) passes (integer counts,
       all genes of layers['counts']), dumped the same way
  UP   upstream SpaGCN 1.2.7 tutorial input (raw counts, all genes, gene
       symbols, full-res pixel coordinates)
For each seed the three SpaGCN seeds are set together (r_seed = t_seed = n_seed).
Labels are scored unrefined (single-call rule) and after ChatSpatial's
refinement (k = 10, threshold 0.5; the agent rule), using the fixture's
obsm['spatial'] for OLD/NEW and full-res [col,row] for UP.

Usage: h2h_seeds.py --variant OLD|NEW|UP --section SID --n 7 --seeds 100,0,1,...
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import pandas as pd
import scipy.sparse as sp

ROOT = "$CHATSPATIAL_WORK_DIR/spagcn_forensics"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", required=True)
    ap.add_argument("--section", required=True)
    ap.add_argument("--n", type=int, required=True)
    ap.add_argument("--seeds", required=True)
    args = ap.parse_args()
    import torch
    torch.set_num_threads(int(os.environ.get("SLURM_CPUS_PER_TASK", "4")))
    import anndata
    import SpaGCN.ez_mode as ez
    from sklearn.metrics import adjusted_rand_score as ARI
    # only for _refine_spatial_domains (identical in 1.5.9 and 1.7.0; vectorized in audit2)
    sys.path.insert(0, ROOT + ("/src/cs_audit2" if args.variant.startswith("AUD") else "/src/cs_fix2"))
    from chatspatial.tools.spatial_domains import _refine_spatial_domains

    sid, v = args.section, args.variant
    obs = pd.read_csv(f"{ROOT}/inputs/{sid}/obs.csv").set_index("barcode")
    if v in ("OLD", "NEW", "AUDS", "AUDA"):
        # AUDS / AUDA: integration/audit2 e8e86a2, single-call path (read_h5ad) / agent path (load_data)
        arm = {"OLD": "XO", "NEW": "XN", "AUDS": "XAS", "AUDA": "XAA"}[v]
        z = np.load(f"{ROOT}/results/wrapper/{arm}/{sid}_s100.matrix.npz", allow_pickle=True)
        X0 = z["X"]  # dtype as passed
        genes = [str(g) for g in z["genes"]]
        names = [str(o) for o in z["obs_names"]]
        x_array, y_array = z["x_array"].tolist(), z["y_array"].tolist()
        x_pixel, y_pixel = z["x_pixel"].tolist(), z["y_pixel"].tolist()
        spatial = np.asarray(z["obsm_spatial"], dtype=float)
    else:
        d = f"{ROOT}/inputs/{sid}"
        X0 = sp.load_npz(f"{d}/counts.npz").toarray().astype(np.float64)
        genes = [g for g in open(f"{d}/genes_symbol.txt").read().split("\n") if g]
        names = obs.index.astype(str).tolist()
        o = obs.reindex(names)
        x_array, y_array = o.array_row.tolist(), o.array_col.tolist()
        x_pixel, y_pixel = o.pxl_row_full.astype(int).tolist(), o.pxl_col_full.astype(int).tolist()
        spatial = o[["pxl_col_full", "pxl_row_full"]].values.astype(float)
    gt = obs.ground_truth.reindex(names)
    ok = gt.notna().values
    g = gt[ok].astype(str).values
    img = np.ones((100, 100, 3), dtype=np.uint8) * 255
    out_dir = f"{ROOT}/results/h2h_seeds/{v}_n{args.n}"
    os.makedirs(out_dir, exist_ok=True)
    rows = []
    for seed in [int(s) for s in args.seeds.split(",")]:
        f = f"{out_dir}/{sid}_s{seed}.csv"
        if os.path.exists(f):
            continue
        a = anndata.AnnData(X=X0.copy(), obs=pd.DataFrame(index=names), var=pd.DataFrame(index=pd.Index(genes)))
        a.var_names_make_unique()
        t0 = time.time()
        y = np.asarray(ez.detect_spatial_domains_ez_mode(
            a, img, x_array, y_array, x_pixel, y_pixel, n_clusters=args.n, histology=False,
            s=1, b=49, p=0.5, r_seed=seed, t_seed=seed, n_seed=seed, compat="spagcn-1.2.7")).astype(str)
        r = anndata.AnnData(obs=pd.DataFrame({"lab": pd.Categorical(y)}, index=names))
        r.obsm["spatial"] = spatial
        yr = np.asarray(_refine_spatial_domains(r, "lab", threshold=0.5)).astype(str)
        pd.DataFrame({"barcode": names, "pred": y, "refined_cs": yr}).to_csv(f, index=False)
        rec = {"variant": v, "section": sid, "n": args.n, "seed": seed, "ari": ARI(g, y[ok]),
               "ari_refined": ARI(g, yr[ok]), "k": len(set(y)), "runtime": time.time() - t0,
               "n_genes": len(genes), "dtype": str(X0.dtype)}
        json.dump(rec, open(f[:-4] + ".json", "w"))
        print(json.dumps(rec), flush=True)


if __name__ == "__main__":
    main()
