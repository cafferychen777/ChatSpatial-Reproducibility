#!/usr/bin/env python3
"""Count-splitting array task: cluster configurations on a training fold, score on the test fold.

Usage: cs_run.py TASK_JSON | --tasks-dir DIR (index from SLURM_ARRAY_TASK_ID)

Task JSON: dataset, section, method, stage, variant {name, kind: pois|nb, nfold, eps_train},
folds [fold indices to run], calls [{call_id, config, strategy}].
  nfold == 1: one split, train share eps_train, test share 1 - eps_train.
  nfold == M: M equal folds; fold m is tested, the other M-1 are summed for training.
The split is a deterministic function of (dataset, section, variant name), so every task of
the same section and variant sees identical folds. Preprocessing uses only the training fold.
Rows (one per call x fold x post-processing x gene set) are appended to a CSV; unrefined
training-fold labels go to a gzip JSON-lines file.
"""
from __future__ import annotations

import argparse
import gzip
import json
import os
import sys
import time
import traceback
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp

ROOT = Path(os.environ.get("EXPA_ROOT", "$CHATSPATIAL_WORK_DIR/chatspatial_expA"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(ROOT / "scripts"))
import common as C  # noqa: E402
import grid as G  # noqa: E402
import cs_common as CS  # noqa: E402

COLS = ["stage", "dataset", "section", "method", "variant", "fold", "call_id", "strategy", "config",
        "post", "geneset", "K", "pois_dev", "mult_nll", "nb_dev", "mse_log", "naive_pois_dev",
        "train_ari", "train_nmi", "runtime_s", "status", "error"]
POST_THR = 0.5  # schema-default post-processing (refine_domains=True, threshold 0.5)


def make_folds(raw, dataset, sid, var):
    """Return list of (fold index, train counts, test counts, ratio, size_test) and the NB size."""
    X = sp.csr_matrix(raw.X)
    rng = np.random.default_rng(C.stable_seed("countsplit", dataset, sid, var["name"]))
    size = CS.estimate_nb_size(X, np.asarray(raw.obsm["spatial"], dtype=float))
    M = int(var["nfold"])
    if M == 1:
        e = float(var["eps_train"])
        parts = CS.split_counts(X, [e, 1 - e], var["kind"], rng, size)
        tr, te = parts
        folds = [(0, tr, te, (1 - e) / e, 1 - e)]
    else:
        parts = CS.split_counts(X, [1.0 / M] * M, var["kind"], rng, size)
        folds = []
        for m in range(M):
            te = parts[m]
            tr = sp.csr_matrix(X - te)
            folds.append((m, tr, te, 1.0 / (M - 1), 1.0 / M))
    out = []
    for m, tr, te, ratio, eps_te in folds:
        size_te = size * eps_te if var["kind"] == "nb" else size
        out.append((m, tr, te, ratio, size_te))
    return out, size


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("task", nargs="?")
    ap.add_argument("--tasks-dir")
    args = ap.parse_args()
    tpath = Path(args.task) if args.task else \
        Path(args.tasks_dir) / f"task_{int(os.environ['SLURM_ARRAY_TASK_ID']):05d}.json"
    T = json.loads(tpath.read_text())
    ds, sid, method, var, stage = T["dataset"], T["section"], T["method"], T["variant"], T["stage"]
    outdir = ROOT / "results" / "countsplit" / stage / ds / sid / var["name"] / method
    outdir.mkdir(parents=True, exist_ok=True)
    out_csv = outdir / f"{tpath.stem}.csv"
    labfile = outdir / f"{tpath.stem}_labels.jsonl.gz"
    done = set()
    if out_csv.exists():
        prev = pd.read_csv(out_csv, dtype=str, keep_default_na=False)
        prev = prev[prev.status == "ok"]  # errors are retried on a rerun
        done = set(zip(prev.call_id, prev.fold.astype(int)))
    print(f"[{time.strftime('%H:%M:%S')}] {tpath.name}: {ds}/{sid}/{var['name']}/{method} "
          f"{len(T['calls'])} calls x folds {T['folds']}, {len(done)} done", flush=True)

    gt = C.load_gt(ds, sid)
    raw = C.load_raw(ds, sid)
    raw.X = sp.csr_matrix(raw.X)
    nonint = float(np.abs(raw.X.data - np.round(raw.X.data)).max()) if raw.X.nnz else 0.0
    if nonint > 1e-6:
        print(f"WARNING: non-integer counts (max frac {nonint:.3g}); rounding for the split", flush=True)
    folds, size = make_folds(raw, ds, sid, var)
    print(f"[{time.strftime('%H:%M:%S')}] split ready; NB size median {np.median(size):.3g}", flush=True)

    timed_out = set()
    for m, Xtr, Xte, ratio, size_te in folds:
        if m not in T["folds"]:
            continue
        if all((c["call_id"], m) in done for c in T["calls"]):
            continue
        a = raw.copy()
        a.X = Xtr.copy()
        pre = C.preprocess(a)
        coords = pre.obsm["spatial"]
        gidx_all = raw.var_names.get_indexer(pre.var_names)
        hv = pre.var["highly_variable"].values.astype(bool)
        gsets = {"hvg": gidx_all[hv], "all": gidx_all}
        scorers = {k: CS.Scorer(Xtr, Xte, gsets[k], ratio, size_te[gsets[k]])
                   for k in T.get("genesets", ["hvg", "all"])}
        print(f"[{time.strftime('%H:%M:%S')}] fold {m}: train {Xtr.sum():.0f} / test {Xte.sum():.0f} UMIs, "
              f"{hv.sum()} hvg, {len(gidx_all)} genes", flush=True)
        for call in T["calls"]:
            cid = call["call_id"]
            if (cid, m) in done:
                continue
            base = dict(stage=stage, dataset=ds, section=sid, method=method, variant=var["name"],
                        fold=m, call_id=cid, strategy=call.get("strategy", "grid"),
                        config=C.jdump(call["config"]))
            rows = []
            tkey = (m, str(call["config"].get("stagate_rad_cutoff"))) if method == "stagate" else None
            try:
                if tkey is not None and tkey in timed_out:
                    raise TimeoutError("training timeout (same STAGATE graph already exceeded the cap; not rerun)")
                cfg = G.resolve(call["config"], coords)
                try:
                    r = C.call_tool(pre, method, cfg)
                except Exception as e:
                    if tkey is not None and "timeout" in str(e).lower():
                        timed_out.add(tkey)
                    raise
                lab0 = np.asarray(r["labels"]).astype(str)
                with gzip.open(labfile, "at") as fh:
                    fh.write(json.dumps({"call_id": cid, "fold": m, "labels": lab0.tolist()}) + "\n")
                for post, lab in (("raw", lab0), ("ref", C.refine(lab0, coords, POST_THR))):
                    ari, nmi, _ = C.gt_scores(pre.obs_names, lab, gt)  # diagnostic only, never used to select
                    for gs, sc in scorers.items():
                        rows.append(dict(base, post=post, geneset=gs, **sc.score(lab), train_ari=ari,
                                         train_nmi=nmi, runtime_s=round(r["runtime"], 2),
                                         status="ok", error=""))
            except Exception as e:
                rows.append(dict(base, post="", geneset="", status="error",
                                 error=f"{type(e).__name__}: {str(e)[:300]}"))
                traceback.print_exc()
            df = pd.DataFrame(rows).reindex(columns=COLS)
            df.to_csv(out_csv, mode="a", header=not out_csv.exists(), index=False)
            print(f"[{time.strftime('%H:%M:%S')}] {cid} fold {m} {rows[0]['status']} "
                  f"K={rows[0].get('K')} {rows[0].get('runtime_s')}s", flush=True)
    print("TASK DONE", flush=True)


if __name__ == "__main__":
    main()
