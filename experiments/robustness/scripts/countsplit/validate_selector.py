#!/usr/bin/env python3
"""Check the in-package count-split selector against the Experiment A count-split run.

Usage: validate_selector.py SECTION METHOD OUT_CSV [--expa-folds | --package-folds]

Input: the benchmark-preprocessed section (common.preprocess, as in Experiment A).
--expa-folds passes the exact Experiment A nb_e0.7 split (cs_run.make_folds, restricted
to the dataset's genes), so candidate scores can be compared one to one with the
Experiment A losses; --package-folds lets the package draw its own split (seed 0).
For each candidate the Experiment A call_id is derived from its configuration, so
the scores are matched to dlpfc_v170_all_losses rows offline. Also times the
selection and the final full-data fit and reports peak RSS.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import resource
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp

ROOT = Path("$CHATSPATIAL_WORK_DIR/chatspatial_expA")
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "scripts" / "labelfree" / "countsplit"))


class Ctx:
    def __init__(self, adata):
        self.data = {"d": adata}
        self.warnings = []

    async def get_adata(self, k):
        return self.data[k]

    async def set_adata(self, k, a):
        self.data[k] = a

    async def warning(self, m):
        self.warnings.append(str(m)[:200])

    async def info(self, m):
        pass

    async def error(self, m):
        pass

    def debug(self, m):
        pass

    def log_config(self, t, c):
        pass


def expa_config(method, params, overrides, factor):
    """The Experiment A config dict (run-level fields only) of a candidate."""
    import grid as G

    fields = G.method_fields(method)
    d = {f: getattr(params, f) for f in fields}
    d.update({k: v for k, v in overrides.items() if k in fields})
    if method == "stagate":
        d["stagate_rad_cutoff"] = None if factor is None else f"auto*{factor:g}"
    if method == "graphst" and not d.get("graphst_refinement"):
        d["graphst_radius"] = G.defaults_of("graphst_radius")
    return d


def main():
    import common as C
    import cs_run as R
    import grid as G
    from chatspatial.models.data import SpatialDomainParameters
    from chatspatial.tools import domain_selection as DS
    from chatspatial.tools import spatial_domains as SD

    ap = argparse.ArgumentParser()
    ap.add_argument("section")
    ap.add_argument("method")
    ap.add_argument("out")
    ap.add_argument("--package-folds", action="store_true")
    ap.add_argument("--expa-recipe", action="store_true",
                    help="train share preprocessed exactly as in Experiment A (common.preprocess on all genes)")
    a = ap.parse_args()
    t0 = time.time()
    raw = C.load_raw("dlpfc", a.section)
    pre = C.preprocess(raw)
    params = SpatialDomainParameters(method=a.method, parameter_selection="count_split")
    folds = None
    if not a.package_folds:
        var = {"name": "nb_e0.7", "kind": "nb", "nfold": 1, "eps_train": 0.7}
        fl, _ = R.make_folds(raw, "dlpfc", a.section, var)
        _, tr, te, _, _ = fl[0]
        col = raw.var_names.get_indexer(pre.var_names)
        assert (col >= 0).all()
        folds = (sp.csr_matrix(tr)[:, col], sp.csr_matrix(te)[:, col])
        if a.expa_recipe:
            train_all = sp.csr_matrix(tr)

            async def expa_fold(adata, counts, train, ctx):
                b = raw.copy()
                b.X = train_all.copy()
                return C.preprocess(b), "Experiment A recipe (common.preprocess)"

            DS._preprocess_train_fold = expa_fold
    ctx = Ctx(pre)
    t_sel = time.time()
    out = asyncio.run(
        DS.select_parameters_count_split(
            pre, params, ctx, SD._run_backend_labels, SD._refine_labels, folds=folds
        )
    )
    t_sel = time.time() - t_sel
    t_fit = time.time()
    labels, *_ = asyncio.run(SD._run_domain_backend(pre, out.params, ctx))
    t_fit = time.time() - t_fit
    lab = SD._refine_labels(np.asarray(labels).astype(str), pre, 0.5)
    gt = C.load_gt("dlpfc", a.section)
    ari, nmi, _ = C.gt_scores(pre.obs_names, lab, gt)
    tab = out.table.copy()
    cands = DS.candidate_overrides(params, pre.obsm["spatial"])
    factors = [None, 0.25, 0.5, 2.0, 4.0]
    ids = []
    for i, ov in enumerate(cands):
        factor = None
        if a.method == "stagate":
            r = ov.get("stagate_rad_cutoff")
            base = SD._stagate_auto_radius(np.asarray(pre.obsm["spatial"]))
            factor = None if r is None else min(factors[1:], key=lambda f: abs(f * base - r))
        cfg = expa_config(a.method, params, ov, factor)
        ids.append(C.short_id(G.config_id(a.method, cfg)))
    tab["call_id"] = ids
    tab["section"] = a.section
    tab["method"] = a.method
    tab["folds"] = "package" if a.package_folds else ("expa_recipe" if a.expa_recipe else "expa")
    tab["selection_s"] = round(t_sel, 1)
    tab["final_fit_s"] = round(t_fit, 1)
    tab["peak_rss_gb"] = round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6, 2)
    tab["peak_rss_children_gb"] = round(resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss / 1e6, 2)
    tab["final_ari"] = ari
    tab["final_nmi"] = nmi
    tab["recipe"] = out.summary["train_fold_preprocessing"]
    tab["n_scored_genes"] = out.summary["rule"]
    tab = tab.astype({c: str for c in tab.columns if tab[c].dtype == object})
    tab.to_csv(a.out, index=False)
    print(json.dumps({k: v for k, v in out.summary.items()}, default=str))
    print(f"selection {t_sel:.0f}s, final fit {t_fit:.0f}s, total {time.time() - t0:.0f}s, ARI {ari:.3f}")


if __name__ == "__main__":
    main()
