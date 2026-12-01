#!/usr/bin/env python3
"""Export the Fig. 4 tables from any set of experiment-A stages (generalizes export_figA.py).

Usage: export170.py MAIN NOISE PLATFORMS OUTDIR [SUFFIX]
  e.g. export170.py dlpfc155 noise155 platforms155 figA_check      (must reproduce paper/data/expA)
       export170.py dlpfc170 noise170 platforms170 figA_export170 _v170
Writes to results/OUTDIR: strategy_scores_all, sensitivity_dlpfc, sensitivity_platforms,
noise_retention, platform_method_means (as export_figA.py), plus default_calls,
variance_decomposition_dlpfc (the decomposition behind Fig. 4e,f and the SI eta^2
paragraph) and configurations_<MAIN|PLATFORMS>.csv.gz (all rows of the stage).
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C  # noqa: E402
import evaluate as E  # noqa: E402
import select_rule as S  # noqa: E402

MAIN, NOISE, PLAT, OUTNAME = sys.argv[1:5]
SUF = sys.argv[5] if len(sys.argv) > 5 else ""
OUT = C.ROOT / "results" / OUTNAME
OUT.mkdir(exist_ok=True)


def save(df, name):
    df.to_csv(OUT / f"{name}{SUF}.csv", index=False)


df = S.load_stage(MAIN); df["section"] = df.section.astype(str)
sel = S.strategy_table(MAIN); sel["section"] = sel.section.astype(str)
sc = E.strategy_scores(df, sel)
dfp = S.load_stage(PLAT); dfp["section"] = dfp.section.astype(str)
selp = S.strategy_table(PLAT); selp["section"] = selp.section.astype(str)
scp = E.strategy_scores(dfp, selp)
sc_all = pd.concat([sc, scp]); save(sc_all, "strategy_scores_all")

g = df[(df.status == "ok") & (df.rep == "full") & (df.strategy.isin(["grid", "default"]))]
save(g.groupby(["dataset", "section", "method"]).gt_ari.agg(["min", "median", "max", "count"]).reset_index(),
     "sensitivity_dlpfc")
gp = dfp[(dfp.status == "ok") & (dfp.rep == "full") & (dfp.strategy.isin(["grid", "default"]))]
save(gp.groupby(["dataset", "section", "method"]).gt_ari.agg(["min", "median", "max", "count"]).reset_index(),
     "sensitivity_platforms")

noise = S.load_stage(NOISE, conditions=tuple(C.NOISE_CONDITIONS))
noise = noise[(noise.status == "ok") & (noise.rep == "full")].copy()
noise["section"] = noise.section.astype(str); noise["strategy"] = noise.strategy.astype(str)
cl = sc[sc.dataset == "dlpfc"].set_index(["section", "method", "strategy"]).ari
rows = []
for cond, gg in noise.groupby("condition"):
    gi = gg.set_index(["section", "method", "strategy"]).gt_ari
    gi = gi[~gi.index.duplicated()]
    common = gi.index.intersection(cl.index)
    for strat in ["default", "rule", "expert", "oracle"]:
        idx = [i for i in common if i[2] == strat]
        if not idx:
            continue
        rows.append({"condition": cond, "strategy": strat, "noisy_mean": gi[idx].mean(), "clean_mean": cl[idx].mean(),
                     "retention": gi[idx].mean() / cl[idx].mean(), "n_cells": len(idx)})
save(pd.DataFrame(rows), "noise_retention")

# dlpfc_array (the May-2026 array-coordinate SpaGCN continuity arm) is not a benchmark sample;
# export_figA.py let it into the Visium SpaGCN mean (Fig. 4d,e), the figure and evaluate.py exclude it.
plat = sc_all[sc_all.dataset != "dlpfc_array"]
plat = plat.assign(platform=plat.dataset.map(lambda d: C.DATASETS[d]["platform"]))
pm = plat.groupby(["platform", "strategy", "method"]).ari.mean().reset_index()
save(pm, "platform_method_means")

dc = pd.concat([sel, selp])
dc = dc[(dc.strategy == "default") & (dc.dataset != "dlpfc_array")][["dataset", "section", "method", "call_id"]]
save(dc, "default_calls")


# ---- variance decomposition (Fig. 4e,f; SI); reproduces variance_decomposition_dlpfc.csv
def vardec(g, pm):
    g = g[g.dataset == "dlpfc"].copy()
    rows = []
    y = g.gt_ari
    for level, w in (("global_unweighted", pd.Series(1.0, index=g.index)),
                     ("global_equal_weighted", 1.0 / g.groupby(["method", "section"]).gt_ari.transform("size"))):
        mu = (w * y).sum() / w.sum()
        tot = (w * (y - mu) ** 2).sum()

        def ss(keys):
            m = (w * y).groupby([g[k] for k in keys]).sum() / w.groupby([g[k] for k in keys]).sum()
            mm = pd.Series(m.reindex(pd.MultiIndex.from_frame(g[keys]) if len(keys) > 1 else g[keys[0]]).values,
                           index=g.index)
            return (w * (mm - mu) ** 2).sum()
        sm, ss_, sms = ss(["method"]), ss(["section"]), ss(["method", "section"])
        for f, v in (("within_method_parameters", 1 - sms / tot), ("method", sm / tot),
                     ("section", ss_ / tot), ("method_x_section", (sms - sm - ss_) / tot)):
            rows.append({"level": level, "factor": f, "eta2": v, "n": len(g)})
    for m, d in g.groupby("method"):
        cfg = d.config_spec.map(json.loads)
        keys = sorted(set().union(*[set(c) for c in cfg]) - {"refine_domains", "refinement_threshold"})
        yy = d.gt_ari - d.groupby("section").gt_ari.transform("mean")
        tot = ((yy - yy.mean()) ** 2).sum()
        for k in keys + ["spatial_refinement"]:
            v = (d.refine_domains.astype(str) + "_" + d.refinement_threshold.astype(str)) if k == "spatial_refinement" \
                else cfg.map(lambda c: str(c.get(k)))
            mm = yy.groupby(v).transform("mean")
            rows.append({"level": f"method_{m}", "factor": k, "eta2": ((mm - yy.mean()) ** 2).sum() / tot, "n": len(d)})
    d = pm[pm.strategy == "default"]
    y = d.ari; mu = y.mean(); tot = ((y - mu) ** 2).sum()
    sm = ((d.groupby("method").ari.transform("mean") - mu) ** 2).sum()
    sp = ((d.groupby("platform").ari.transform("mean") - mu) ** 2).sum()
    for f, v in (("method_x_platform", 1 - (sm + sp) / tot), ("method", sm / tot), ("platform", sp / tot)):
        rows.append({"level": "cross_platform_default", "factor": f, "eta2": v, "n": len(d)})
    return pd.DataFrame(rows)


save(vardec(g, pm), "variance_decomposition_dlpfc")

# ---- full configuration tables (all rows, all replicates)
for st in (MAIN, PLAT):
    files = sorted((C.ROOT / "results" / st).rglob("task_*.csv"))
    pd.concat([pd.read_csv(f, dtype=str, keep_default_na=False) for f in files], ignore_index=True) \
        .to_csv(OUT / f"configurations_{st}.csv.gz", index=False)
print("exported to", OUT)
