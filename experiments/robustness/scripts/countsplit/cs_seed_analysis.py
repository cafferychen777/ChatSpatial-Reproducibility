#!/usr/bin/env python3
"""SpaGCN seed robustness of count-splitting selection (v170).

For each train seed (100 = schema default, 7, 2026) and rule (variant, loss, free/fixed K), the
selected configuration of each section is scored on the FULL data at seeds 7, 100 and 2026; the
gain is compared with the default configuration scored the same way (seed-averaged), and with
the seed-to-seed spread of the default itself.
"""
import glob
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, "$CHATSPATIAL_CODE_DIR/paper/data/expA")
import cv_rule as CV  # noqa: E402

D = "$CHATSPATIAL_CODE_DIR/paper/data/expA/labelfree/countsplit"
ev = pd.concat([pd.read_csv(f, dtype={"section": str}) for f in glob.glob(f"{D}/seedeval/*.csv")])
t170 = pd.read_csv(f"{D}/../../configurations_dlpfc170.csv.gz", dtype={"section": str})
t170 = t170[(t170.dataset == "dlpfc") & (t170.method == "spagcn") & (t170.rep == "full") &
            (t170.refine_domains.astype(str) == "True") & (t170.refinement_threshold == 0.5)].drop_duplicates(["section", "call_id"])
chk = ev[ev.seed == 100].merge(t170[["section", "call_id", "gt_ari"]], on=["section", "call_id"], suffixes=("", "_tab"))
print(f"seed-100 reproduction of the 1.7.0 table: max |dARI| = {(chk.gt_ari - chk.gt_ari_tab).abs().max():.2e} over {len(chk)}")
avg = ev.groupby(["section", "call_id"])[["gt_ari", "gt_nmi"]].mean()
per_seed = ev.set_index(["section", "call_id", "seed"])[["gt_ari", "gt_nmi"]]
S = pd.read_csv(f"{D}/spagcn_seed_selections_v170.csv", dtype={"section": str})
dflt_id = t170[t170.strategy == "default"].call_id.iloc[0]
d_avg = avg.xs(dflt_id, level="call_id")
d_seed = per_seed.xs(dflt_id, level="call_id")
spread = d_seed.gt_ari.unstack("seed")
print(f"default, 12-section mean ARI by full-data seed: {spread.mean().round(4).to_dict()}; "
      f"spread {spread.mean().max() - spread.mean().min():.3f}; per-section range median "
      f"{(spread.max(1) - spread.min(1)).median():.3f}, max {(spread.max(1) - spread.min(1)).max():.3f}")
rows = []
for (ts, v, mode, L), g in S.groupby(["train_seed", "variant", "mode", "loss"]):
    g = g.set_index("section")
    for metric in ("gt_ari", "gt_nmi"):
        sel_avg = pd.Series({s: avg.loc[(s, c), metric] for s, c in g.call_id.items()})
        sel_100 = pd.Series({s: per_seed.loc[(s, c, 100), metric] for s, c in g.call_id.items()})
        d = (sel_avg - d_avg[metric].reindex(sel_avg.index)).values
        m_, lo, hi = CV.boot_ci(d)
        rows.append(dict(train_seed=ts, variant=v, mode=mode, loss=L, metric=metric,
                         sel_seedavg=sel_avg.mean(), default_seedavg=d_avg[metric].mean(), diff_seedavg=m_, lo=lo, hi=hi,
                         p=CV.sign_flip_p(d), n_higher=int((d > 0).sum()),
                         diff_seed100=(sel_100 - d_seed[metric].xs(100, level="seed").reindex(sel_100.index)).mean()))
R = pd.DataFrame(rows)
R.to_csv(f"{D}/spagcn_seed_robustness_v170.csv", index=False)
with pd.option_context("display.width", 250, "display.max_rows", 200):
    print(R.round(3).to_string(index=False))
    print("\nmean over train seeds:")
    print(R.groupby(["variant", "mode", "loss", "metric"])[["diff_seedavg", "diff_seed100"]].agg(["mean", "min", "max"]).round(3).to_string())
