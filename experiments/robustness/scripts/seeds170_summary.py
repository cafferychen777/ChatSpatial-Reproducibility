#!/usr/bin/env python3
"""Seed sensitivity of the SpaGCN and BANKSY schema-default calls (1.7.0), 12 DLPFC sections.

SpaGCN: spagcn_random_seed 100 (schema default, from dlpfc170) vs 7 vs 2026.
BANKSY: ChatSpatial has no BANKSY seed (scanpy random_state 0); seeds 7 and 2026 are a
diagnostic set through seed_hook/sitecustomize.py (PCA and Leiden random_state).
Usage: seeds170_summary.py MAIN OUTCSV   (MAIN = dlpfc170). Prints per-section and mean ARI
under the default post-processing (refine 0.5) and unrefined, and the six-method DLPFC
default mean with seed-averaged SpaGCN and BANKSY.
"""
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C  # noqa: E402
import select_rule as S  # noqa: E402

MAIN, OUT = sys.argv[1], sys.argv[2]
main = S.load_stage(MAIN)
main = main[(main.dataset == "dlpfc") & (main.rep == "full") & (main.status == "ok")]
rows = []
for m, stages in (("spagcn", {"seeds170_spagcn": None}),
                  ("banksy", {"seeds170_banksy7": 7, "seeds170_banksy2026": 2026})):
    d = main[(main.method == m) & (main.strategy == "default")].assign(seed=100 if m == "spagcn" else 0)
    parts = [d]
    for st, s in stages.items():
        x = S.load_stage(st)
        x = x[x.status == "ok"].copy()
        x["seed"] = x.call_id.str.extract(r"^seed(\d+)_")[0].astype(int) if s is None else s
        parts.append(x)
    rows.append(pd.concat(parts))
df = pd.concat(rows)
df["post"] = df.refine_domains.astype(str) + "_" + df.refinement_threshold.astype(str)
df["section"] = df.section.astype(str)
df = df[df.post.isin(["True_0.5", "False_0.5"])]
tab = df.pivot_table(index=["method", "post", "section"], columns="seed", values="gt_ari")
tab.to_csv(OUT)
for (m, post), t in tab.groupby(level=[0, 1]):
    t = t.droplevel([0, 1]).dropna(axis=1, how="all")
    print(f"\n== {m} {'refined 0.5 (schema default)' if post == 'True_0.5' else 'unrefined'}")
    print(t.round(3).to_string())
    print("12-section mean per seed:", t.mean().round(4).to_dict())
    sec_range = t.max(axis=1) - t.min(axis=1)
    print(f"seed-averaged mean {t.mean(axis=1).mean():.4f}; spread of the 12-section mean across seeds "
          f"{t.mean().max() - t.mean().min():.4f} (sd {t.mean().std(ddof=1):.4f}); per-section range "
          f"median {sec_range.median():.3f}, max {sec_range.max():.3f}")
    print("n sections with all seeds:", int(t.notna().all(axis=1).sum()))
# six-method default mean over sections with seed-averaged SpaGCN and BANKSY
sc = pd.read_csv(C.ROOT / "results" / MAIN / "strategy_scores.csv", dtype={"section": str})
sc = sc[(sc.dataset == "dlpfc") & (sc.strategy == "default")].set_index(["section", "method"]).ari
avg = tab.xs("True_0.5", level="post").mean(axis=1)
sc2 = sc.copy()
for (m, s), v in avg.items():
    sc2[(s, m)] = v
print(f"\nsix-method DLPFC default mean: single seed {sc.groupby(level=0).mean().mean():.4f}; "
      f"SpaGCN/BANKSY seed-averaged {sc2.groupby(level=0).mean().mean():.4f}")
