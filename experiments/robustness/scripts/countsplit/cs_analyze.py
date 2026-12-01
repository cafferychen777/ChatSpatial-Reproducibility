#!/usr/bin/env python3
"""Analyse count-splitting losses (small CSVs; runs locally).

Usage: cs_analyze.py CS_CSV CONFIG_TABLE [--post ref] [--out DIR]

Held-out losses are averaged over folds per (section, method, variant, call, post, gene set).
Every configuration is matched by call_id to its FULL-DATA ARI/NMI under schema-default
post-processing (refine_domains=True, threshold 0.5) from the benchmark table, so the
selected configuration is scored by what a user running it on the real data would get.
Statistics follow cv_rule.py: methods averaged within a section, bootstrap CI and exact
sign-flip test over sections.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

sys.path.insert(0, "$CHATSPATIAL_CODE_DIR/paper/data/expA")
import cv_rule as CV  # noqa: E402

LOSSES = ["pois_dev", "nb_dev", "mult_nll", "mse_log", "naive_pois_dev"]
KEY = ["dataset", "section", "method", "call_id"]


def full_table(path, datasets):
    c = pd.read_csv(path, dtype={"section": str})
    c = c[c.dataset.isin(datasets) & (c.status == "ok") & c.strategy.isin(["grid", "default"]) & (c.rep == "full")]
    c = c[(c.refine_domains.astype(str) == "True") & (c.refinement_threshold.astype(float) == 0.5)]
    c = c.drop_duplicates(KEY, keep="last")
    return c[KEY + ["strategy", "gt_ari", "gt_nmi", "n_domains_found"]].rename(columns={"strategy": "full_strategy"})


def load(cs_path, cfg_path, post):
    d = pd.read_csv(cs_path, dtype={"section": str, "call_id": str}, low_memory=False)
    print(f"rows {len(d)}, errors {(d.status != 'ok').sum()}")
    if (d.status != "ok").any():
        print(d[d.status != "ok"].groupby(["method", "error"]).size().head(20))
    d = d[(d.status == "ok") & (d.post == post)]
    g = d.groupby(["dataset", "section", "method", "variant", "geneset", "call_id"])
    agg = g[LOSSES + ["K", "train_ari", "train_nmi"]].mean()
    agg["n_folds"] = g.size()
    agg = agg.reset_index()
    full = full_table(cfg_path, d.dataset.unique())
    m = agg.merge(full, on=KEY, how="left")
    miss = m.gt_ari.isna().sum()
    if miss:
        print(f"WARNING: {miss} rows without full-data ARI")
    return m.dropna(subset=["gt_ari"])


def spearman_tab(m):
    rows = []
    for (ds, var, gs, meth, sec), g in m.groupby(["dataset", "variant", "geneset", "method", "section"]):
        if len(g) < 5:
            continue
        r = {"dataset": ds, "variant": var, "geneset": gs, "method": meth, "section": sec, "n": len(g)}
        for L in LOSSES:
            r[f"{L}|ari"] = spearmanr(-g[L], g.gt_ari)[0]
            r[f"{L}|nmi"] = spearmanr(-g[L], g.gt_nmi)[0]
            r[f"{L}|K"] = spearmanr(g[L], g.K)[0]
        rows.append(r)
    return pd.DataFrame(rows)


def select(m, loss, by=("dataset", "section", "method")):
    g = m.sort_values(list(by) + [loss, "call_id"])
    return g.groupby(list(by), as_index=False).first()


def compare(m, loss, label):
    """Per-method selection vs default, methods averaged within section."""
    sel = select(m, loss)
    dflt = m[m.full_strategy == "default"].set_index(["dataset", "section", "method"])
    s = sel.set_index(["dataset", "section", "method"])
    common = s.index.intersection(dflt.index)
    out = {}
    for metric in ("gt_ari", "gt_nmi"):
        a = s.loc[common, metric].groupby(level="section").mean()
        b = dflt.loc[common, metric].groupby(level="section").mean()
        orc = m.groupby(["dataset", "section", "method"])[metric].max().loc[common].groupby(level="section").mean()
        d = (a - b).values
        mean, lo, hi = CV.boot_ci(d) if len(d) > 1 else (d.mean(), np.nan, np.nan)
        p = CV.sign_flip_p(d) if len(d) <= 16 else np.nan
        out[metric] = dict(sel=a.mean(), default=b.mean(), oracle=orc.mean(), diff=mean, lo=lo, hi=hi,
                           p=p, n_higher=int((d > 0).sum()), n=len(d))
    return out, sel


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cs")
    ap.add_argument("cfg")
    ap.add_argument("--post", default="ref")
    ap.add_argument("--out", default=None)
    ap.add_argument("--methods", default="")
    ap.add_argument("--exclude-sections", default="")
    a = ap.parse_args()
    m = load(a.cs, a.cfg, a.post)
    m = m[m.geneset == "hvg"]  # locked after the pilot
    if a.methods:
        m = m[m.method.isin(a.methods.split(","))]
    if a.exclude_sections:
        m = m[~m.section.isin(a.exclude_sections.split(","))]
    print(f"methods {sorted(m.method.unique())}, sections {m.section.nunique()}")
    print(m.groupby(["dataset", "variant", "geneset", "method"]).size().unstack("method"))

    # 1. loss vs K (binned K, mean loss relative to the per-group minimum)
    print("\n== loss vs number of domains (median loss minus group minimum, by K bin)")
    mm = m.copy()
    mm["Kbin"] = pd.cut(mm.K, [0, 3, 5, 7, 9, 12, 16, 25, 1000], labels=["<=3", "4-5", "6-7", "8-9", "10-12", "13-16", "17-25", ">25"])
    for L in ["pois_dev", "nb_dev", "mult_nll", "mse_log", "naive_pois_dev"]:
        mm["rel"] = mm[L] - mm.groupby(["dataset", "section", "method", "variant", "geneset"])[L].transform("min")
        t = mm[mm.geneset == "hvg"].groupby(["variant", "Kbin"], observed=True).rel.median().unstack("Kbin")
        print(f"-- {L} (hvg)\n{t.round(5)}")
    tk = mm[mm.geneset == "hvg"].drop_duplicates(KEY).groupby("Kbin", observed=True)[["gt_ari", "gt_nmi"]].mean()
    print(f"-- full-data ARI/NMI by train-fold K bin\n{tk.round(3)}")

    # 2. within-(section, method) Spearman with full-data ARI/NMI (sign: higher -loss = better)
    sp_ = spearman_tab(m)
    cols = [c for c in sp_.columns if "|" in c]
    print("\n== within (section, method) Spearman, mean over sections")
    with pd.option_context("display.width", 250, "display.max_columns", 50):
        for var, g in sp_.groupby(["dataset", "variant", "geneset"]):
            print(f"-- {var}")
            print(g.groupby("method")[cols].mean().round(2).T.to_string())

    # 3. selection vs default
    print("\n== per-method argmin selection vs schema default (full-data scores)")
    res = []
    for (ds, var, gs), g in m.groupby(["dataset", "variant", "geneset"]):
        for L in LOSSES:
            o, sel = compare(g, L, f"{ds} {var} {gs} {L}")
            for metric, r in o.items():
                res.append(dict(dataset=ds, variant=var, geneset=gs, loss=L, metric=metric, **r))
            per = sel.groupby("method")[["gt_ari", "gt_nmi", "K"]].mean()
            if L in ("nb_dev", "pois_dev") and gs == "hvg":
                d0 = g[g.full_strategy == "default"].groupby("method")[["gt_ari", "gt_nmi", "K"]].mean()
                print(f"-- {ds} {var} {gs} {L}: per-method selected vs default\n"
                      f"{pd.concat({'sel': per, 'default': d0}, axis=1).round(3).to_string()}")
    res = pd.DataFrame(res)
    with pd.option_context("display.width", 250, "display.max_rows", 500):
        print(res.round(3).to_string(index=False))

    # 3b. granularity held at the default's: candidates with the same train-fold K as the default
    print("\n== matched-K selection (|K - K_default| <= 1 on the training fold) vs default")
    resk = []
    for (ds, var, gs), g in m.groupby(["dataset", "variant", "geneset"]):
        kd = g[g.full_strategy == "default"].groupby(["section", "method"]).K.first().rename("Kd")
        gg = g.merge(kd.reset_index(), on=["section", "method"])
        gg = gg[(gg.K - gg.Kd).abs() <= 1]
        for L in ("pois_dev", "nb_dev", "mult_nll", "mse_log"):
            o, _ = compare(gg, L, "")
            for metric, r in o.items():
                resk.append(dict(dataset=ds, variant=var, geneset=gs, loss=L, metric=metric, **r))
    with pd.option_context("display.width", 250, "display.max_rows", 500):
        print(pd.DataFrame(resk).round(3).to_string(index=False))

    # 4. cross-method selection (argmin over all methods' configurations of a section)
    print("\n== cross-method selection (one configuration per section)")
    for (ds, var, gs), g in m.groupby(["dataset", "variant", "geneset"]):
        for L in ("pois_dev", "nb_dev", "mult_nll", "mse_log"):
            sel = select(g, L, by=("dataset", "section"))
            dflt = g[g.full_strategy == "default"].groupby("section").gt_ari.mean()
            d = sel.set_index("section").gt_ari.reindex(dflt.index) - dflt
            print(f"{ds} {var} {gs} {L}: ARI {sel.gt_ari.mean():.3f} (methods picked "
                  f"{sel.method.value_counts().to_dict()}) vs mean default {dflt.mean():.3f}; "
                  f"diff {d.mean():+.3f}, higher in {(d > 0).sum()}/{len(d)}")
    # 5. leave-one-donor-out choice of (variant, loss): the rule is chosen on the other
    #    donors' sections only, then applied unchanged to the held-out donor (DLPFC only);
    #    free-K and matched-K (|K - K_default| <= 1 on the training fold) candidate sets
    dl = m[m.dataset == "dlpfc"]
    if dl.section.nunique() >= 6:
        kd = dl[dl.full_strategy == "default"].groupby(["variant", "section", "method"]).K.first().rename("Kd")
        dk = dl.merge(kd.reset_index(), on=["variant", "section", "method"])
        dk = dk[(dk.K - dk.Kd).abs() <= 1]
        dflt = dl[dl.full_strategy == "default"].drop_duplicates(["section", "method"]).set_index(["section", "method"])
        for name, cand in (("free-K", dl), ("matched-K", dk)):
            for metric in ("gt_ari", "gt_nmi"):
                fam = {}
                for var, g in cand.groupby("variant"):
                    for L in ("pois_dev", "nb_dev"):
                        fam[(var, L)] = select(g, L).set_index(["section", "method"])[metric].groupby(level="section").mean()
                F = pd.DataFrame(fam).dropna()
                ref = dflt[metric].groupby(level="section").mean().reindex(F.index)
                held = []
                for d in (1, 2, 3):
                    te = [s_ for s_, x in CV.DONORS.items() if x == d and s_ in F.index]
                    if not te:
                        continue
                    best = F.drop(index=te).mean().idxmax()
                    held.append(F.loc[te, best])
                    print(f"  [{name} {metric}] LODO donor {d}: chose {best}")
                h = pd.concat(held)
                CV.report(f"LODO-chosen count-splitting rule, {name}, {metric}", h, ref, "default")
                print("  pooled means by (variant, loss): " + ", ".join(f"{k[0]}/{k[1]} {v:.3f}" for k, v in F.mean().items()))
    if a.out:
        Path(a.out).mkdir(parents=True, exist_ok=True)
        sp_.to_csv(Path(a.out) / "spearman.csv", index=False)
        res.to_csv(Path(a.out) / "selection.csv", index=False)
        m.to_csv(Path(a.out) / "merged_losses.csv.gz", index=False)


if __name__ == "__main__":
    main()
