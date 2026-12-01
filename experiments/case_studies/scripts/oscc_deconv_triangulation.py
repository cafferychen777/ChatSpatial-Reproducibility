#!/usr/bin/env python
"""OSCC TC/LE enrichment under CARD, RCTD and FlashDeconv (Fig. 5e, Supplementary Table 7).

Each method is used with the reference input it requires:
  CARD, RCTD    integer reference (TPM/10 rounded); per-spot proportions of the concordance runs
                (deconvolution_concordance/) with the TC/LE labels of the language-model-driven run, in
                oscc/figure_inputs/triangulation_runs/ (written by casellm_figure_inputs.py)
  FlashDeconv   the main analysis of Fig. 5 (reference on its deposited log2(TPM/10+1) scale),
                per-sample tests in oscc/figure_inputs/case/per_sample_tc_le_enrichment.csv
All three columns use the same statistics (mdeconv_rules_2026-10-09.txt, section 3): per sample, two-sided
Mann-Whitney U of LE vs TC spot proportions, BH-FDR over all sample x cell-type tests of the method,
enriched if q < 0.05 and |log2FC| > 0.25; per cell type, two-sided Wilcoxon signed-rank on the nonzero
per-sample log2FC over the 11 samples with LE spots, BH-FDR across cell types within the method.

Writes (new files only):
  oscc/figure_inputs/triangulation_methods.csv     long format, one row per method x cell type (Fig. 5e)
  supplementary_tables/Supplementary_Table_7_Deconvolution_Method_Concordance.csv  Supplementary Table 7
"""
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.stats.multitest import multipletests

CASE_DIR = Path(__file__).resolve().parents[1]  # experiments/case_studies
REPO_DIR = CASE_DIR.parents[1]
OSCC_DIR = CASE_DIR / "oscc" / "figure_inputs"
RUN_DIR = OSCC_DIR / "triangulation_runs"
MAIN_ENRICH = OSCC_DIR / "case" / "per_sample_tc_le_enrichment.csv"
MAIN_TESTS = OSCC_DIR / "case" / "sample_level_tests.csv"
MAIN_CONSENSUS = OSCC_DIR / "case" / "consensus_tc_le_patterns.csv"
OUT_LONG = OSCC_DIR / "triangulation_methods.csv"
OUT_TABLE = REPO_DIR / "supplementary_tables" / "Supplementary_Table_7_Deconvolution_Method_Concordance.csv"

SAMPLES = [f"s{i}" for i in range(1, 13)]
METHODS = ["CARD", "RCTD", "FlashDeconv"]
PSEUDO = 1e-6
# Reference labels -> names used in the manuscript tables
DISPLAY = {"Cancer": "Cancer", "Endothelial": "Endothelial", "Macrophage": "Macrophage",
           "Fibroblast": "Fibroblast", "-Fibroblast": "CAF (Myofibroblast)", "myocyte": "Myocyte",
           "B cell": "B cell", "Mast": "Mast cell", "Dendritic": "Dendritic", "T cell": "T cell"}


def per_sample(run: str) -> pd.DataFrame:
    """Within-sample LE vs TC tests of one integer-reference run (as in mdeconv_analyze.py)."""
    rows = []
    for s in SAMPLES:
        df = pd.read_csv(RUN_DIR / f"{s}__{run}.csv", index_col=0)
        reg = df["tc_le_region"].astype(str).values
        props = df.drop(columns="tc_le_region")
        for ct in props.columns:
            tc, le = props.loc[reg == "TC", ct].values, props.loc[reg == "LE", ct].values
            if len(le) == 0 or len(tc) == 0:
                rows.append(dict(sample=s, cell_type=ct, log2fc=np.nan, pvalue=np.nan))
                continue
            p = np.nan if (le.sum() == 0 and tc.sum() == 0) else \
                stats.mannwhitneyu(le, tc, alternative="two-sided").pvalue
            rows.append(dict(sample=s, cell_type=ct, pvalue=p,
                             log2fc=np.log2((le.mean() + PSEUDO) / (tc.mean() + PSEUDO))))
    d = pd.DataFrame(rows)
    v = d["pvalue"].notna()
    d["q"] = np.nan
    d.loc[v, "q"] = multipletests(d.loc[v, "pvalue"], method="fdr_bh")[1]
    return d


def main_analysis() -> pd.DataFrame:
    """Per-sample tests of the main FlashDeconv analysis (the table behind Fig. 5d)."""
    d = pd.read_csv(MAIN_ENRICH)
    return d.rename(columns={"pvalue_fdr": "q"})[["sample", "cell_type", "log2fc", "pvalue", "q"]]


def summarize(d: pd.DataFrame, method: str) -> pd.DataFrame:
    sig = (d["q"] < 0.05) & (d["log2fc"].abs() > 0.25)
    d = d.assign(le=sig & (d["log2fc"] > 0), tc=sig & (d["log2fc"] < 0))
    rows = []
    for ct, g in d.groupby("cell_type"):
        x = g["log2fc"].dropna().to_numpy(float)  # samples with LE spots (Sample 6 has none)
        nz = x[x != 0]
        p = stats.wilcoxon(nz, alternative="two-sided").pvalue if len(nz) >= 3 else np.nan
        rows.append(dict(method=method, cell_type=ct, cell_type_display=DISPLAY[ct], estimated=True,
                         samples=g["sample"].nunique(), le_enriched=int(g["le"].sum()),
                         tc_enriched=int(g["tc"].sum()), n_tested=len(x), n_nonzero=len(nz),
                         n_pos=int((nz > 0).sum()), n_neg=int((nz < 0).sum()),
                         median_log2fc=float(np.median(x)), wilcoxon_p=p))
    t = pd.DataFrame(rows)
    v = t["wilcoxon_p"].notna()
    t["q"] = np.nan
    t.loc[v, "q"] = multipletests(t.loc[v, "wilcoxon_p"], method="fdr_bh")[1]
    # Reference types a method does not estimate (RCTD: fewer than 25 reference cells)
    for ct in sorted(set(DISPLAY) - set(t["cell_type"])):
        t.loc[len(t)] = dict(method=method, cell_type=ct, cell_type_display=DISPLAY[ct], estimated=False,
                             samples=12)
    int_cols = ["samples", "le_enriched", "tc_enriched", "n_tested", "n_nonzero", "n_pos", "n_neg"]
    return t.astype({c: "Int64" for c in int_cols})


def check_main(t: pd.DataFrame) -> None:
    """The FlashDeconv column must reproduce Fig. 5e and Supplementary Table 1."""
    ref = pd.read_csv(MAIN_TESTS).set_index("cell_type")
    f = t[t["method"] == "FlashDeconv"].set_index("cell_type")
    assert np.allclose(f.loc[ref.index, "q"], ref["wilcoxon_p_fdr"]), "q differs from sample_level_tests.csv"
    assert np.allclose(f.loc[ref.index, "median_log2fc"], ref["median_log2fc"], atol=1e-4)
    cons = pd.read_csv(MAIN_CONSENSUS, index_col=0)
    assert (f.loc[cons.index, "le_enriched"].values == cons["le_enriched_count"].values).all()
    assert (f.loc[cons.index, "tc_enriched"].values == cons["tc_enriched_count"].values).all()
    print("FlashDeconv column matches Fig. 5e counts and Supplementary Table 1 tests.")


def main() -> None:
    t = pd.concat([summarize(per_sample("card"), "CARD"), summarize(per_sample("rctd"), "RCTD"),
                   summarize(main_analysis(), "FlashDeconv")], ignore_index=True)
    check_main(t)
    OUT_LONG.parent.mkdir(parents=True, exist_ok=True)
    OUT_TABLE.parent.mkdir(parents=True, exist_ok=True)
    t.to_csv(OUT_LONG, index=False)

    order = ["Cancer", "Endothelial", "Macrophage", "Fibroblast", "-Fibroblast", "myocyte",
             "B cell", "Mast", "Dendritic", "T cell"]
    wide = {}
    for ct in order:
        row = {}
        for m in METHODS:
            r = t[(t["method"] == m) & (t["cell_type"] == ct)].iloc[0]
            if r["estimated"]:
                row[f"{m} LE/TC-enriched samples (of 12)"] = f"{r.le_enriched}/{r.tc_enriched}"
                row[f"{m} median log2FC"] = round(r.median_log2fc, 2)
                row[f"{m} patient-level q (BH)"] = round(r.q, 3)
            else:
                row[f"{m} LE/TC-enriched samples (of 12)"] = "not estimated"
                row[f"{m} median log2FC"] = ""
                row[f"{m} patient-level q (BH)"] = ""
        wide[DISPLAY[ct]] = row
    w = pd.DataFrame(wide).T
    w.index.name = "Cell Type"
    w.to_csv(OUT_TABLE)
    with pd.option_context("display.width", 250):
        print(w.to_string())


if __name__ == "__main__":
    main()
