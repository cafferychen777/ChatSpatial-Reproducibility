#!/usr/bin/env python
"""Figure input tables from the Sonnet-driven case-study runs, in the layouts figure2_oscc.py and figure3_hgsoc.py
read (small CSV tables only; runs locally). Writes new directories only.

OSCC  -> paper/data/Case2_OSCC/llm_sonnet/figure_inputs/
         run/   spots/{sid}.csv, proportions/{sid}.csv, cellchat_tc_le_caf_cancer_interactions.csv,
                cellchat_tc_le_lr_pairs.csv, moranI_results_all_samples.csv          (figure2 RUN_DIR)
         case/  per_sample_tc_le_enrichment.csv, svg_target_genes_summary.csv, sample_level_tests.csv,
                consensus_tc_le_patterns.csv, ...                                    (figure2 CASE_DIR files)
         triangulation_methods.csv   panel e: CARD and RCTD proportions of the method-concordance runs
                (data/mdeconv/runs, same spots) tested with the TC/LE labels of the Sonnet run, and the FlashDeconv
                column from the Sonnet run (code of scripts/oscc_deconv_triangulation.py)
HGSOC -> paper/data/Case1_HGSOC/llm_sonnet/figure_inputs/   (figure3 DATA_DIR layout)
         spots/{pid}.csv, stats/{hgsoc_patient_summary, cnv_score_per_patient_stats,
         cliffs_delta_cnv_vs_background}.csv, cnv_cluster_markers_P3.csv, moranI_P3.csv, qc_statistics.csv
Usage: casellm_figure_inputs.py PAPER_DIR
"""
import importlib.util
import os
import shutil
import sys
from pathlib import Path

import pandas as pd

P = Path(sys.argv[1])
OSCC_RUN_NAME = os.environ.get("CASELLM_OSCC_RUN", "run1")
OS_RUN = P / "data" / "Case2_OSCC" / "llm_sonnet" / OSCC_RUN_NAME / "tables"
HG_RUN = P / "data" / "Case1_HGSOC" / "llm_sonnet" / "run1" / "tables_v2"


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def oscc():
    out = P / "data" / "Case2_OSCC" / "llm_sonnet" / ("figure_inputs" if OSCC_RUN_NAME == "run1" else f"figure_inputs_{OSCC_RUN_NAME}")
    assert not out.exists(), f"{out} exists; not overwriting"
    (out / "run").mkdir(parents=True)
    (out / "case").mkdir()
    for d in ("spots", "proportions"):
        shutil.copytree(OS_RUN / d, out / "run" / d)
    for f in ("cellchat_tc_le_caf_cancer_interactions.csv", "cellchat_tc_le_lr_pairs.csv",
              "cellchat_le_only_caf_cancer_interactions.csv", "cellchat_le_only_lr_pairs.csv",
              "moranI_results_all_samples.csv", "deg_tc_vs_le_top500.csv", "qc_statistics.csv"):
        if (OS_RUN / f).exists():
            shutil.copy(OS_RUN / f, out / "run" / f)
    for f in (OS_RUN / "stats").glob("*.csv"):
        shutil.copy(f, out / "case" / f.name)
    # panel e: CARD / RCTD proportions of the concordance runs with the Sonnet TC/LE labels
    tri = load("tri", P / "scripts" / "oscc_deconv_triangulation.py")
    relab = out / "triangulation_runs"
    relab.mkdir()
    rows = []
    for s in tri.SAMPLES:
        lab = pd.read_csv(OS_RUN / "spots" / f"{s}.csv", index_col=0)["tc_le_region"]
        for run in ("card", "rctd"):
            df = pd.read_csv(P / "data" / "mdeconv" / "runs" / f"{s}__{run}.csv", index_col=0)
            common = df.index.intersection(lab.index)
            rows.append({"sample": s, "run": run, "spots_run": len(df), "spots_sonnet": len(lab),
                         "common": len(common)})
            df = df.loc[common].drop(columns="tc_le_region", errors="ignore")
            df["tc_le_region"] = lab.loc[common].values
            df.to_csv(relab / f"{s}__{run}.csv")
    pd.DataFrame(rows).to_csv(out / "triangulation_spot_check.csv", index=False)
    tri.RUN_DIR = relab
    tri.MAIN_ENRICH = out / "case" / "per_sample_tc_le_enrichment.csv"
    t = pd.concat([tri.summarize(tri.per_sample("card"), "CARD"), tri.summarize(tri.per_sample("rctd"), "RCTD"),
                   tri.summarize(tri.main_analysis(), "FlashDeconv")], ignore_index=True)
    t.to_csv(out / "triangulation_methods.csv", index=False)
    print(t[["method", "cell_type", "le_enriched", "tc_enriched", "median_log2fc", "q"]].to_string())


def hgsoc():
    out = P / "data" / "Case1_HGSOC" / "llm_sonnet" / "figure_inputs"
    assert not out.exists(), f"{out} exists; not overwriting"
    out.mkdir(parents=True)
    shutil.copytree(HG_RUN / "spots", out / "spots")
    shutil.copytree(HG_RUN / "stats", out / "stats")
    for f in ("cnv_cluster_markers_P3.csv", "moranI_P3.csv", "qc_statistics.csv"):
        shutil.copy(HG_RUN / f, out / f)
    q = pd.read_csv(out / "qc_statistics.csv")
    if "patient" not in q and "sample" in q:
        q.rename(columns={"sample": "patient"}).to_csv(out / "qc_statistics.csv", index=False)
    print(pd.read_csv(out / "stats" / "hgsoc_patient_summary.csv").to_string())


if __name__ == "__main__":
    oscc()
    hgsoc()
