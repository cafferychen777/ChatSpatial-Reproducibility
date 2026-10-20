#!/usr/bin/env python
"""Fig. 5 source-data CSVs from the Sonnet-driven OSCC run 2 (small CSVs; local).

Same columns, column order and row conventions as the existing paper/source_data files (built by
chatspatial157/scripts/oscc157_postrun.py section D); the existing files are read only for their column order and,
for Fig5_spatial_maps, for the plotted spot positions of Samples 1 and 9 (tissue positions in hires pixels).
Usage: casellm_source_data_oscc.py PAPER_DIR
"""
import sys
from pathlib import Path

import pandas as pd

P = Path(sys.argv[1])
T = P / "data" / "Case2_OSCC" / "llm_sonnet" / "run2" / "tables_v2"
ST = T / "stats"
SD = P / "source_data"


def write(name, df):
    cols = list(pd.read_csv(SD / f"{name}.csv", nrows=0).columns)
    missing = [c for c in cols if c not in df.columns]
    assert not missing, (name, missing)
    df[cols].to_csv(SD / f"{name}.csv", index=False)
    print(name, len(df), "rows")


write("Fig5d_enrichment", pd.read_csv(ST / "per_sample_tc_le_enrichment.csv"))
cc = pd.read_csv(T / "cellchat_tc_le_caf_cancer_interactions.csv")  # sorted by prob, descending
write("Fig5f_cellchat", cc[(cc["source"] == "Fibroblast") & (cc["target"] == "Cancer")])
write("Fig5h_morans", pd.read_csv(T / "moranI_results_all_samples.csv"))
de = pd.read_csv(T / "deg_tc_vs_le_top500.csv")
de["_s"] = de["sample"].str[1:].astype(int)
de["_g"] = (de["group"] == "TC").astype(int)  # per sample: LE vs TC first, then TC vs LE
write("Fig5h_DE_all_genes", de.sort_values(["_s", "_g", "rank"], kind="stable"))
mk = []
for g in ("tc", "le"):
    d = pd.read_csv(ST / f"consensus_{g}_upregulated_genes.csv").rename(columns={"sample": "n_samples"})
    d["region"] = g.upper()
    d["source_category"] = f"consensus_{g}_upregulated"
    mk.append(d)
svg = pd.read_csv(ST / "svg_target_genes_summary.csv").rename(columns={"category": "region"})
svg["source_category"] = "moranI_sample1"
mk.append(svg)
write("Fig5h_marker_genes", pd.concat(mk, ignore_index=True, sort=False))
sm = pd.read_csv(SD / "Fig5_spatial_maps.csv")
parts = []
for sid, g in sm.groupby("sample", sort=False):
    spots = pd.read_csv(T / "spots" / f"{sid}.csv", index_col=0)
    props = pd.read_csv(T / "proportions" / f"{sid}.csv", index_col=0)
    g = g.copy()
    g["tc_le_region"] = spots["tc_le_region"].reindex(g["barcode"]).values
    g["fibroblast_proportion"] = props["Fibroblast"].reindex(g["barcode"]).values
    g["FN1_expression"] = spots["FN1_lognorm"].reindex(g["barcode"]).values
    parts.append(g)
write("Fig5_spatial_maps", pd.concat(parts, ignore_index=True))
