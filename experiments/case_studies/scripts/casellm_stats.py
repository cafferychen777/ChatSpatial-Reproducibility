#!/usr/bin/env python
"""Published case-study statistics applied to the tables of one LLM-driven or scripted-control run (geocellar).

OSCC: compute_case_study_stats.run_oscc_stats() (paper/scripts, unchanged) with OSCC_RUN_DIR = the run's tables.
HGSOC: hgsoc157_stats.main() (chatspatial157/scripts, unchanged) on the run's tables, follow-up patient P3.
Usage: casellm_stats.py {oscc|hgsoc} TABLE_DIR OUT_DIR
"""
import importlib.util
import os
import sys
from pathlib import Path

STUDY, T, OUT = sys.argv[1], Path(sys.argv[2]), Path(sys.argv[3])
OUT.mkdir(parents=True, exist_ok=True)
HERE = Path(__file__).resolve().parent


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


if STUDY == "oscc":
    os.environ["OSCC_RUN_DIR"], os.environ["OSCC_OUT_DIR"] = str(T), str(OUT)
    ccs = load("ccs", HERE / "compute_case_study_stats.py")
    props = ccs.load_oscc_proportions()
    enrich = ccs.compute_oscc_enrichment(props)
    merged = ccs.compute_oscc_effect_sizes(props, enrich)
    ccs.compute_oscc_consensus_ci()
    ccs.compute_oscc_sample_level_tests(enrich)
    ccs.compute_oscc_effect_size_summary(merged)
    if (T / "moranI_results_all_samples.csv").exists():
        ccs.compute_oscc_moranI_stats()
    ccs.compute_oscc_consensus_degs()
    if (T / "cellchat_tc_le_lr_pairs.csv").exists():
        ccs.summarize_oscc_cellchat()
else:
    hs = load("hs", HERE / "hgsoc157_stats.py")
    hs.main(T, OUT, "P3")
print("STATS_DONE")
