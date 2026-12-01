# Experiment A: schema-derived parameter robustness and label-free count splitting

Manuscript: Results section 2.6 "Schema-derived parameter spaces make robustness analysis systematic", Methods
"Schema-derived parameter robustness" and "Label-free parameter selection via count splitting", Figure 4
(`figures/figure4_robustness.py`).

The manuscript evaluates four parameter-selection regimes across the enumerable parameter grid defined by the typed
schema of `identify_spatial_domains`:
1. **Schema defaults** (`default`)
2. **Publication settings** (`expert` in the tables and scripts)
3. **Best configuration** chosen with reference annotations (`oracle` in the tables and scripts; upper bound)
4. **Label-free count splitting** (`parameter_selection="count_split"`, shipped in ChatSpatial 1.7.0)

The grid rules, outcomes and statistics were fixed before any ground-truth evaluation (`PREREGISTRATION.md`), and all
configurations were re-evaluated under ChatSpatial 1.7.0 (`spagcn-modern 1.4.1`, `stagate-modern`, `graphst-modern`,
`pybanksy`, `scanpy`).

## Data

- DLPFC: all 12 Visium sections of spatialLIBD (Maynard et al. 2021), built by `scripts/dlpfc_prepare_data.py`
  from the SingleCellExperiment that `spatialLIBD::fetch_data("sce")` downloads.
- STARmap mouse visual cortex, section `20180505_BY3_1kgenes` (figshare file 40038688), and section 47 of the Allen
  Brain Cell Atlas MERFISH dataset `C57BL6J-638850`, staged by `scripts/stage_external.py`.

## Scripts (`scripts/`)

| Script | Role |
|---|---|
| `grid.py` | Reads the typed parameter model of `identify_spatial_domains` and generates the grid of each method (rules R1 to R7; 2,724 configurations per DLPFC section). |
| `common.py` | Datasets, data degradation (count thinning, spot removal), preprocessing, tool call, post-processing variants and metrics. |
| `make_tasks.py`, `run_task.py` | Task generation and per-configuration execution. |
| `select_rule.py`, `evaluate.py`, `pooled.py` | Strategy evaluation, cluster-bootstrap CIs, noise retention and Kendall's $W$ with permutation $P$. |
| `export170.py`, `combine170.py`, `seeds170_summary.py`, `final_eval170.sh`, `launch170.sh` | Export ChatSpatial 1.7.0 tables for Figure 4 (including hierarchical and within-method $\eta^2$ variance decomposition and 30-seed SpaGCN default stability). |
| `countsplit/cs_common.py`, `cs_run.py`, `cs_analyze.py`, `cs_seed_analysis.py`, `validate_selector.py` | Negative-binomial count-splitting parameter selection across the Experiment A grid (`epsilon = 0.7`, top 2,000 HVGs fitted on the training split, held-out negative-binomial deviance) and verification of the shipped `parameter_selection="count_split"` implementation. |

## Results (`results/`)

| File | Content | Manuscript |
|---|---|---|
| `configurations_dlpfc170.csv.gz` | Every configuration on the 12 DLPFC sections under ChatSpatial 1.7.0: configuration, number of domains, coherence, stability, ARI, NMI, runtime, status | Fig. 1b, Fig. 4a,b,e,f; 2,724 configurations per section |
| `configurations_platforms170.csv.gz` | Same for STARmap and MERFISH under ChatSpatial 1.7.0 | Fig. 4b,d |
| `configurations_noise155.csv.gz`, `noise_retention_v170.csv` | Configurations under count thinning and spot removal, and ARI retained relative to clean data | Fig. 4c; schema defaults retain 95% (30% spots removed) and 85%, 74%, 68% (counts thinned to 50%, 25%, 10%) |
| `strategy_scores_all_v170.csv` | ARI and NMI of each strategy per sample and method | Fig. 4b,d; mean ARI 0.422 (defaults, 95% CI 0.391 to 0.453), 0.435 (publication settings, 0.399 to 0.468) and 0.556 (best configuration, 0.525 to 0.587) |
| `sensitivity_dlpfc_v170.csv`, `sensitivity_platforms_v170.csv` | Minimum, median and maximum ARI over all configurations per section and method | Fig. 4a; median section ARI ranges 0.25 (GraphST) to 0.52 (Louvain) |
| `platform_method_means_v170.csv` | Mean ARI per platform, strategy and method | Fig. 4d; Kendall's $W = 0.25$ (permutation $P = 0.65$) |
| `variance_decomposition_dlpfc_v170.csv` | Hierarchical and within-method ANOVA $\eta^2$ variance decomposition | Fig. 4e,f; method + configuration explain 76% of variance vs 14% for tissue section |
| `eval_v170.txt`, `seeds_default_v170.csv`, `seeds_summary_v170.txt` | Full printed summary and 30-seed (`0..29`) SpaGCN default stability (`0.422` vs `0.420` single-seed, mean within-section SD `0.036`) | Results 2.6, Methods |
| `countsplit/summary_dlpfc_all_v170.txt`, `summary_plat_v170.txt`, `summary_spagcn_seeds_v170.txt`, `summary_dlpfc_all_v170/*.csv`, `summary_plat_v170/*.csv` | Label-free negative-binomial count splitting across all six methods and 12 DLPFC sections (and STARmap / MERFISH) | Results 2.6, Methods: mean ARI 0.464 vs 0.422 defaults (+0.042, 95% CI +0.025 to +0.059) and +0.029 over publication settings (+0.009 to +0.049) |
| `selector/validation_summary.csv` | Verification of shipped `identify_spatial_domains(..., parameter_selection="count_split")` on sections 151507, 151669 and 151673 | Methods, "Label-free parameter selection via count splitting" |
