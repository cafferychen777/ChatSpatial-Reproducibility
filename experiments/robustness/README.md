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
| `configurations_dlpfc170.csv.gz` | Every configuration on the 12 DLPFC sections under ChatSpatial 1.7.0 (32,688 rows across 12 sections x 2,724 configurations): configuration, number of domains, coherence, stability, ARI, NMI, runtime, status | Fig. 1b, Fig. 4a,b,e,f; 2,724 configurations per section |
| `configurations_platforms170.csv.gz` | Same for STARmap and MERFISH under ChatSpatial 1.7.0 | Fig. 4b,d,e |
| `configurations_noise155.csv.gz`, `noise_retention_v170.csv` | Configurations under count thinning and spot removal, and ARI retained relative to clean data | Fig. 4c; schema defaults retain 96% (30% spots removed) and 89%, 78%, 71% (counts thinned to 50%, 25%, 10%) |
| `strategy_scores_all_v170.csv` | ARI and NMI of each strategy per sample and method | Fig. 4b,d; DLPFC Visium mean ARI 0.424 (defaults) vs 0.431 (publication settings); STARmap 0.521 vs 0.470; MERFISH 0.497 vs 0.472 |
| `sensitivity_dlpfc_v170.csv`, `sensitivity_platforms_v170.csv` | Minimum, median and maximum ARI over all configurations per section and method | Fig. 4a; median section ARI ranges 0.27 (SpaGCN) to 0.53 (Leiden) |
| `platform_method_means_v170.csv` | Mean ARI per platform, strategy and method | Fig. 4d; method x platform interaction $\eta^2 = 0.472$, Kendall's $W = 0.14$ (permutation $P = 0.89$) |
| `variance_decomposition_dlpfc_v170.csv` | Hierarchical and within-method ANOVA $\eta^2$ variance decomposition across the 32,688 DLPFC configurations | Fig. 4e,f; within-method hyperparameter choice explains 75.3% of total ARI variance vs 12.5% for algorithm choice, 8.2% for section and 4.0% for method x section |
| `eval_v170.txt`, `seeds_default_v170.csv`, `seeds_summary_v170.txt` | Printed grid evaluation summary and 30-seed (`0..29`) SpaGCN default stability | Results 2.6, Methods |
| `countsplit/summary_dlpfc_all_v170.txt`, `summary_plat_v170.txt`, `summary_spagcn_seeds_v170.txt`, `summary_dlpfc_all_v170/*.csv`, `summary_plat_v170/*.csv` | Label-free negative-binomial count splitting across all six methods and 12 DLPFC sections (and STARmap / MERFISH) | Results 2.6, Methods: leave-one-donor-out evaluation at matched granularity raises mean DLPFC ARI from 0.424 to 0.456 (+0.032, 95% CI 0.016 to 0.047, $P = 0.004$) and preserves granularity on MERFISH (0.473 vs 0.371 unconstrained) |
| `selector/validation_summary.csv` | Verification of shipped `identify_spatial_domains(..., parameter_selection="count_split")` on sections 151507, 151669 and 151673 | Methods, "Label-free parameter selection via count splitting" |
