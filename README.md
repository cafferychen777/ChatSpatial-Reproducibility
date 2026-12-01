# ChatSpatial reproducibility repository

Code and result tables for the manuscript

> **ChatSpatial: Schema-Enforced Agentic Orchestration for Reproducible and Cross-Platform Spatial Transcriptomics**
>
> Chen Yang, Xianyang Zhang, Jun Chen

This repository holds, for every figure, supplementary figure, table and reported statistic of the manuscript, the
script that produced it and the compact result table it was computed from. Raw datasets are public and are not stored
here (see "Raw data"). ChatSpatial itself is developed at https://github.com/cafferychen777/ChatSpatial. The manuscript
describes release **1.7.0**, archived on Zenodo (https://doi.org/10.5281/zenodo.24726324; concept DOI
https://doi.org/10.5281/zenodo.20647930).

## Layout

```
experiments/
  schema_constraints/         Parameter counts of the 21 MCP tools of release 1.7.0 (Figure 1b)
  refusals_and_head_to_head/  12-section DLPFC head-to-head with Claude Sonnet 5.5 and Qwen3.8 27B
                              (Figure 2a-d, Supplementary Figure 2); assumption-violation probes (Figure 3f)
  round1/                     Schema ablation (Figure 2e), prompt sensitivity, cross-system and lymph-node
                              benchmarks (Supplementary Figure 1), CARD concordance, and LLM-free reproduction
  backends/                   Tool selection, determinism, description swap and execution across eight LLMs
                              (Figure 3a-e, Supplementary Table 8)
  robustness/                 Schema-derived parameter robustness, variance decomposition and label-free
                              negative-binomial count splitting (Figure 4)
  case_studies/               OSCC (Figure 5, Supplementary Figure 3a) and HGSOC (Figure 6, Supplementary
                              Figure 3b) case studies driven by Claude Sonnet 5.5 and deterministically
                              re-executed under ChatSpatial 1.7.0; deconvolution concordance (Supplementary Table 7)
figures/                      Publication figure scripts (figure1_overview.py .. figure6_hgsoc.py,
                              supp_figure1_sensitivity.py .. supp_figure3_case_studies.py, figure_style.py)
source_data/                  Source Data of every figure panel and supplementary table (56 CSV sheets; Index.csv)
supplementary_tables/         Supplementary Tables 1-9 CSV files (including Supplementary Table 8 expB CSVs)
scripts/                      Builders of the supplementary tables and Source Data workbooks
```

Each directory under `experiments/` has a README describing its scripts, run order, cluster resources and result tables.
Pre-specified evaluation rules are kept next to the code (`robustness/PREREGISTRATION.md`,
`backends/expB_rules_2026-10-08.txt`, `refusals_and_head_to_head/expBX_rules_2026-10-09.txt`,
`refusals_and_head_to_head/h2h_qwen_rules_2026-10-10.txt`,
`case_studies/deconvolution_concordance/mdeconv_rules_2026-10-09.txt`).

Generated PDFs/PNGs (`figures/*.pdf`, `figures/*.png`) and compiled Excel/ZIP bundles (`source_data.xlsx`,
`source_data.zip`, `supplementary_tables/Supplementary_Tables.xlsx`) are written by the scripts and ignored by Git;
all underlying CSV sheets (`source_data/*.csv`, `supplementary_tables/*.csv`) and `figures/figure1.svg` are tracked.

## Software versions

| Analysis | ChatSpatial |
|---|---|
| Typed interface: 21 tools, 479 parameters, 67 methods in 13 categories (Figure 1b,d; Supplementary Table 2) | 1.7.0 |
| DLPFC head-to-head (Figure 2a-d, Supplementary Figure 2): recorded Claude Sonnet 5.5 calls re-executed with 30-seed SpaGCN protocol; live Qwen3.8 27B agent rerun; `parameter_selection="count_split"` replay | 1.7.0 |
| Schema ablation execution replay (Figure 2e) and LLM-free reproduction image (`chatspatial-reproduce`) | 1.7.0 (LLM calls recorded on 1.2.10) |
| Prompt sensitivity, cross-system comparison, lymph-node benchmark, CARD concordance (Supplementary Figure 1) | 1.2.10 |
| Eight-LLM backend study (Figure 3a-e, Supplementary Table 8) | Recorded on 1.5.5; all 6,320 trials re-verified identically on 1.7.0 |
| Precondition-violation probes (Figure 3f) | 1.5.6 |
| Schema-derived parameter robustness, variance decomposition and label-free count splitting (Figure 4) | 1.7.0 |
| OSCC and HGSOC case studies (Figures 5 and 6, Supplementary Figure 3, Supplementary Tables 1 and 7) | Conversations recorded on pre-1.6.0 snapshot; all tool calls re-executed deterministically without an LLM on 1.7.0 (`random_state=42` for RCTD) |

Install a release with `pip install "chatspatial[full]==1.7.0"` (or `uv pip install`). STAgent (git `054cc64`)
and SpatialAgent (git `e51ec0f`) were run with their original configurations; the client adaptations required by the
language-model APIs are documented in `experiments/refusals_and_head_to_head/README.md`.

The figure and packaging scripts require Python 3.11+ with `numpy`, `pandas`, `scipy`, `statsmodels`, `matplotlib`,
`openpyxl` and `Pillow`, and run in under a minute on a laptop.

## Figures and tables

Paths are relative to the repository root (`E/` = `experiments/`, `CS/` = `experiments/case_studies/`).

| Manuscript item | Script | Input tables |
|---|---|---|
| Figure 1 | `figures/figure1_overview.py` (writes `figures/figure1.{svg,pdf,png}` and `source_data/Fig1*.csv`) | `E/robustness/results/configurations_dlpfc170.csv.gz`; `E/schema_constraints/constraint_surface_chatspatial_1.7.0.csv`; `supplementary_tables/Supplementary_Table_2_Integrated_Methods.csv` |
| Table 1 & Supplementary Table 9 (platform compatibility) | `scripts/build_submission_package.py` | curated platform support matrix |
| Figure 2a-d | `figures/figure2_benchmark.py` | `E/refusals_and_head_to_head/results/h2h_v159/*_audit2*`, `h2h_qwen38/*_audit2*`, `h2h_qwen38_audit2/*` |
| Figure 2e | `figures/figure2_benchmark.py` | `E/round1/results/ablation/e2e/ablation_e2e_results_audit2.csv`, `ablation/analysis/ablation_metrics_bootstrap_audit2_fixiso.csv` |
| Figure 3a-e | `figures/figure3_backends.py` | `E/backends/results/analysis/*.csv`, `E/backends/results/trial_outcomes.csv.gz` |
| Figure 3f | `figures/figure3_backends.py` | `E/refusals_and_head_to_head/results/probes_{sonnet,gemma4,qwen38}/probe_per_run.csv` |
| Figure 4a-f | `figures/figure4_robustness.py` | `E/robustness/results/*_v170.csv` |
| Figure 5a-h | `figures/figure5_oscc.py` | `CS/oscc/figure_inputs/`; GEO GSE208253 H&E images and spot positions (`OSCC_GEO_DIR`) |
| Figure 6a-f | `figures/figure6_hgsoc.py` | `CS/hgsoc/figure_inputs/` |
| Supplementary Figure 1a-d | `figures/supp_figure1_sensitivity.py` | `E/round1/results/{sensitivity,ablation,cross_system,e2e_benchmark}/` |
| Supplementary Figure 2a,b | `figures/supp_figure2_qwen.py` | `E/refusals_and_head_to_head/results/h2h_qwen38_audit2/`, `h2h_qwen38/`, `h2h_v159/` |
| Supplementary Figure 3a,b | `figures/supp_figure3_case_studies.py` | `CS/oscc/figure_inputs/triangulation_methods.csv`; `CS/hgsoc/run1/cnv_cluster_tumor_and_spatial.csv` |
| Supplementary Tables 1-4 | `scripts/build_supplementary_tables.py` | `CS/oscc/figure_inputs/case/` and curated tables |
| Supplementary Tables 5, 6, 9 & Source Data bundle | `scripts/build_submission_package.py` | `source_data/*.csv`, `supplementary_tables/*.csv` |
| Supplementary Table 7 | `CS/scripts/oscc_deconv_triangulation.py` | `CS/oscc/figure_inputs/triangulation_runs/`, `CS/oscc/figure_inputs/case/` |
| Supplementary Table 8 | `scripts/build_expB_supplementary_tables.py` | `E/backends/results/analysis/` |

## Rerunning figures and submission tables

From the repository root:

```bash
python experiments/case_studies/scripts/oscc_deconv_triangulation.py
python scripts/build_supplementary_tables.py
python figures/figure1_overview.py
python figures/figure2_benchmark.py
python figures/figure3_backends.py
python figures/figure4_robustness.py
OSCC_GEO_DIR=/path/to/GSE208253 python figures/figure5_oscc.py
python figures/figure6_hgsoc.py
python figures/supp_figure1_sensitivity.py
python figures/supp_figure2_qwen.py
python figures/supp_figure3_case_studies.py
python scripts/build_submission_package.py
```

`figures/figure5_oscc.py` reads `{GSM}_{sample}_tissue_hires_image.png`, `_tissue_positions_list.csv` and
`_scalefactors_json.json` of GEO GSE208253 from `OSCC_GEO_DIR` (default `raw_data/GSE208253`).

## LLM-free container reproduction

The reproduction image of ChatSpatial **1.7.0** provides a single command, `chatspatial-reproduce`, that downloads the
input archive (https://github.com/cafferychen777/ChatSpatial/releases/tag/repro-inputs-2026-10-08), re-executes 30
recorded spatial-domain calls across three DLPFC sections and 160 recorded calls of the OSCC CARD concordance study
without calling any LLM, and verifies exact numerical agreement against committed reference values (Supplementary
Note 2):

```bash
docker pull cafferyyang777/chatspatial@sha256:321e8c92fbfbb03866498f9766225a9d52aeca88b4c481e0fdcf81392a79fa7c
docker run --rm -v "$PWD/out:/outputs" cafferyyang777/chatspatial@sha256:321e8c92fbfbb03866498f9766225a9d52aeca88b4c481e0fdcf81392a79fa7c chatspatial-reproduce
```

The main multi-architecture ChatSpatial 1.7.0 runtime image (without the R/CARD reproduction layer) is
`cafferyyang777/chatspatial@sha256:059d016770807da4c2004671404ec2e991ad0a0b97dffddf6f00890032703a29`, mirrored at
`ghcr.io/cafferychen777/chatspatial` with the identical digest.

## Raw data

All datasets are publicly available:

| Dataset | Source | Used in |
|---|---|---|
| OSCC Visium, 12 sections | GEO GSE208253 (Arora et al. 2023) | Case study (Figure 5), schema ablation, CARD concordance, backend study, deconvolution concordance |
| HNSCC single-cell reference | GEO GSE103322 (Puram et al. 2017) | OSCC deconvolution |
| HGSOC Visium, 8 sections, and single-cell reference | GEO GSE211956 (Denisenko et al. 2024) | Case study (Figure 6) |
| DLPFC Visium, 12 sections | spatialLIBD (Maynard et al. 2021), `spatialLIBD::fetch_data("sce")` | Head-to-head, parameter robustness, count splitting, backend study, reproduction |
| STARmap mouse visual cortex, section 20180505_BY3_1kgenes | Wang et al. 2018 | Parameter robustness and count splitting |
| MERFISH, Allen Brain Cell Atlas C57BL6J-638850, section 47 | Yao et al. 2023 | Parameter robustness and count splitting |
| Human lymph node Visium | 10x Genomics public datasets | Lymph-node benchmark (Supplementary Figure 1c,d) |
| MERFISH mouse hypothalamus slice; pancreas endocrinogenesis | squidpy and scVelo example datasets | Backend study (spatially variable genes; trajectory) |

## License

The code in this repository is released under the MIT license, as is ChatSpatial.
