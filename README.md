# ChatSpatial reproducibility repository

Code and result tables for the manuscript

> **ChatSpatial: Schema-Enforced Agentic Orchestration for Reproducible and Cross-Platform Spatial Transcriptomics**
>
> Chen Yang, Xianyang Zhang, Jun Chen

This repository holds, for every figure, table and number of the manuscript, the script that produced it and the
small result table it was computed from. Raw data are public and are not stored here (see "Raw data").
ChatSpatial itself is developed at https://github.com/cafferychen777/ChatSpatial. The manuscript describes release
1.6.0, archived on Zenodo (https://doi.org/10.5281/zenodo.23508970).

## Layout

```
experiments/
  schema_constraints/         Parameter counts of the 20 tools of release 1.6.0 (Figure 1b)
  refusals_and_head_to_head/  12-section DLPFC head-to-head (Figure 2a,b); assumption-violation probes (Figure 3c)
  round1/                     Schema ablation, prompt sensitivity, cross-system and lymph-node benchmarks (Figure 2c-f,
                              Supplementary Figure 1), CARD concordance, and the LLM-free reproduction (round1/reproduction/)
  backends/                   Tool selection and execution across eight LLM backends (Figure 3a,b,d-f, Supplementary Table 8)
  robustness/                 Schema-derived parameter robustness (Figure 4)
  case_studies/               OSCC (Figure 5) and HGSOC (Figure 6) case studies run by Claude Sonnet 5.5 through
                              ChatSpatial, with the requests, transcripts and tool-call records; deconvolution
                              concordance (Supplementary Table 7); superseded/ holds the earlier scripted runs
figures/                      Figure scripts, including make_figure1.py, which writes the Figure 1 schematic (figure1.svg)
source_data/                  Source Data of every figure panel and table (one CSV per sheet; Index.csv lists them)
supplementary_tables/         Supplementary Tables 1-7 and the CSV files of Supplementary Table 8
scripts/                      Builders of the supplementary tables and of the Source Data workbook
```

Each directory under `experiments/` has a README with its scripts, run order, cluster resources and result tables.
Rules that were fixed before the runs are kept next to the code (`robustness/PREREGISTRATION.md`,
`backends/expB_rules_2026-10-08.txt`, `refusals_and_head_to_head/expBX_rules_2026-10-09.txt`,
`refusals_and_head_to_head/h2h_qwen_rules_2026-10-10.txt`,
`case_studies/deconvolution_concordance/mdeconv_rules_2026-10-09.txt`).

The figure files (`figures/*.pdf`, `figures/*.png`), the Source Data workbook (`source_data.xlsx`, `source_data.zip`)
and `supplementary_tables/Supplementary_Tables.xlsx` are written by the scripts and are not tracked.

## Software versions

| Analysis | ChatSpatial |
|---|---|
| Typed interface: parameter counts and method catalog (Figure 1b,d; Supplementary Table 2) | 1.6.0 |
| Schema ablation, prompt sensitivity, cross-system comparison, lymph-node benchmark, CARD concordance (round 1) | 1.2.10 |
| Backend study (Figure 3a,b,d-f); deconvolution method concordance (Supplementary Table 7, CARD and RCTD runs) | 1.5.5 |
| Assumption-violation probes (Figure 3c) | 1.5.6 |
| Parameter robustness (Figure 4) | 1.5.5 environment; units that use the Gaussian-mixture substitute for mclust re-run with the 1.5.9 code (see `experiments/robustness/README.md`) |
| DLPFC head-to-head (Figure 2a,b) | 1.5.9 |
| OSCC and HGSOC case studies run by Claude Sonnet 5.5 (Figures 5 and 6) | The working tree that became 1.6.0: snapshots of commit 9180e2d with uncommitted changes, recorded as `git diff` in `experiments/case_studies/oscc/run2/` and `hgsoc/run1/`, run in the 1.5.7 environment. The changes were released in 1.6.0; the remaining differences are listed in `experiments/case_studies/README.md` |
| LLM-free reproduction image | 1.6.0 |

Install a release with `pip install "chatspatial[full]==<version>"` (or `uv pip install`). STAgent (git 054cc64)
and SpatialAgent (git e51ec0f) were run with their original configuration; the client changes needed for the
language model are listed in `experiments/refusals_and_head_to_head/README.md`.

The figure and statistics scripts need only Python 3.11 or later with numpy, pandas, scipy, statsmodels,
matplotlib and Pillow. They read the tables in this repository and run in seconds on a laptop. The experiments
themselves ran on Slurm clusters; their scripts read the cluster work directory from the environment variable
`CHATSPATIAL_WORK_DIR`. API keys are read from `ANTHROPIC_API_KEY`, `OPENAI_API_KEY` (endpoint `OPENAI_BASE_URL`,
default `https://api.openai.com/v1`) and `GEMINI_API_KEY`; the case-study client reads the Anthropic key from
`~/.config/chatspatial/anthropic_key`.

## Figures and tables

Paths are relative to the repository root. `E/` stands for `experiments/` and `CS/` for `experiments/case_studies/`.
The figure scripts keep the file names of earlier drafts: `figures/figure4.py` draws Figure 2 and Supplementary Figure 1,
`figureB_backends.py` Figure 3, `figureA_robustness.py` Figure 4, `figure2_oscc.py` Figure 5 and `figure3_hgsoc.py` Figure 6.

| Manuscript item | Script | Input tables |
|---|---|---|
| Figure 1 | `figures/make_figure1.py` (writes `figures/figure1.svg`); panel b and d source data from `scripts/build_submission_package.py` | `E/robustness/results/configurations_dlpfc155.csv.gz` (b, configurations per method); `E/schema_constraints/constraint_surface_chatspatial_1.6.0.csv` (b, 469 parameters); `supplementary_tables/Supplementary_Table_2_Integrated_Methods.csv` (d) |
| Table 1 (platform compatibility) | `scripts/build_submission_package.py` (writes `source_data/Table1_platform.csv`) | curated content in the script |
| Figure 2a,b | `figures/figure4.py`; `E/refusals_and_head_to_head/scripts/expBX_analysis.py` | `E/refusals_and_head_to_head/results/h2h_v159/h2h_per_run.csv`, `h2h_cross_rep.csv`, `h2h_summary.json` |
| Figure 2c | `figures/figure4.py`; `E/round1/scripts/ablation_e2e.py`, `ablation_analysis.py` | `E/round1/results/ablation/e2e/ablation_e2e_results.csv` (execution success); `ablation/analysis/ablation_metrics_bootstrap.csv` (concordance) |
| Figure 2d (top); Supplementary Figure 1a | `figures/figure4.py`; `E/round1/scripts/prompt_sensitivity.py`, `prompt_sensitivity_analysis.py` | `E/round1/results/sensitivity/prompt_sensitivity_raw.jsonl`, `prompt_sensitivity_results.csv`; `E/round1/results/ablation/invocation/ablation_invocation_raw.jsonl` (within-paraphrase consistency) |
| Figure 2d (bottom); Supplementary Figure 1b | `figures/figure4.py`; `E/round1/scripts/cross_system_comparison.py`, `cross_system_analysis.py` | `E/round1/results/cross_system/analysis/cross_system_metrics.csv` |
| Figure 2e,f | `figures/figure4.py`; `E/round1/scripts/e2e_benchmark.py`, `e2e_benchmark_analysis.py`, `e2e_pairwise_concordance.py` | `E/round1/results/e2e_benchmark/e2e_benchmark_raw.jsonl`, `e2e_benchmark_results.csv`, `e2e_pairwise_concordance.csv` |
| Figure 3a,b,d-f | `figures/figureB_backends.py`; `E/backends/scripts/expB_analysis.py` | `E/backends/results/analysis/*.csv`, `expB_summary.txt`; `E/backends/results/trial_outcomes.csv.gz` |
| Figure 3c | `figures/figureB_backends.py`; `E/refusals_and_head_to_head/scripts/expBX_analysis.py` (probe analysis) | `E/refusals_and_head_to_head/results/probes_{sonnet,gemma4,qwen38}/probe_per_run.csv` |
| Figure 4a-d | `figures/figureA_robustness.py`; tables from `E/robustness/scripts/export_figA.py`; numbers from `E/robustness/scripts/evaluate.py` and `pooled.py` | `E/robustness/results/strategy_scores_all.csv`, `sensitivity_dlpfc.csv`, `noise_retention.csv`, `platform_method_means.csv`; per-configuration tables `configurations_*.csv.gz`; `evaluation_summary.txt` |
| Figure 5a-c,g | `figures/figure2_oscc.py` | `CS/oscc/figure_inputs/run/spots/`, `proportions/s9.csv`; H&E images and spot positions from GEO GSE208253 (`OSCC_GEO_DIR`) |
| Figure 5d | `figures/figure2_oscc.py`; statistics `CS/scripts/compute_case_study_stats.py` | `CS/oscc/figure_inputs/case/per_sample_tc_le_enrichment.csv` |
| Figure 5e | `figures/figure2_oscc.py`; `CS/scripts/casellm_figure_inputs.py`, `oscc_deconv_triangulation.py` | `CS/oscc/figure_inputs/triangulation_methods.csv` (from `triangulation_runs/` and `case/per_sample_tc_le_enrichment.csv`) |
| Figure 5f | `figures/figure2_oscc.py` | `CS/oscc/figure_inputs/run/cellchat_tc_le_caf_cancer_interactions.csv` |
| Figure 5h | `figures/figure2_oscc.py`; `CS/scripts/compute_case_study_stats.py` | `CS/oscc/figure_inputs/case/svg_target_genes_summary.csv`; `CS/oscc/figure_inputs/run/moranI_results_all_samples.csv.gz` |
| Figure 6a-d | `figures/figure3_hgsoc.py`; statistics `CS/scripts/hgsoc157_stats.py` | `CS/hgsoc/figure_inputs/spots/`, `qc_statistics.csv`; `CS/hgsoc/figure_inputs/stats/hgsoc_patient_summary.csv`, `cnv_score_per_patient_stats.csv` |
| Figure 6e,f | `figures/figure3_hgsoc.py`; `CS/scripts/hgsoc157_stats.py` | `CS/hgsoc/figure_inputs/moranI_P3.csv`, `cnv_cluster_markers_P3.csv`; `stats/cliffs_delta_cnv_vs_background.csv`, `celltype_marker_moran_ranks.csv` |
| Supplementary Figure 1 | `figures/figure4.py` (writes `figures/supp_fig_prompt_consistency.pdf`) | as Figure 2d |
| Supplementary Note 3 (case-study requests and transcripts) | `CS/scripts/casellm_sonnet.py` | `CS/oscc/requests_oscc.json`, `CS/hgsoc/requests_hgsoc.json`; `CS/oscc/run2/transcript.jsonl`, `CS/hgsoc/run1/transcript.jsonl` and the `tool_calls.jsonl` next to them |
| Supplementary Table 1 | `scripts/build_supplementary_tables.py` | `CS/oscc/figure_inputs/case/sample_level_tests.csv`, `effect_size_summary.csv` |
| Supplementary Tables 2, 3, 4 | `scripts/build_supplementary_tables.py` | curated content in the script (method inventory of release 1.6.0; 31 test scenarios; comparison of agents) |
| Supplementary Tables 5, 6 | `scripts/build_submission_package.py` | curated content in the script; cases 2-4 of Table 6 are observed in `E/round1/results/ablation/e2e/ablation_e2e_raw.jsonl` |
| Supplementary Table 7 | `CS/scripts/oscc_deconv_triangulation.py` | `CS/oscc/figure_inputs/triangulation_runs/` (CARD and RCTD runs of `CS/deconvolution_concordance/` with the TC/LE labels of the OSCC run), `CS/oscc/figure_inputs/case/` |
| Supplementary Table 8 | `scripts/build_expB_supplementary_tables.py`; `E/backends/scripts/expB_analysis.py` | `E/backends/results/analysis/` |
| Source Data | `scripts/build_submission_package.py` (Figure 5 sheets: `CS/scripts/casellm_source_data_oscc.py`; Figure 2d-f, 3, 4, 5e and 6 sheets: the figure scripts) | `source_data/` |

Numbers given only in the text come from the same tables:

| Result | Where |
|---|---|
| Typed interface: 20 tools, 469 parameters, 389 constrained (82.9%), 80 free text; 67 methods in 13 categories | `E/schema_constraints/constraint_surface_chatspatial_1.6.0.csv` (see `E/schema_constraints/README.md`); method list in `supplementary_tables/Supplementary_Table_2_Integrated_Methods.csv` |
| Schema ablation, prompt sensitivity, cross-system comparison, lymph-node benchmark, CARD concordance (160 calls, Pearson r = 1.000) | `E/round1/README.md` |
| Eight backends: 1,280 of 1,280 correct tools under full schemas, 5 silent failures in 3,840 trials, description ablation, method choice | `E/backends/results/analysis/expB_summary.txt`, `rates_by_backend_condition.csv`, `bbias_method_counts.csv`, `trial_outcomes.csv.gz` |
| Assumption-violation probes (ChatSpatial 0, 3 and 1 of 40 runs with a silent failure; SpatialAgent 0, 21 and 3; STAgent 0, 1 and 2, for Claude Sonnet 5.5, Gemma 4 12B and Qwen3.8 27B) | `E/refusals_and_head_to_head/results/probes_{sonnet,gemma4,qwen38}/probe_summary.json`, `probe_per_run.csv`; judge and audit records in `results/judge/` |
| DLPFC head-to-head (mean ARI 0.461, 0.445, 0.404, 0.378; cross-replicate ARI 0.776, 0.538, 0.625, 0.990) | `E/refusals_and_head_to_head/results/h2h_v159/h2h_summary.json` |
| DLPFC head-to-head with Qwen3.8 27B (runs with labels 120, 58, 98 of 120; mean ARI with no labels counted as 0: 0.312, 0.106, 0.215; cross-replicate ARI 0.550, 0.264, 0.361; single call 0.375) | `E/refusals_and_head_to_head/results/h2h_qwen38/h2h_summary.json` |
| Parameter robustness (2,724 configurations per section; defaults 0.420, publication settings 0.434; retention 95%, 86%, 74%, 68%; Kendall's W 0.29) | `E/robustness/results/evaluation_summary.txt` |
| OSCC and HGSOC numbers (tool calls and run times, domains, consensus genes, enrichment counts, CellChat interactions, Moran's I ranks, tumor burden, CNV clusters and their spatial contiguity) | `E/case_studies/README.md` |

## Rerunning

Figures (from the `figures/` directory; written to `figures/`, and the source data of Figure 2a-b and 2d-f,
Supplementary Figure 1, Figures 3 and 4, Figure 5e and Figure 6 to `E/refusals_and_head_to_head/results/h2h_v159/`
and `source_data/`):

```
cd figures
python make_figure1.py
python figureA_robustness.py
python figureB_backends.py
python figure3_hgsoc.py
python figure4.py
OSCC_GEO_DIR=/path/to/GSE208253 python figure2_oscc.py
```

`figure2_oscc.py` needs the GEO files `{GSM}_{sample}_tissue_hires_image.png`, `_tissue_positions_list.csv` and
`_scalefactors_json.json` of GSE208253 for the H&E backgrounds.

Statistics from the committed tables: `python experiments/robustness/scripts/evaluate.py dlpfc155 noise155 platforms155`,
and the commands in `experiments/case_studies/README.md` and each other experiment README.

The experiments themselves need the raw data, a Slurm cluster and, for the LLM experiments, API access or a GPU for
the open-weight models. Each experiment README gives the order of the scripts.

LLM-free reproduction: the reproduction image of release 1.6.0 provides one command, `chatspatial-reproduce`, that
downloads the input archive (https://github.com/cafferychen777/ChatSpatial/releases/tag/repro-inputs-2026-10-08),
re-executes 30 recorded spatial-domain calls on three DLPFC sections and the 160 recorded calls of the CARD
concordance without any LLM, and reports the deviation of each value from its recorded reference. The digests are
those of Supplementary Note 2:

```
docker pull cafferyyang777/chatspatial@sha256:20ea6004f865ff897076af470a04874eefd1e65103f5c4fe9a50dab0e810369a
docker run --rm -v "$PWD/out:/outputs" cafferyyang777/chatspatial@sha256:20ea6004f865ff897076af470a04874eefd1e65103f5c4fe9a50dab0e810369a chatspatial-reproduce
```

The release image without the reproduction layer is
`cafferyyang777/chatspatial@sha256:9f1e17510c44a69df2157562b456fff3ef712f853cf81fc49054d9e492c0f0ee`, mirrored as
`ghcr.io/cafferychen777/chatspatial` with the same digest. The script, Dockerfile and reference values of the
reproduction are in `experiments/round1/reproduction/` and `experiments/round1/results/`.

## Raw data

All datasets are public.

| Dataset | Source | Used in |
|---|---|---|
| OSCC Visium, 12 sections | GEO GSE208253 (Arora et al. 2023) | Case study (Figure 5), schema ablation, CARD concordance, backend study, deconvolution concordance |
| HNSCC single-cell reference | GEO GSE103322 (Puram et al. 2017) | OSCC deconvolution |
| HGSOC Visium, 8 sections, and single-cell reference | GEO GSE211956 (Denisenko et al. 2024) | Case study (Figure 6) |
| DLPFC Visium, 12 sections | spatialLIBD (Maynard et al. 2021), `spatialLIBD::fetch_data("sce")` | Head-to-head, parameter robustness, backend study, reproduction |
| STARmap mouse visual cortex, section 20180505_BY3_1kgenes | Wang et al. 2018 | Parameter robustness |
| MERFISH, Allen Brain Cell Atlas C57BL6J-638850, section 47 | Yao et al. 2023 | Parameter robustness |
| Human lymph node Visium | 10x Genomics public datasets | Lymph-node benchmark (Figure 2e,f) |
| MERFISH mouse hypothalamus slice; pancreas endocrinogenesis | squidpy and scVelo example datasets | Backend study (spatially variable genes; trajectory) |

Scripts that download or prepare these inputs are named in each experiment README
(`E/robustness/scripts/dlpfc_prepare_data.py`, `stage_external.py`; `E/backends/scripts/expB_fixtures.py`;
`E/refusals_and_head_to_head/scripts/expBX_fixtures.py`; for the case-study references,
`E/case_studies/superseded/oscc/scripts/oscc156_prep_ref.py` and
`E/case_studies/superseded/hgsoc/scripts/hgsoc157_prep_reference.py`).

## License

The code in this repository is released under the MIT license, as is ChatSpatial.
