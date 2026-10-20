# Case studies: OSCC and HGSOC, and deconvolution method concordance

Manuscript: Results section 2.7 "Recorded multi-method workflows across Python and R recover the central structure
of two published cancer analyses", Figures 5 and 6, Supplementary Tables 1 and 7, Supplementary Note 3, Methods
"Case studies" (paragraphs "Language-model-driven case studies", "OSCC case study", "HGSOC case study" and
"Deconvolution method concordance").

## How the case studies were run

Both case studies were run by Claude Sonnet 5.5 (`claude-sonnet-5-5`) through ChatSpatial. The client
`scripts/casellm_sonnet.py` starts the ChatSpatial MCP server over stdio
(`python -m chatspatial server --transport stdio`), offers all 20 tools with their published JSON schemas to the
model through the Anthropic Messages API (native tool use), executes every tool call the model makes and returns the
result, including any error, until the model replies without a tool call. The API settings are those of the DLPFC
head-to-head (`experiments/refusals_and_head_to_head/scripts/expBX_chatspatial_agent.py`): provider defaults for
sampling and thinking, at most 16,000 output tokens per response, and the same system text. The model chose every
tool call and its arguments.

The request of each study (`oscc/requests_oscc.json`, `hgsoc/requests_hgsoc.json`) states the data, the reference,
the study's analysis choices and the order of the analyses, and names no tools or parameters. Supplementary Note 3
prints them with the client batching instructions and end-of-reply markers left out; the files here hold the
verbatim user messages, with `{DATA}` and `{OUT}` standing for the data directory and the output directory of the
run. `run*/requests_rendered.json` is the same file with these two placeholders filled in as sent. The sections were
processed in batches of four within one conversation (OSCC: four user turns, samples 1-4, 5-8 and 9-12, then cell
communication; HGSOC: two user turns, P1-P4 and P5-P8). The client rules (end-of-turn marker, at most three nudges
per user turn, call, time and spending limits) were fixed before the runs and are printed in the docstring of
`casellm_sonnet.py` and in the setup record of each transcript.

The model saw only the tool results. After each `analyze_cell_communication` call and at the end of the conversation,
the client exported the datasets of the conversation to h5ad (recorded as `harness` calls, not seen by the model);
`scripts/casellm_collect.py` read the per-spot tables from these exports and from the successful tool results, and
`scripts/casellm_stats.py` applied the statistics of the manuscript. The exported h5ad files are not stored here.

Each run ran on one node of a Slurm CPU cluster (16 CPUs, 96 GB; `scripts/casellm_sonnet.sbatch`).

## Software

The runs used the ChatSpatial working tree that became release 1.6.0, not an installed release. The server ran in the
ChatSpatial 1.5.7 environment (R 4.4 with rpy2 3.5.17, CellChat 2.2.0 and spacexr 2.2.1; Python 3.12, scanpy
1.12.4, squidpy 1.8.3, infercnvpy 0.6.1, FlashDeconv 0.2.0, MCP 2.3.0), with a snapshot of the working tree put
first on `PYTHONPATH`. The installed package metadata therefore reports version 1.5.7 in the setup record of each
transcript, while the code that ran is the snapshot. Each snapshot is recorded as a `git diff` against commit
9180e2d of https://github.com/cafferychen777/ChatSpatial (the commit after release 1.5.10):

| Run | Snapshot | Difference from release 1.6.0 (commit 4edeb09) in the files of the diff |
|---|---|---|
| OSCC `oscc/run2/` (2026-10-19) | `oscc/run2/code_snapshot_chatspatial.patch` | `tools/integration.py` only: release 1.6.0 adds a refusal when samples with and without integer counts are pooled without batch correction. All 12 OSCC sections hold integer counts. |
| HGSOC `hgsoc/run1/` (2026-10-19) | `hgsoc/run1/code_snapshot_chatspatial.patch` | The same `integration.py` change (the HGSOC workflow does not pool samples), and the release fix by which `analyze_spatial_statistics` rebuilds a stored spatial graph when the caller sets a different `n_neighbors` (`tools/spatial_statistics.py`, `utils/compute.py`, `models/analysis.py`). The HGSOC run made no call that builds a spatial graph before its one `analyze_spatial_statistics` call (P3, `n_neighbors=8`). |

The changes in the diffs were committed in a00adb7 and released as 1.6.0 (4edeb09). A `git diff` records changed
tracked files only; the files that the same commit added (`chatspatial/utils/gene_classes.py` and the gene-position
tables in `chatspatial/resources/`) are not part of the patch.

An earlier OSCC run with an earlier snapshot (run1) is not used in the manuscript and is not included.

## OSCC (`oscc/`; Figure 5, Supplementary Tables 1 and 7)

Data: GEO GSE208253, Samples 1 to 12 (GSM6339631 to GSM6339642; `filtered_feature_bc_matrix.h5` and the `spatial/`
folder), and the HNSCC single-cell reference of Puram et al., GEO GSE103322, written as h5ad by
`superseded/oscc/scripts/oscc156_prep_ref.py` (5,902 cells, 10 cell types, values as deposited).

| Path | Content | Manuscript |
|---|---|---|
| `requests_oscc.json` | The four user messages, verbatim | Supplementary Note 3 |
| `run2/transcript.jsonl` | Setup record (model, API settings, client rules, tool schemas, software versions), every request and response with token usage, every tool call with arguments and full result text | Methods |
| `run2/tool_calls.jsonl` | One record per tool call (130 by the model, the rest by the client) with arguments, result, error flag and timestamps | 130 tool calls |
| `run2/result.json` | Calls, errors, cost and wall time per user turn; final reply | 130 calls, 35 minutes |
| `run2/client.log`, `server_stderr.log`, `collect.log`, `stats.log` | Logs of the client, the MCP server, the table collection and the statistics | |
| `run2/run_choices.csv` | Per section: the tools and arguments the model used, output keys, domain and label counts | Methods (arguments of each step) |
| `run2/cellchat_calls.csv` | The two CellChat calls: arguments, spots, genes, significant and Fibroblast-to-Cancer interactions | 12,753 TC and LE spots, 4,483 LE spots, 13,045 genes |
| `figure_inputs/run/qc_statistics.csv` | Spots and genes before and after QC, Leiden domains, TC/LE/Other spots per section | 4 to 9 domains; Sample 6 has no LE spots |
| `figure_inputs/run/spots/`, `proportions/` | Per spot: coordinates, Leiden domain, TC/LE label, FN1 expression; FlashDeconv proportions | Fig. 5a-e,g; FN1 higher in LE than TC in 10 of 11 samples |
| `figure_inputs/run/deg_tc_vs_le_top500.csv` | `find_markers` results, TC versus LE in each direction | Results text (AQP3, KRT6A, ..., VIM, COL1A2, ...) |
| `figure_inputs/run/moranI_results_all_samples.csv.gz` | Moran's I of every gene in every section (`analyze_spatial_statistics`, gzipped) | Fig. 5h |
| `figure_inputs/run/cellchat_*.csv` | CellChat interactions, pooled TC and LE spots and LE spots alone | Fig. 5f |
| `figure_inputs/case/` | Outputs of `scripts/compute_case_study_stats.py`: per-sample enrichment, consensus counts and binomial intervals, patient-level tests, effect sizes, consensus TC and LE genes, Moran's I summaries, CellChat summary | Fig. 5d,h; Supplementary Table 1; 10 of 12 samples for fibroblasts and CAFs; 105 Fibroblast-to-Cancer interactions in 17 pathways; Moran's I ranks and means |
| `figure_inputs/triangulation_runs/` | CARD and RCTD proportions of the concordance runs (`deconvolution_concordance/`) on the same spots, relabelled with the TC/LE labels of this run; `triangulation_spot_check.csv` confirms that the spot sets agree | Fig. 5e |
| `figure_inputs/triangulation_methods.csv` | Enrichment counts, median log2FC and patient-level q under CARD, RCTD and FlashDeconv | Fig. 5e; Supplementary Table 7 |

## HGSOC (`hgsoc/`; Figure 6)

Data: GEO GSE211956, Visium sections P1 to P8 (GSM6506110 to GSM6506117), and the single-cell reference of the same
series (raw counts of GSM6506105 to GSM6506109 with the deposited 8 cell types), written as h5ad by
`superseded/hgsoc/scripts/hgsoc157_prep_reference.py`.

| Path | Content | Manuscript |
|---|---|---|
| `requests_hgsoc.json` | The two user messages, verbatim | Supplementary Note 3 |
| `run1/transcript.jsonl`, `tool_calls.jsonl`, `result.json`, logs | As for OSCC | 59 tool calls, 29 minutes, no error |
| `run1/run_choices.csv` | Per section: the tools and arguments the model used | Methods (arguments of each step) |
| `run1/cnv_cluster_markers/` | Top 20 marker genes of each CNV cluster, all eight patients | |
| `run1/cnv_cluster_tumor_and_spatial.csv` | Output of `scripts/casellm_hgsoc_cluster_checks.py`: Kruskal-Wallis test of the tumor-cell proportion across CNV clusters, mean proportion per cluster, and agreement of the six nearest clustered neighbours against 200 label permutations | P < 1e-24 in every patient; 34% to 85% against 17% to 50%; P3 clusters with mean tumor-cell proportion 0.62 and 0.39 |
| `figure_inputs/qc_statistics.csv` | Spots and genes before and after QC | 1,501 to 3,584 spots per section |
| `figure_inputs/spots/` | Per spot: coordinates, RCTD proportions, tumor label, CNV score and cluster | Fig. 6a-d |
| `figure_inputs/cnv_cluster_markers_P3.csv`, `moranI_P3.csv` | CNV-cluster marker genes and Moran's I of all 19,180 genes of P3 | Fig. 6e,f; PAX8, WFDC2, MUC16, EPCAM; FBLN1, SPARCL1, DCN |
| `figure_inputs/stats/hgsoc_patient_summary.csv`, `cnv_score_per_patient_stats.csv` | Tumor-enriched spots, CNV clusters and mean CNV score per patient | Fig. 6c,d; 17% (P6) to 97% (P7); 3 to 7 clusters; 0.012-0.013 against 0.010-0.011 |
| `figure_inputs/stats/cliffs_delta_cnv_vs_background.csv`, `celltype_marker_moran_ranks.csv` | Moran's I of the 55 marker genes versus the other 19,125 genes; ranks of KRT7, CD14 and CDH5 | Fig. 6e,f; Cliff's delta 0.99, P = 8.2e-37; ranks 311, 1,408 and 6,062 |

The genes dropped from the CNV input and the number of genes that remained per section (17,943 to 20,030) are in the
`analyze_cnv` results in `run1/tool_calls.jsonl`.

## Deconvolution method concordance (`deconvolution_concordance/`; Figure 5e, Supplementary Table 7)

CARD 1.1, RCTD (spacexr 2.2.1, full mode) and FlashDeconv 0.2.0 were each called through ChatSpatial 1.5.5 with
default parameters on the OSCC spots, with the Puram et al. reference converted to TPM/10 and rounded to integers.
The rules were fixed before the runs (`mdeconv_rules_2026-10-09.txt`).

| Script | Role |
|---|---|
| `scripts/mdeconv_prep.py` | Integer and log-scale references. |
| `scripts/mdeconv_run.py` | Deconvolves one sample with the three methods (and the FlashDeconv run on the log-scale reference). |
| `scripts/mdeconv_jobs.sh`, `mdeconv_card_rerun.sh`, `mdeconv_music.sbatch` | Slurm submission (4 CPUs, 40 GB per sample); CARD needs the R package MuSiC. |
| `scripts/mdeconv_analyze.py` | Per-sample and patient-level tests and the decision rule. |

`results/runs/` holds the per-spot proportions of every method and sample, labelled with the TC/LE labels of the
earlier scripted run (`superseded/`), and `results/analysis/` the output of `mdeconv_analyze.py` on these tables.
For the manuscript, `scripts/casellm_figure_inputs.py` relabelled the CARD and RCTD proportions with the TC/LE labels
of the language-model-driven run (`oscc/figure_inputs/triangulation_runs/`), and `scripts/oscc_deconv_triangulation.py`
computed Figure 5e and Supplementary Table 7 from them, with the FlashDeconv column taken from the language-model-driven
run.

## Scripts (`scripts/`)

| Script | Role |
|---|---|
| `casellm_sonnet.py` | MCP client: runs one conversation from a request file and records it (`transcript.jsonl`, `tool_calls.jsonl`, `result.json`). The API key is read from `~/.config/chatspatial/anthropic_key` and is never written to the records. |
| `casellm_sonnet.sbatch` | One run on a Slurm node: environment, client, then table collection and statistics. Usage: `sbatch casellm_sonnet.sbatch {oscc|hgsoc} TAG`. |
| `casellm_collect.py` | Per-spot and per-gene tables from the exported datasets and the call record. |
| `casellm_stats.py` | Applies `compute_case_study_stats.py` (OSCC) and `hgsoc157_stats.py` (HGSOC) to the collected tables. |
| `compute_case_study_stats.py` | OSCC enrichment, consensus, patient-level tests, effect sizes, Moran's I and CellChat summaries; HGSOC Cliff's delta and CNV-score statistics. |
| `hgsoc157_stats.py` | HGSOC patient summary, CNV-score statistics, Moran's I of the CNV-cluster markers against the other genes, and the ranks of the cell type markers. |
| `casellm_hgsoc_cluster_checks.py` | HGSOC CNV clusters: tumor-cell proportion across clusters and spatial contiguity. |
| `casellm_figure_inputs.py` | Copies the collected tables into the layout the figure scripts read and computes the CARD/RCTD/FlashDeconv table of Fig. 5e. |
| `oscc_deconv_triangulation.py` | Enrichment under the three deconvolution methods; writes `oscc/figure_inputs/triangulation_methods.csv` and Supplementary Table 7. |
| `casellm_source_data_oscc.py` | Figure 5 source-data CSVs (`source_data/Fig5*.csv`) from the collected tables. |

`casellm_sonnet.py`, `casellm_collect.py`, `casellm_stats.py`, `casellm_figure_inputs.py` and
`casellm_source_data_oscc.py` are kept as they ran; the last two refer to the layout of the manuscript workspace, in
which the collected tables of a run were in `paper/data/Case2_OSCC/llm_sonnet/<run>/tables/` (OSCC) and
`paper/data/Case1_HGSOC/llm_sonnet/run1/tables_v2/` (HGSOC). `oscc/figure_inputs/` and `hgsoc/figure_inputs/` are
the copies of those tables that the figures read. `casellm_sonnet.sbatch` reads the cluster work directory from
`CHATSPATIAL_WORK_DIR`.

## Recomputing from this repository

```
python experiments/case_studies/scripts/compute_case_study_stats.py --oscc-only   # writes oscc/figure_inputs/case/
python experiments/case_studies/scripts/hgsoc157_stats.py \
    experiments/case_studies/hgsoc/figure_inputs experiments/case_studies/hgsoc/figure_inputs/stats P3
python experiments/case_studies/scripts/casellm_hgsoc_cluster_checks.py \
    experiments/case_studies/hgsoc/figure_inputs hgsoc_cluster_checks.csv
python experiments/case_studies/scripts/oscc_deconv_triangulation.py   # refuses to overwrite its outputs; move them first
```

From this repository, `oscc_deconv_triangulation.py` (with its outputs written elsewhere) reproduces
`oscc/figure_inputs/triangulation_methods.csv` and Supplementary Table 7 byte for byte, and
`casellm_hgsoc_cluster_checks.py` reproduces `hgsoc/run1/cnv_cluster_tumor_and_spatial.csv`. The bootstrap
intervals of `compute_case_study_stats.py` take several minutes.

Re-running the case studies needs the raw GEO files, a Slurm node and an Anthropic API key. Place the inputs as
named in the requests under `$CHATSPATIAL_WORK_DIR/casellm/data/` (`oscc/input/visium/s1 ... s12`,
`oscc/ref/puram_hnscc_log.h5ad`, `hgsoc/input/visium/P1 ... P8`, `hgsoc/ref/gse211956_reference_rctd.h5ad`), the
requests under `casellm/requests/`, the scripts under `casellm/scripts/` and the ChatSpatial code under
`casellm/code/`, and submit `casellm_sonnet.sbatch`. A language model may choose other calls in a new run; the
recorded calls of these runs are in `run*/tool_calls.jsonl`.

## Superseded (`superseded/`)

The earlier case-study runs, in which a script issued fixed tool calls to ChatSpatial 1.5.7 and a few steps ran on the
client side (`superseded/oscc/`, `superseded/hgsoc/` and `superseded/compute_case_study_stats.py`), are not reported
in the current manuscript. They are kept as they were for reference and are not maintained; the Moran's I table of
the scripted OSCC run is not kept here (`source_data/Fig5h_morans.csv` now holds that of the language-model-driven
run). The complete earlier state is in commit c6ecf5f of this repository.
