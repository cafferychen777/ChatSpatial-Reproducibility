# Case studies: OSCC and HGSOC, and deconvolution method concordance

Manuscript: Results section 2.7 "Recorded multi-method workflows across Python and R recover the central structure
of two published cancer analyses", Figures 5 and 6, Supplementary Figure 3, Supplementary Tables 1 and 7,
Supplementary Note 3, Methods "Case studies" (paragraphs "Language-model-driven case studies", "OSCC case study",
"HGSOC case study" and "Deconvolution method concordance").

## How the case studies were run and verified on ChatSpatial 1.7.0

Both case studies were driven end-to-end by Claude Sonnet 5.5 (`claude-sonnet-5-5`) through ChatSpatial. The client
`scripts/casellm_sonnet.py` starts the ChatSpatial MCP server over stdio
(`python -m chatspatial server --transport stdio`), offers all MCP tools with their published JSON schemas to the
model through the Anthropic Messages API (native tool use), executes every tool call the model makes and returns the
result, including any error, until the model replies without a tool call. The model chose every tool call and its
arguments from high-level biological requests (`oscc/requests_oscc.json`, `hgsoc/requests_hgsoc.json`) that name no
tools or parameter names.

The verbatim conversation transcripts and tool-call logs from the original Claude Sonnet 5.5 sessions are preserved in
`oscc/run2/` (130 tool calls, 35 minutes) and `hgsoc/run1/` (59 tool calls, 29 minutes, zero errors). Every recorded
tool call of both conversations was then re-executed deterministically without an LLM under ChatSpatial 1.7.0 (passing
`random_state=42` on `deconvolve_data(method="rctd")` in HGSOC so R `spacexr` multi-worker execution is deterministic),
producing the tables in `oscc/figure_inputs/`, `hgsoc/figure_inputs/` and `hgsoc/run1/cnv_cluster_tumor_and_spatial.csv`
that Figures 5 and 6, Supplementary Figure 3 and Supplementary Tables 1 and 7 read.

## OSCC (`oscc/`; Figure 5, Supplementary Figure 3a, Supplementary Tables 1 and 7)

Data: GEO GSE208253, Samples 1 to 12 (GSM6339631 to GSM6339642; `filtered_feature_bc_matrix.h5` and `spatial/`),
and the HNSCC single-cell reference of Puram et al., GEO GSE103322 (5,902 cells, 10 cell types).

| Path | Content | Manuscript |
|---|---|---|
| `requests_oscc.json` | The four user messages, verbatim | Supplementary Note 3 |
| `run2/transcript.jsonl`, `tool_calls.jsonl`, `result.json`, `run_choices.csv`, `cellchat_calls.csv` | Complete conversation transcript, 130 recorded tool calls and per-section argument summary | Methods; 130 tool calls, 35 minutes; 12,753 TC+LE spots, 4,483 LE spots, 13,045 genes |
| `figure_inputs/run/qc_statistics.csv` | Spots and genes before and after QC, Leiden domains, TC/LE/Other spots per section | 4 to 9 domains; Sample 6 has no LE spots |
| `figure_inputs/run/spots/`, `proportions/` | Per-spot coordinates, Leiden domain, TC/LE label, `FN1` expression and FlashDeconv proportions | Fig. 5a-e,g; `FN1` higher in LE than TC in 10 of 11 samples |
| `figure_inputs/run/deg_tc_vs_le_top500.csv` | `find_markers` results, TC versus LE in each direction | Results text (`AQP3`, `KRT6A`, ..., `VIM`, `COL1A2`, ...) |
| `figure_inputs/run/moranI_results_all_samples.csv.gz` | Moran's $I$ of every gene in every section (`analyze_spatial_statistics`, gzipped) | Fig. 5h |
| `figure_inputs/run/cellchat_*.csv` | CellChat interactions, pooled TC+LE spots and LE spots alone | Fig. 5f (105 Fibroblast-to-Cancer interactions across 17 pathways) |
| `figure_inputs/case/` | Outputs of `scripts/compute_case_study_stats.py`: per-sample enrichment, consensus counts, patient-level tests, effect sizes, consensus genes, Moran's $I$ and CellChat summaries | Fig. 5d,h; Supplementary Table 1 |
| `figure_inputs/triangulation_runs/`, `triangulation_methods.csv` | CARD, RCTD and FlashDeconv proportions and cohort-level concordance on the same TC/LE spots | Fig. 5e; Supp. Fig. 3a; Supplementary Table 7 (direction agreement in 83 of 88 single-sample detections, 94.3%) |

## HGSOC (`hgsoc/`; Figure 6, Supplementary Figure 3b)

Data: GEO GSE211956, Visium sections P1 to P8 (GSM6506110 to GSM6506117), and the paired single-cell reference
(GSM6506105 to GSM6506109, 8 cell types).

| Path | Content | Manuscript |
|---|---|---|
| `requests_hgsoc.json` | The two user messages, verbatim | Supplementary Note 3 |
| `run1/transcript.jsonl`, `tool_calls.jsonl`, `result.json`, `run_choices.csv` | Complete conversation transcript and 59 recorded tool calls | 59 tool calls, 29 minutes, 0 errors |
| `run1/cnv_cluster_markers/` | Top 20 marker genes of each CNV cluster across all eight patients (ChatSpatial 1.7.0 replay) | |
| `run1/cnv_cluster_tumor_and_spatial.csv` | Output of `scripts/casellm_hgsoc_cluster_checks.py` on `figure_inputs/`: Kruskal-Wallis test of tumor-cell proportion across CNV clusters and 6-nearest-neighbor same-cluster fraction against 1,000 random label permutations | Supp. Fig. 3b; $P < 10^{-24}$ in every patient; 29% to 77% observed vs 16% to 46% permutation mean ($P = 0.001$ in all 8 patients); P3 clusters with mean tumor-cell proportion 0.62 and 0.39 |
| `figure_inputs/qc_statistics.csv` | Spots and genes before and after QC | 1,501 to 3,584 spots per section |
| `figure_inputs/spots/` | Per-spot coordinates, RCTD proportions (`random_state=42`), tumor label, CNV score and CNV cluster | Fig. 6a-d |
| `figure_inputs/cnv_cluster_markers_P3.csv`, `moranI_P3.csv` | CNV-cluster marker genes (55 unique genes) and Moran's $I$ of all 19,180 genes of P3 | Fig. 6e,f (`PAX8`, `WFDC2`, `MUC16`, `EPCAM`; `FBLN1`, `SPARCL1`, `DCN`) |
| `figure_inputs/stats/hgsoc_patient_summary.csv`, `cnv_score_per_patient_stats.csv` | Tumor-enriched spots, CNV clusters and mean CNV score per patient | Fig. 6c,d; 17% (P6) to 97% (P7); 3 to 7 CNV clusters per patient; 0.012-0.013 vs 0.010-0.011 |
| `figure_inputs/stats/cliffs_delta_cnv_vs_background.csv`, `celltype_marker_moran_ranks.csv` | Moran's $I$ of the 55 CNV-cluster markers vs 19,125 background genes; ranks of `KRT7`, `CD14` and `CDH5` | Fig. 6e,f; Cliff's $\delta = 0.99$, $P = 8.2 \times 10^{-37}$; ranks 311, 1,408 and 6,062 |

## Recomputing from this repository

```bash
python experiments/case_studies/scripts/compute_case_study_stats.py --oscc-only
python experiments/case_studies/scripts/hgsoc157_stats.py \
    experiments/case_studies/hgsoc/figure_inputs experiments/case_studies/hgsoc/figure_inputs/stats P3
python experiments/case_studies/scripts/casellm_hgsoc_cluster_checks.py \
    experiments/case_studies/hgsoc/figure_inputs experiments/case_studies/hgsoc/run1/cnv_cluster_tumor_and_spatial.csv
python experiments/case_studies/scripts/oscc_deconv_triangulation.py
```

From this repository, `oscc_deconv_triangulation.py` reproduces `oscc/figure_inputs/triangulation_methods.csv` and
Supplementary Table 7 byte for byte, and `casellm_hgsoc_cluster_checks.py` reproduces
`hgsoc/run1/cnv_cluster_tumor_and_spatial.csv` byte for byte.

## Superseded (`superseded/`)

Earlier scripted case-study runs (`superseded/oscc/`, `superseded/hgsoc/`) are not reported in the manuscript and are
retained only for historical reference.
