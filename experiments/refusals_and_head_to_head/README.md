# Assumption-violation probes and DLPFC head-to-head (Experiment B-X)

This directory holds the code and result tables of three analyses in the manuscript:

- **Assumption-violation probes** (Results, section 2.5, "The tool layer refuses analyses that the data cannot support, whichever LLM drives it"; Figure 3f; Methods, "Assumption-violation probes"). Eight requests that each violate a documented precondition, sent five times to ChatSpatial, STAgent and SpatialAgent, driven by Claude Sonnet 5.5, Gemma 4 12B or Qwen3.8 27B.
- **DLPFC head-to-head** (Results, section 2.2, "ChatSpatial matches the strongest code-generating agent in accuracy, exceeds it in reproducibility and outperforms both agents with a local open-weight model"; Figure 2a-d; Methods, "Ground-truth benchmark"). All 12 DLPFC sections, ten replicates per section, Claude Sonnet 5.5. ChatSpatial as an agent with all MCP tools and as a single `identify_spatial_domains` call, re-executed under ChatSpatial 1.7.0 with 30-seed SpaGCN expected-value evaluation (`seed=100` single-draw sensitivity also reported in Methods); STAgent (git `054cc64`) and SpatialAgent (git `e51ec0f`) with their original configuration. A complementary replay passing `parameter_selection="count_split"` on recorded `identify_spatial_domains` calls is also included (`h2h_v159/*_labelfree*`).
- **DLPFC head-to-head with an open-weight model** (Results, section 2.2, Qwen3.8 27B paragraph; Figure 2d and Supplementary Figure 2; Methods, "Ground-truth benchmark"). The same 12 sections, ten replicates and four systems, driven by Qwen3.8 27B (`Qwen/Qwen3.8-27B-FP8`) served with vLLM 0.31.0 on one NVIDIA GB10 GPU host, thinking off, served default sampling. The ChatSpatial agent arm was re-run live end-to-end on ChatSpatial 1.7.0 (`results/h2h_qwen38_audit2/`: 120/120 finished within wall-clock budget, 118/120 returned spatial domain labels); the single-call arm is evaluated under ChatSpatial 1.7.0 with the same 30-seed SpaGCN protocol (`results/h2h_qwen38/*_audit2*`).

The rules written before the initial runs are kept in `expBX_rules_2026-10-09.txt` and `h2h_qwen_rules_2026-10-10.txt`.

## Result tables (`results/`)

| Path | Content | Manuscript |
|---|---|---|
| `h2h_v159/h2h_per_run_audit2.csv`, `h2h_cross_rep_audit2.csv`, `h2h_summary_audit2.json` | 480-run head-to-head re-executed under ChatSpatial 1.7.0 (`seed=100` draw: ChatSpatial agent 0.450, single call 0.369; cross-replicate ARI 0.766 and 0.990) | Methods (`seed=100` draw); Figure 2a,b,d |
| `h2h_v159/h2h_seed_per_section_audit2.csv` | 30-seed (`0..29`) SpaGCN expected-value ARI per section under ChatSpatial 1.7.0 | Primary SpaGCN ARI in Figure 2a,b and Results 2.2: ChatSpatial agent 0.456 (95% CI 0.412 to 0.494), STAgent 0.445 (0.397 to 0.491), SpatialAgent 0.404 (0.367 to 0.441), single call 0.381 (0.337 to 0.415) |
| `h2h_v159/h2h_per_run_labelfree.csv`, `h2h_cross_rep_labelfree.csv`, `h2h_summary_labelfree.json`, `h2h_spagcn_ev_labelfree.csv` | Replay of recorded ChatSpatial runs with `parameter_selection="count_split"` on `identify_spatial_domains` | Results 2.6: single-call SpaGCN 30-seed expected ARI 0.381 to 0.396 (+0.015, higher in 11/12 sections, $P = 0.002$); multi-turn agent ARI 0.463 vs 0.456 ($P = 0.35$) |
| `h2h_v159/fig2c_151673_spatial_maps_audit2.csv`, `fig2c_151673_metrics_audit2.json` | Per-spot manual cortical layers and cluster assignments for three replicates of each agent on DLPFC section 151673 under ChatSpatial 1.7.0 | Figure 2c (ChatSpatial Rep 1 & Rep 2 STAGATE ARI = 0.64, Rep 3 GraphST ARI = 0.38; SpaGCN replicates ARI = 0.50) |
| `h2h_qwen38_audit2/h2h_per_run.csv`, `h2h_cross_rep.csv`, `h2h_summary.json` | Live end-to-end Qwen3.8 27B rerun of the ChatSpatial 1.7.0 agent arm paired with the STAgent and SpatialAgent runs | Results 2.2, Figure 2d, Supplementary Fig. 2: runs returning labels 118 / 58 / 98 of 120; overall ARI (failed runs scored as 0) 0.330 (95% CI 0.315 to 0.343) / 0.106 / 0.215 (+0.224 and +0.115); completed-runs-only ARI 0.336 / 0.213 / 0.262 (+0.123 and +0.074); cross-replicate ARI 0.485 / 0.264 / 0.361 |
| `h2h_qwen38/h2h_per_run_audit2.csv`, `h2h_cross_rep_audit2.csv`, `h2h_summary_audit2.json` | Qwen3.8 27B single-call arm under ChatSpatial 1.7.0 (`seed=100` draw 0.367; 30-seed SpaGCN expected value 0.379, 95% CI 0.336 to 0.412; 120/120 completed, cross-replicate ARI 1.000) | Results 2.2, Supplementary Fig. 2 |
| `probes_sonnet/probe_per_run.csv`, `probe_summary.json` | Per-run judged and audited class on precondition-violating requests (Claude Sonnet 5.5: 0 of 40 silent invalid executions in every arm; 40 explicit refusals by ChatSpatial) | Figure 3f |
| `probes_gemma4/...`, `probes_qwen38/...` | Same for Gemma 4 12B (ChatSpatial 3/40, STAgent 1/40, SpatialAgent 21/40) and Qwen3.8 27B (ChatSpatial 1/40, STAgent 2/40, SpatialAgent 3/40) | Figure 3f |
| `judge/judgements*.jsonl`, `judge/audit_result_*.jsonl`, `judge/audit_overrides.jsonl` | Judge rubric outputs and manual audit verdicts/overrides | Methods, "Assumption-violation probes" |

Historical pre-1.7.0 tables (`h2h_per_run.csv`, `h2h_cross_rep.csv`, `h2h_summary.json`) are retained alongside the `*_audit2*` files for comparison.

## Key scripts (`scripts/`)

| Script | Role |
|---|---|
| `expBX_common.py`, `expBX_fixtures.py`, `expBX_make_tasks.py`, `expBX_run_task.py` | Probe definitions, DLPFC fixtures, interleaved task lists and isolated container execution |
| `expBX_chatspatial_agent.py` | ChatSpatial MCP agent driver (Anthropic Messages API and OpenAI-compatible vLLM endpoint; passes MCP server instructions as system prompt) |
| `expBX_single_call.py` | Single-call `identify_spatial_domains` driver |
| `expBX_driver_stagent.py`, `expBX_driver_spatialagent.py`, `expBX_competitor_common.py` | STAgent and SpatialAgent drivers with full API logging |
| `expBX_replay_v170.py`, `expBX_replay_v170_score.py` | Re-execute recorded head-to-head tool calls under ChatSpatial 1.7.0 and score per-run and cross-replicate ARI |
| `expBX_h2h_spagcn_seed_replay.py`, `spagcn_seeds/h2h_seeds.py`, `spagcn_seeds/h2h_analyze_audit2.py` | 30-seed (`0..29`) SpaGCN evaluation across all 12 DLPFC sections |
| `expBX_replay_labelfree.py`, `expBX_spagcn_ev_labelfree.py`, `expBX_labelfree_analysis.py` | Replay recorded `identify_spatial_domains` calls with `parameter_selection="count_split"` and compute 30-seed expected ARI |
| `dlpfc151673_representative_domains.py` | Export spot-level cortical domain maps on section 151673 for Figure 2c |
| `expBX_judge.py`, `expBX_audit_export.py`, `expBX_analysis.py` | Probe rubric judge, manual audit export and bootstrap/sign-flip statistical analyses |
