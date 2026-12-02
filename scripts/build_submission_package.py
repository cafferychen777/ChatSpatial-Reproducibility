#!/usr/bin/env python3
"""Build Nature Communications submission support files.

Run after the figure scripts in figures/, which write the source data of their figures (source_data/FigN*.csv
and SuppFigN*.csv). This script adds Supplementary Tables 5, 6 and 9, compiles Supplementary_Tables.xlsx, and collects
all sheets into source_data.xlsx and source_data.zip with README and Index sheets.

Outputs:
  supplementary_tables/Supplementary_Table_5_Analysis_Paradigm_Comparison.csv
  supplementary_tables/Supplementary_Table_6_Representative_Failure_Cases.csv
  supplementary_tables/Supplementary_Table_9_Platform_Compatibility.csv
  supplementary_tables/Supplementary_Tables.xlsx
  source_data.xlsx
  source_data.zip
  source_data/README.csv, Supp_Table_*.csv, Index.csv
"""

from __future__ import annotations

import re
import zipfile
from pathlib import Path

import pandas as pd

PAPER_DIR = Path(__file__).resolve().parents[1]
WORKSPACE_DIR = PAPER_DIR.parent
CODE_DIR = WORKSPACE_DIR / "code"
SUPP_TABLE_DIR = PAPER_DIR / "supplementary_tables"
SOURCE_DIR = PAPER_DIR / "source_data"

EXCEL_ROW_LIMIT = 1_048_576


TABLE_5_ROWS = [
    {
        "Workflow Aspect": "Primary Unit of Interaction",
        "ChatSpatial (Conversational Orchestration)": 'A high-level scientific goal (e.g., "Find spatial domains")',
        "GUI Platforms (e.g., Loupe Browser, Giotto Viewer)": "A menu-driven selection or button click (e.g., select clustering algorithm)",
        "Direct Programming (Python/R)": "A specific line of code (e.g., sc.tl.leiden(...))",
    },
    {
        "Workflow Aspect": "Primary User Focus",
        "ChatSpatial (Conversational Orchestration)": "Biological hypothesis and interpretation of results",
        "GUI Platforms (e.g., Loupe Browser, Giotto Viewer)": "Navigation of software interface and understanding of available options",
        "Direct Programming (Python/R)": "Correct syntax, library versions and data object manipulation",
    },
    {
        "Workflow Aspect": "Handling Multi-Step Analysis",
        "ChatSpatial (Conversational Orchestration)": "Multi-turn conversation in which the LLM keeps the context",
        "GUI Platforms (e.g., Loupe Browser, Giotto Viewer)": "Platform-defined workflows only; multi-tool chaining often unavailable",
        "Direct Programming (Python/R)": "Manual scripting, requiring the user to manage state and data flow",
    },
    {
        "Workflow Aspect": "Cross-Language Integration (e.g., Python to R)",
        "ChatSpatial (Conversational Orchestration)": "Handled inside wrappers and recorded in the workflow log; data conversion requires no user-written export scripts",
        "GUI Platforms (e.g., Loupe Browser, Giotto Viewer)": "Generally confined to a single ecosystem (Python or R); cross-language workflows not supported",
        "Direct Programming (Python/R)": "Manual and error-prone; requires explicit export/import scripts (e.g., via zellkonverter)",
    },
    {
        "Workflow Aspect": "Parameter Selection",
        "ChatSpatial (Conversational Orchestration)": "Schema descriptions expose curated platform-aware defaults and optional label-free count-splitting parameter selection",
        "GUI Platforms (e.g., Loupe Browser, Giotto Viewer)": "Interface controls expose platform-set defaults",
        "Direct Programming (Python/R)": "Users manually look up and specify parameters in code",
    },
    {
        "Workflow Aspect": "Audit Trail",
        "ChatSpatial (Conversational Orchestration)": "Versioned schemas, wrappers, tool calls, parameters and environment",
        "GUI Platforms (e.g., Loupe Browser, Giotto Viewer)": "Session logs or exported configuration files, where available",
        "Direct Programming (Python/R)": "Scripts, package versions, lockfiles and environment configuration",
    },
    {
        "Workflow Aspect": "Foundational Libraries (Scanpy, Seurat, etc.)",
        "ChatSpatial (Conversational Orchestration)": "Act as versioned execution engines invoked through auditable schemas",
        "GUI Platforms (e.g., Loupe Browser, Giotto Viewer)": "Act as bundled internal engines accessed through the GUI layer",
        "Direct Programming (Python/R)": "Act as the direct, code-level interface for the user",
    },
]

TABLE_6_ROWS = [
    {
        "No.": 1,
        "Category": "Missing data prerequisite",
        "Trigger": "Spatial visualization on an object without spatial coordinates",
        "Error Type": "DataNotFoundError",
        "System Response (abridged)": "Spatial coordinates not found in adata.obsm['spatial']",
        "Source": "Code path",
    },
    {
        "No.": 2,
        "Category": "Hallucinated method name",
        "Trigger": 'Minimal-schema LLM produces "method": "deep_learning" for spatial domains',
        "Error Type": "Pydantic ValidationError",
        "System Response (abridged)": "Input should be 'spagcn', 'leiden', 'louvain', 'stagate', 'graphst' or 'banksy'",
        "Source": "Invocation ablation (Methods §4.6): 29/30 trials",
    },
    {
        "No.": 3,
        "Category": "Case-sensitivity mismatch",
        "Trigger": 'Minimal-schema LLM sends "RCTD" instead of "rctd"',
        "Error Type": "Pydantic ValidationError",
        "System Response (abridged)": "Input should be 'flashdeconv', 'cell2location', 'rctd', ...",
        "Source": "Invocation ablation (Methods §4.6): 30/30 trials",
    },
    {
        "No.": 4,
        "Category": "Valid but unavailable method",
        "Trigger": "Bare-schema LLM selects cell2location (not installed)",
        "Error Type": "DependencyError",
        "System Response (abridged)": "Method 'cell2location' requires: cell2location. Available: flashdeconv, destvi, ..., card (flashdeconv recommended)",
        "Source": "End-to-end ablation (GPT-5.4): 6/10 trials",
    },
    {
        "No.": 5,
        "Category": "Ambiguous intent",
        "Trigger": '"Analyze the data" without specifying an analytical goal',
        "Error Type": "Clarification request",
        "System Response (abridged)": "System asks user to specify analysis type (e.g., spatial domains, differential expression)",
        "Source": "Test scenario 18",
    },
    {
        "No.": 6,
        "Category": "Out-of-scope request",
        "Trigger": '"Write Python code to download a file"',
        "Error Type": "Scope redirection",
        "System Response (abridged)": "Politely redirected to spatial analysis scope",
        "Source": "Test scenario 28",
    },
]

TABLE_9_ROWS = [
    ("Preprocessing", "supported", "supported", "supported", "supported", "supported", "supported"),
    ("Multi-sample Integration", "supported", "supported", "supported", "supported", "supported", "supported"),
    ("Cell Type Annotation", "supported", "supported", "supported", "supported", "supported", "supported"),
    ("Differential Expression", "supported", "supported", "supported", "supported", "supported", "supported"),
    ("Spatial Domain Identification", "commonly used or wrapper-recommended", "supported", "supported", "supported", "supported", "supported"),
    ("Spatially Variable Genes", "supported", "supported", "supported", "supported", "supported", "supported"),
    ("Spatial Statistics", "supported", "supported", "supported", "supported", "supported", "supported"),
    ("Cell-Cell Communication", "supported", "supported", "commonly used or wrapper-recommended", "commonly used or wrapper-recommended", "supported", "supported"),
    ("Deconvolution", "commonly used or wrapper-recommended", "optional or assay-dependent", "not required/not applicable", "not required/not applicable", "optional or assay-dependent", "optional or assay-dependent"),
    ("CNV Analysis", "supported", "supported", "optional or assay-dependent", "optional or assay-dependent", "supported", "optional or assay-dependent"),
    ("Spatial Registration", "supported", "supported", "supported", "supported", "supported", "supported"),
    ("Trajectory Inference", "supported", "supported", "commonly used or wrapper-recommended", "commonly used or wrapper-recommended", "supported", "supported"),
    ("RNA Velocity", "optional or assay-dependent", "optional or assay-dependent", "optional or assay-dependent", "optional or assay-dependent", "optional or assay-dependent", "optional or assay-dependent"),
    ("Enrichment Analysis", "supported", "supported", "supported", "supported", "supported", "supported"),
]


def require_path(path: Path) -> Path:
    if not path.exists():
        raise FileNotFoundError(path)
    return path


def sheet_name(name: str, used: set[str]) -> str:
    cleaned = re.sub(r"[\[\]\:\*\?\/\\]", "_", name)[:31]
    base = cleaned
    idx = 2
    while cleaned in used:
        suffix = f"_{idx}"
        cleaned = f"{base[:31 - len(suffix)]}{suffix}"
        idx += 1
    used.add(cleaned)
    return cleaned


def write_csv(path: Path, df: pd.DataFrame) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)


def table9_dataframe() -> pd.DataFrame:
    return pd.DataFrame(
        TABLE_9_ROWS,
        columns=[
            "Module",
            "Visium",
            "Visium HD",
            "MERFISH/Xenium",
            "seqFISH/CosMx",
            "Slide-seq",
            "STARmap",
        ],
    )


def write_supplementary_tables() -> list[Path]:
    SUPP_TABLE_DIR.mkdir(parents=True, exist_ok=True)
    table5 = pd.DataFrame(TABLE_5_ROWS)
    table6 = pd.DataFrame(TABLE_6_ROWS)
    table9 = table9_dataframe()

    table5_path = SUPP_TABLE_DIR / "Supplementary_Table_5_Analysis_Paradigm_Comparison.csv"
    table6_path = SUPP_TABLE_DIR / "Supplementary_Table_6_Representative_Failure_Cases.csv"
    table9_path = SUPP_TABLE_DIR / "Supplementary_Table_9_Platform_Compatibility.csv"
    write_csv(table5_path, table5)
    write_csv(table6_path, table6)
    write_csv(table9_path, table9)

    table_paths = [
        SUPP_TABLE_DIR / "Supplementary_Table_1_Effect_Sizes.csv",
        SUPP_TABLE_DIR / "Supplementary_Table_2_Integrated_Methods.csv",
        SUPP_TABLE_DIR / "Supplementary_Table_3_Test_Scenarios.csv",
        SUPP_TABLE_DIR / "Supplementary_Table_4_AI_Agent_Comparison.csv",
        table5_path,
        table6_path,
        SUPP_TABLE_DIR / "Supplementary_Table_7_Deconvolution_Method_Concordance.csv",
    ]
    # Supplementary Table 8 (experiment B) is backed by several CSV files.
    expb_paths = sorted(SUPP_TABLE_DIR.glob("Supplementary_Table_expB_*.csv"))

    workbook = SUPP_TABLE_DIR / "Supplementary_Tables.xlsx"
    with pd.ExcelWriter(workbook, engine="openpyxl") as writer:
        for idx, path in enumerate(table_paths, start=1):
            df = pd.read_csv(require_path(path))
            df.to_excel(writer, sheet_name=f"Table_{idx}", index=False)
        for path in expb_paths:
            short = path.stem.replace("Supplementary_Table_expB_", "")
            pd.read_csv(path).to_excel(writer, sheet_name=f"Table_8_{short}"[:31], index=False)
        pd.read_csv(require_path(table9_path)).to_excel(writer, sheet_name="Table_9", index=False)

    return table_paths + expb_paths + [table9_path, workbook]


# Source data of the figures, in workbook order: (sheet, source, description). Each figure script in figures/ writes
# the source_data/<sheet>.csv files of its figure (figureN_*.py: FigN*, supp_figureN_*.py: SuppFigN*); this script
# only collects them.
FIGURE_SHEETS = [
    ("Fig1b_configurations", "experiments/robustness/results/configurations_dlpfc170.csv.gz", "Figure 1b configuration grid: tool calls, post-processing variants and schema-valid configurations per DLPFC section for the six methods of the robustness study (2,724 in total; one dot per 30 configurations)."),
    ("Fig1b_parameters", "experiments/schema_constraints/constraint_surface_chatspatial_1.7.0.csv", "Figure 1b parameter bar: parameters of the 21 tools by constraint type; 479 parameters, 398 constrained (83.1%), 81 state-dependent data identifiers (16.9%)."),
    ("Fig1d_categories", "supplementary_tables/Supplementary_Table_2_Integrated_Methods.csv", "Figure 1d number of methods in each of the 13 analytical categories (67 methods)."),
    # Sheets are labelled by the figure numbers of the manuscript: Figure 2 DLPFC head-to-head (a-b), representative
    # cortical maps (c), method selection (d) and schema ablation (e); Supplementary Figures 1-3; Figure 3 backend
    # study; Figure 4 parameter robustness; Figure 5 OSCC case study; Figure 6 HGSOC case study.
    ("Fig2ab_h2h_trials", "h2h_per_run.csv", "Figure 2a-b DLPFC head-to-head: per-trial ARI and NMI for the four evaluated systems (12 sections x 10 replicates)."),
    ("Fig2ab_h2h_sections", "h2h_per_run.csv, h2h_cross_rep.csv", "Figure 2a-b DLPFC head-to-head: per-section mean ARI (points in a) and cross-replicate ARI."),
    ("Fig2b_h2h_summary", "h2h_per_run.csv, h2h_cross_rep.csv", "Figure 2b: system means with 95% section-bootstrap intervals."),
    ("Fig2c_151673_spatial_domains", "fig2c_151673_spatial_maps.csv", "Figure 2c per-spot spatial coordinates, manual cortical layer annotations (L1-L6 and WM) and cluster labels across three replicates of ChatSpatial, STAgent and SpatialAgent on DLPFC section 151673 (3,611 annotated spots)."),
    ("Fig2e_ablation_e2e", "ablation_e2e_results.csv", "Figure 2e executed trials per schema condition, task and LLM (270 trials; concordance is computed over the successful trials)."),
    ("Fig2e_concordance", "ablation_metrics_bootstrap.csv", "Figure 2e cross-LLM concordance."),
    ("SuppFig1ab_sens_trials", "prompt_sensitivity_raw.jsonl", "Supplementary Figure 1a-b (top): prompt-sensitivity trials (5 prompt groups x 5 paraphrases x 3 LLMs x 5 replicates), with selected tool and parameters."),
    ("SuppFig1ab_sens_summary", "prompt_sensitivity_results.csv", "Supplementary Figure 1a-b (top): prompt-sensitivity summary per prompt group, paraphrase and LLM."),
    ("SuppFig1ab_cross_system", "cross_system_metrics.csv", "Supplementary Figure 1a-b (bottom): tool selection accuracy and cross-replicate consistency per condition, LLM and prompt (1,200 trials)."),
    ("SuppFig1cd_e2e_summary", "e2e_benchmark_results.csv", "Supplementary Figure 1c-d end-to-end comparison on human lymph node: runs completed and mean pairwise concordance per system and task."),
]
FIGURE_SHEETS += [
    (name, f"source_data/{name}.csv", description)
    for name, description in [
        ("Fig2d_method_selection", "Figure 2d invocation-level spatial domain method selection across 120 open-ended agent runs and 120 single-call runs for Claude Sonnet 5.5 and Qwen3.8 27B."),
        ("SuppFig1a_tool_selection", "Supplementary Figure 1a tool selection accuracy per LLM (mean and bootstrap 95% CI): paraphrases per prompt group (top) and system contexts (bottom)."),
        ("SuppFig1b_param_concordance", "Supplementary Figure 1b (top) constrained parameter concordance within and across paraphrases (mean and bootstrap 95% CI)."),
        ("SuppFig1b_tool_consistency", "Supplementary Figure 1b (bottom) cross-replicate tool consistency per condition and LLM (mean and bootstrap 95% CI over prompts)."),
        ("SuppFig1c_runs_completed", "Supplementary Figure 1c end-to-end runs completed per system and task (human lymph node, 5 replicates)."),
        ("SuppFig1d_pairwise_concordance", "Supplementary Figure 1d pairwise output concordance between completed replicates of the same system (ARI, Jaccard@100, Jaccard@50)."),
        ("SuppFig2a_qwen_sensitivity", "Supplementary Figure 2a Qwen3.8 27B overall ARI (scoring failed runs as 0) versus completed-runs-only ARI on the 12 DLPFC sections."),
        ("SuppFig2b_qwen_per_section", "Supplementary Figure 2b completed runs out of 10 replicates per DLPFC section under local Qwen3.8 27B execution."),
        ("SuppFig3a_oscc_triangulation", "Supplementary Figure 3a OSCC three-method deconvolution triangulation (CARD, RCTD, FlashDeconv) median log2 fold change (LE/TC) and BH-FDR q-values."),
        ("SuppFig3b_hgsoc_contiguity", "Supplementary Figure 3b HGSOC CNV subclone spatial contiguity (observed 6-nearest-neighbor same-cluster fraction versus 1,000-permutation null) and Kruskal-Wallis epsilon^2 of tumor purity."),
        ("Fig3a_backends", "Figure 3a output-verified completion and tool-selection accuracy per backend."),
        ("Fig3b_outcomes", "Figure 3d trial outcomes by schema information and constraint mechanism."),
        ("Fig3c_probes", "Figure 3f silent invalid executions on precondition-violating requests per system and LLM (40 runs each); per-run audited records are in experiments/refusals_and_head_to_head/results."),
        ("Fig3d_description_ablation", "Figure 3e causal description-swap intervention."),
        ("Fig3e_invocation_determinism", "Figure 3b 10-repeat invocation consistency."),
        ("Fig3f_method_choice", "Figure 3c method choice for open-ended requests."),
        ("Fig4a_sensitivity", "Figure 4a ARI range across schema-valid configurations."),
        ("Fig4b_strategies", "Figure 4b mean ARI over the six methods per sample under publication settings, schema defaults and the best configuration."),
        ("Fig4c_noise", "Figure 4c ARI retained by the schema defaults, publication settings and best configuration under count thinning and spot removal."),
        ("Fig4d_platforms", "Figure 4d mean ARI of each method on each platform."),
        ("Fig4ef_variance", "Figure 4e-f hierarchical and within-method parameter-space variance decomposition (eta^2)."),
        ("Fig5_spatial_maps", "Figure 5a-c,g spot-level overlays of Samples 1 and 9: TC/LE labels (a, Sample 1; b, Sample 9), fibroblast proportion (c, Sample 9), FN1 expression (g, Sample 9)."),
        ("Fig5d_enrichment", "Figure 5d per-sample LE/TC log2 fold change of mean deconvolution proportion."),
        ("Fig5e_methods", "Figure 5e number of samples enriched in the TC or the LE per cell type under CARD, RCTD and FlashDeconv."),
        ("Fig5f_cellchat", "Figure 5f all 105 Fibroblast->Cancer CellChat interactions (17 pathways); the panel shows the 12 with the highest communication probability (column prob)."),
        ("Fig5h_morans", "Figure 5h and text: Moran's I of every tested gene in all 12 sections; the panel shows the eight TC and LE target genes in each section and their mean."),
        ("Fig5h_marker_genes", "Text: Moran's I and rank of the eight TC and LE target genes in Sample 1 (rows with source_category moranI_sample1), and the consensus TC and LE gene lists named in the text."),
        ("Fig5h_DE_all_genes", "TC versus LE differential expression per sample underlying the consensus gene lists of Fig5h_marker_genes."),
        ("Fig6_spatial_maps", "Figure 6a-b per-spot tumor-cell proportion, tumor class, CNV score and CNV cluster."),
        ("Fig6cd_summary", "Figure 6c-d per-patient cell type composition, tumor burden and CNV score."),
        ("Fig6ef_svg_results", "Figure 6e Moran's I and rank of all 19,180 genes of P3, with CNV-cluster and cell type marker flags."),
        ("Fig6f_cnv_vs_background", "Figure 6f Moran's I of the 55 CNV-cluster marker genes and the other 19,125 genes of P3 (drawn_as_point marks the random subset of 200 other genes drawn as points)."),
        ("Fig6f_effect_size", "Figure 6f two-sided Mann-Whitney test and Cliff's delta with 95% CI (55 CNV-cluster markers versus 19,125 other genes)."),
    ]
]


def source_data_sheets() -> list[tuple[str, pd.DataFrame, str, str]]:
    sheets: list[tuple[str, pd.DataFrame, str, str]] = []

    notes = pd.DataFrame(
        [
            {
                "item": "Figure 1a,c",
                "note": "Conceptual schematics; no quantitative plotted source data. Panels b and d are in Fig1b_configurations, Fig1b_parameters and Fig1d_categories.",
            },
            {
                "item": "Supplementary Figure 1",
                "note": "Sheets SuppFig1a_tool_selection, SuppFig1b_param_concordance, SuppFig1b_tool_consistency, SuppFig1c_runs_completed and SuppFig1d_pairwise_concordance; trial-level records are in SuppFig1ab_sens_trials, SuppFig1ab_sens_summary, SuppFig1ab_cross_system and SuppFig1cd_e2e_summary.",
            },
            {
                "item": "Figure 5 H&E backgrounds",
                "note": "Histology image files are figure image sources; plotted spot coordinates and quantitative overlays are provided in Fig5_spatial_maps.",
            },
            {
                "item": "Figure 6 spatial maps",
                "note": "Per-spot coordinates, tumor fractions, CNV scores, and CNV subclone labels are provided in Fig6_spatial_maps.",
            },
        ]
    )
    sheets.append(("README", notes, "generated", "Notes for source-data workbook."))

    for name, source, description in FIGURE_SHEETS:
        path = require_path(SOURCE_DIR / f"{name}.csv")
        # round_trip parsing reads every float of the figure scripts' CSV files bit-identically
        sheets.append((name, pd.read_csv(path, float_precision="round_trip"), source, description))

    for idx, suffix in [
        (1, "Effect_Sizes.csv"),
        (2, "Integrated_Methods.csv"),
        (3, "Test_Scenarios.csv"),
        (4, "AI_Agent_Comparison.csv"),
        (5, "Analysis_Paradigm_Comparison.csv"),
        (6, "Representative_Failure_Cases.csv"),
        (7, "Deconvolution_Method_Concordance.csv"),
        (9, "Platform_Compatibility.csv"),
    ]:
        filename = f"Supplementary_Table_{idx}_{suffix}"
        path = require_path(SUPP_TABLE_DIR / filename)
        sheets.append((f"Supp_Table_{idx}", pd.read_csv(path), str(path.relative_to(PAPER_DIR)), f"Supplementary Table {idx}."))

    return sheets


def write_source_data() -> list[Path]:
    SOURCE_DIR.mkdir(parents=True, exist_ok=True)
    sheets = source_data_sheets()
    figure_sheets = {name for name, _, _ in FIGURE_SHEETS}

    metadata_rows = []
    used_names: set[str] = set()
    source_csv_paths: list[Path] = []

    workbook = PAPER_DIR / "source_data.xlsx"
    with pd.ExcelWriter(workbook, engine="openpyxl") as writer:
        for requested_name, df, source, description in sheets:
            if len(df) >= EXCEL_ROW_LIMIT:
                raise ValueError(f"{requested_name} has {len(df)} rows, exceeding Excel row limit")

            name = sheet_name(requested_name, used_names)
            metadata_rows.append(
                {
                    "sheet": name,
                    "rows": len(df),
                    "columns": len(df.columns),
                    "source": source,
                    "description": description,
                }
            )
            out_csv = SOURCE_DIR / f"{name}.csv"
            if name not in figure_sheets:  # the figure sheets are written by the figure scripts
                write_csv(out_csv, df)
            source_csv_paths.append(out_csv)
            df.to_excel(writer, sheet_name=name, index=False)

        metadata = pd.DataFrame(metadata_rows)
        metadata_name = sheet_name("Index", used_names)
        metadata.to_excel(writer, sheet_name=metadata_name, index=False)
        index_csv = SOURCE_DIR / f"{metadata_name}.csv"
        write_csv(index_csv, metadata)
        source_csv_paths.append(index_csv)

    # A CSV file without an entry in FIGURE_SHEETS is a new sheet that needs a description, or the old file of a
    # renamed sheet that should be deleted.
    collected = {path.name for path in source_csv_paths}
    unknown = sorted(path.name for path in SOURCE_DIR.glob("*.csv") if path.name not in collected)
    if unknown:
        raise ValueError(f"source_data/ holds CSV files that are not in FIGURE_SHEETS: {', '.join(unknown)}")

    zip_path = PAPER_DIR / "source_data.zip"
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for path in source_csv_paths:
            zf.write(path, arcname=path.relative_to(PAPER_DIR))

    return [workbook, zip_path, *source_csv_paths]


def main() -> None:
    supplementary_outputs = write_supplementary_tables()
    source_outputs = write_source_data()
    print("Supplementary outputs:")
    for path in supplementary_outputs:
        print(f"  {path.relative_to(PAPER_DIR)}")
    print("Source data outputs:")
    for path in source_outputs[:2]:
        print(f"  {path.relative_to(PAPER_DIR)}")
    print(f"  source_data/*.csv ({len(source_outputs) - 2} files)")


if __name__ == "__main__":
    main()
