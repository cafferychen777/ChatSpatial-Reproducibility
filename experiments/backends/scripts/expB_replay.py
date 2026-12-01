#!/usr/bin/env python3
"""Experiment B, item 4: LLM-free replay of every recorded ChatSpatial tool call.

Comparison rules (written 2026-10-08, before any replay was executed)
=====================================================================

What is replayed
----------------
Every ChatSpatial tool call that an LLM selected during the manuscript
experiments and that ChatSpatial then executed. The recorded tool name and
recorded parameter dictionary are passed to the current ChatSpatial tool
function (no LLM, no prompt) on the same input file, prepared exactly as the
original experiment script prepared it (same fresh read or copy, same
``var_names_make_unique``, same scanpy pre-step where the script had one, same
data ids and reference handling). Competitor agents (STAgent, SpatialAgent) are
code-generating systems and are out of scope.

Effective parameters. The manuscript-era schema (ChatSpatial 1.2.x) silently
ignored unknown keys; the current schema forbids them. The executed call was
therefore the recorded dictionary minus keys that are not schema fields, and
that is what is replayed (dropped keys are listed in ``note``). Recorded
validation paths are kept: direct validation first, then the alias remapping
(``remap_params``) that the ablation and case-study scripts applied. Defaults
for unspecified parameters come from the current package.

Identical recorded calls on the same input (same tool, same validated
parameters, same input file) are executed once; the single replay output is
compared with every stored original output, so N counts every recorded call.

What counts as "reproduced exactly"
-----------------------------------
* Spatial-domain labels (identify_spatial_domains): the replayed labels must
  define the identical partition of the identical set of spots/beads (every
  original domain maps to exactly one replayed domain and vice versa; ARI = 1
  exactly). Raw label strings need not be identical; whether they are is
  reported in ``note`` (raw_identical=True/False). Metric: ARI.
* Ranked gene / feature lists (find_spatial_genes top-100 or top-200,
  analyze_spatial_statistics top features, analyze_cell_communication top
  pairs): the same elements in the same order and the same length.
  Metric: Jaccard of the sets (order is checked separately).
* Numeric matrices (deconvolution cell-type proportions): same spots, same
  cell types, and max |replayed - original| <= 1e-6 (absolute). The maximum
  absolute deviation actually observed is reported, including when it is 0.
* Figures are excluded; no visualization call has a stored numeric artifact.

Excluded from N (reported separately)
-------------------------------------
* Calls whose original execution ended in an explicit error. Replay must
  raise the same exception class (message prefix shown). The
  ``cell2location`` DependencyError calls were caused by the package being
  absent in the original environment; they are replayed with
  ``cell2location`` made unimportable in-process to emulate that environment.
* Calls that executed successfully but whose output was never stored
  (H2H T5 Track B deconvolution: the original saver only matched the tool name
  ``deconvolve_spatial_data`` and stored nothing for ``deconvolve_data``).
* Recorded LLM responses that never became a tool call (failed parsing or
  schema validation; invocation-only experiments: ablation/invocation,
  prompt sensitivity, determinism, cross-system). For the ablation and case
  study logs, whether the current schema reaches the same accept/reject
  decision is reported as a side count.

Versions
--------
Original runs: 2026-05-01 to 2026-05-04, ChatSpatial 1.2.x (repository commits
42d1b4f..02555e7, between tags v1.2.3 and v1.2.6) with the original SpaGCN
1.2.7 (Louvain) backend. Replay: current checkout (``chatspatial.__version__``)
with the current environment, plus SpaGCN 1.2.7 / louvain 0.8.2 /
igraph 0.11 / leidenalg 0.10 from ``--overlay`` (the same backend pins as the
reproduction image in ``reproducibility/Dockerfile``). Differences are
diagnosed as version change, nondeterminism, or missing seeds.

Addendum (2026-10-08, after the first current-version executions showed that
1.5.4 rejects some recorded inputs with new explicit precondition errors):
every call is replayed twice with the same rules and the same overlay,
(1) with the manuscript-era package tree, ``git archive 02555e7 chatspatial``
(version 1.2.6; ``--package-root``, tag ``v126``), which is the software that
produced the recorded outputs, and (2) with the installed current package
(tag ``current``). Run (1) answers whether the recorded calls reproduce;
run (2) measures drift introduced by later releases.

Usage
-----
    python expB_replay.py --sources dlpfc,e2e        # execute (cached, resumable)
    python expB_replay.py --compare-only             # assemble CSV + summary
"""

from __future__ import annotations

import argparse
import ast
import asyncio
import contextlib
import hashlib
import json
import os
import platform
import sys
import time
import traceback
from collections import defaultdict
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
PAPER = SCRIPT_DIR.parent
# EXPB_REPO / EXPB_PAPER_DATA / EXPB_CODE_DATA relocate the inputs (e.g. on a
# cluster); stored-output paths recorded under RECORDED_REPO are remapped.
REPO = Path(os.environ.get("EXPB_REPO", PAPER.parent))
DATA = Path(os.environ.get("EXPB_PAPER_DATA", REPO / "paper" / "data"))
CODE_DATA = Path(os.environ.get("EXPB_CODE_DATA", REPO / "data"))
RECORDED_REPO = "$CHATSPATIAL_CODE_DIR"
OUT_DIR = DATA / "expB" / "replay"
DEFAULT_OVERLAY = OUT_DIR / "spagcn127_overlay"

TOL = 1e-6
RULES_DATE = "2026-10-08"

OSCC = CODE_DATA / "geo_data/analyzed_projects/GSE208253/processed_h5ad"
PURAM = CODE_DATA / "reference_datasets/puram_hnscc/puram_hnscc_reference.h5ad"
LYMPH = CODE_DATA / "processed_datasets/visium/human_lymph_node.h5ad"
LYMPH_CCC = CODE_DATA / "processed_datasets/visium/human_lymph_node_cellphonedb.h5ad"
H2H = DATA / "h2h_benchmark"
H2H_PLATFORM = {
    "dlpfc_151673": "Visium",
    "lymph_node": "Visium",
    "mouse_brain": "Visium",
    "breast_cancer": "Visium",
    "slideseq_cerebellum": "Slide-seq V2",
}
SOURCES = ["dlpfc", "e2e", "ablation", "casestudy", "h2h"]


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def read_jsonl(path: Path) -> list[dict]:
    with open(path) as fh:
        return [json.loads(line) for line in fh if line.strip()]


def as_obj(v):
    if isinstance(v, str):
        try:
            return json.loads(v)
        except json.JSONDecodeError:
            return ast.literal_eval(v)
    return v


# ---------------------------------------------------------------------------
# Environment: SpaGCN 1.2.7 overlay must precede every import of igraph etc.
# ---------------------------------------------------------------------------


def setup_overlay(overlay: Path | None) -> None:
    compat = REPO / "reproducibility/scripts/compat"
    paths = [str(compat)]
    if overlay is not None and overlay.is_dir():
        paths.insert(0, str(overlay))
    for p in reversed(paths):
        sys.path.insert(0, p)
    os.environ["PYTHONPATH"] = os.pathsep.join(
        paths + [p for p in os.environ.get("PYTHONPATH", "").split(os.pathsep) if p]
    )
    import sitecustomize  # noqa: F401  (restores scipy .A for SpaGCN 1.2.7)
    # rpy2 keeps its conversion rules in a ContextVar that is set when
    # rpy2.robjects is first imported. Importing it here, in the main thread,
    # keeps the rules visible to the 1.2.6 CARD wrapper, which otherwise first
    # imports rpy2 inside a worker thread with current rpy2 3.5.17.
    with contextlib.suppress(Exception):
        import rpy2.robjects  # noqa: F401


# ---------------------------------------------------------------------------
# Parameter handling
# ---------------------------------------------------------------------------


def param_classes() -> dict:
    from chatspatial.models.data import (
        CellCommunicationParameters,
        DeconvolutionParameters,
        SpatialDomainParameters,
        SpatialStatisticsParameters,
        SpatialVariableGenesParameters,
    )

    return {
        "identify_spatial_domains": SpatialDomainParameters,
        "find_spatial_genes": SpatialVariableGenesParameters,
        "analyze_spatial_statistics": SpatialStatisticsParameters,
        "analyze_cell_communication": CellCommunicationParameters,
        "deconvolve_data": DeconvolutionParameters,
    }


def tool_functions() -> dict:
    from chatspatial.tools.cell_communication import analyze_cell_communication
    from chatspatial.tools.deconvolution import deconvolve_spatial_data
    from chatspatial.tools.spatial_domains import identify_spatial_domains
    from chatspatial.tools.spatial_genes import identify_spatial_genes
    from chatspatial.tools.spatial_statistics import analyze_spatial_statistics

    return {
        "identify_spatial_domains": identify_spatial_domains,
        "find_spatial_genes": identify_spatial_genes,
        "analyze_spatial_statistics": analyze_spatial_statistics,
        "analyze_cell_communication": analyze_cell_communication,
        "deconvolve_data": deconvolve_spatial_data,
    }


def validate(cls, raw: dict):
    """Validate as the 1.2.x schema did: unknown keys ignored (and reported)."""
    fields = set(cls.model_fields)
    for f in cls.model_fields.values():
        if f.alias:
            fields.add(f.alias)
    dropped = sorted(k for k in raw if k not in fields)
    kept = {k: v for k, v in raw.items() if k in fields}
    return cls(**kept), dropped


def effective_params(tool: str, raw: dict, allow_remap: bool):
    """Return (params, dropped_keys, path) or raise the validation error."""
    cls = param_classes()[tool]
    try:
        p, dropped = validate(cls, raw)
        return p, dropped, "direct"
    except Exception:
        if not allow_remap:
            raise
    from ablation_e2e import remap_params

    p, dropped = validate(cls, remap_params(tool, raw))
    return p, dropped, "remapped"


def canonical(params) -> str:
    return json.dumps(params.model_dump(mode="json"), sort_keys=True, default=str)


# ---------------------------------------------------------------------------
# Inventory: one entry per recorded ChatSpatial call
# ---------------------------------------------------------------------------
# Each call: source, call_id, tool, raw_params, dataset, status in
# {"ok", "error", "no_output", "not_executed"}, stored (loader spec), expected
# error, and the context needed to execute it.


def inv_dlpfc() -> list[dict]:
    calls = []
    for r in read_jsonl(DATA / "dlpfc_benchmark/dlpfc_benchmark_raw.jsonl"):
        if r["system"] != "chatspatial":
            continue
        sid = str(r["sample_id"])
        outs = as_obj(r["output_files"])
        calls.append(
            dict(
                source="dlpfc",
                call_id=f"{sid}|rep{r['rep']}",
                tool=r["invoked_tool"],
                raw_params=as_obj(r["parsed_params"]),
                dataset=f"dlpfc_benchmark/samples/{sid}.h5ad",
                input=str(DATA / f"dlpfc_benchmark/samples/{sid}.h5ad"),
                status="ok" if r["success"] else "error",
                stored=dict(kind="h5ad_obs", path=outs[0], key=r["domain_key"]),
                ctx="bench",
            )
        )
    return calls


def inv_e2e() -> list[dict]:
    calls = []
    for r in read_jsonl(DATA / "e2e_benchmark/e2e_benchmark_raw.jsonl"):
        if r["system"] != "chatspatial":
            continue
        task = r["task_id"]
        path = LYMPH_CCC if task == "cell_communication" else LYMPH
        outs = as_obj(r.get("output_files") or "[]")
        if r["invoked_tool"] == "identify_spatial_domains":
            stored = dict(kind="h5ad_obs", path=outs[0], key=r["domain_key"])
        elif r["invoked_tool"] == "find_spatial_genes":
            stored = dict(kind="csv_col", path=outs[0], col="gene")
        else:
            stored = dict(kind="inline", value=as_obj(r["lr_pairs"]))
        calls.append(
            dict(
                source="e2e",
                call_id=f"{task}|rep{r['rep']}",
                tool=r["invoked_tool"],
                raw_params=as_obj(r["parsed_params"]),
                dataset=str(path.relative_to(REPO)),
                input=str(path),
                status="ok" if r["success"] else "error",
                stored=stored,
                ctx="bench",
                top_n=100 if task == "svg_detection" else 50,
            )
        )
    return calls


def inv_ablation() -> list[dict]:
    calls = []
    for r in read_jsonl(DATA / "ablation/e2e/ablation_e2e_raw.jsonl"):
        valid = r["tier1_valid"] or r["tier2_valid"]
        if not valid:
            status = "not_executed"
        elif r["exec_success"]:
            status = "ok"
        else:
            status = "error"
        task = r["task_id"]
        calls.append(
            dict(
                source="ablation",
                call_id=r["trial_key"],
                tool=r["canonical_tool"],
                raw_params=json.loads(r["raw_params"]) if r["raw_params"] else {},
                dataset="GSE208253 s1_processed.h5ad (+ Puram reference)",
                input=str(OSCC / "s1_processed.h5ad"),
                status=status,
                recorded_valid=valid,
                expected_error=r["exec_error"],
                stored=dict(kind="artifact_json", path=r["artifact_path"], task=task),
                ctx="ablation",
                data_id="oscc_s1",
                top_n=200,
            )
        )
    return calls


def inv_casestudy() -> list[dict]:
    calls = []
    for r in read_jsonl(
        DATA / "casestudy_reproducibility/casestudy_repro_raw.jsonl"
    ):
        valid = r["tier1_valid"] or r["tier2_valid"]
        status = "ok" if r["exec_success"] else ("error" if valid else "not_executed")
        sid = r["sample_id"]
        calls.append(
            dict(
                source="casestudy",
                call_id=r["trial_key"],
                tool=r["canonical_tool"],
                raw_params=json.loads(r["raw_params"]) if r["raw_params"] else {},
                dataset=f"GSE208253 {sid[-2:]}_processed.h5ad (+ Puram reference)",
                input=str(OSCC / f"{sid[-2:]}_processed.h5ad"),
                status=status,
                recorded_valid=valid,
                expected_error=r["exec_error"],
                stored=dict(
                    kind="artifact_json", path=r["artifact_path"], task="deconvolution"
                ),
                ctx="ablation",
                data_id=sid,
            )
        )
    return calls


def inv_h2h() -> list[dict]:
    calls = []
    for r in read_jsonl(H2H / "h2h_benchmark_raw.jsonl"):
        if r["system"] != "chatspatial":
            continue
        ds, task, track = r["dataset_id"], r["task_id"], r["track"]
        trial = f"{ds}__{task}__{track}__chatspatial__rep{r['rep']}"
        odir = H2H / "outputs" / trial
        tool = r["invoked_tool"]
        stored, status = None, "ok" if r["success"] else "error"
        if not r["success"]:
            pass
        elif tool == "identify_spatial_domains":
            stored = dict(kind="label_csv", path=str(odir / "domain_labels.csv"))
        elif tool == "find_spatial_genes":
            stored = dict(kind="csv_col", path=str(odir / "svg_results.csv"), col="gene")
        elif tool == "analyze_spatial_statistics":
            f = "morans_ranking.csv" if task == "T3" else "svg_results.csv"
            stored = dict(kind="csv_col", path=str(odir / f), col="gene")
        elif tool == "analyze_cell_communication":
            stored = dict(kind="inline", value=as_obj(r["lr_pairs"]))
        else:  # deconvolve_data: original saver stored nothing
            status = "no_output"
        calls.append(
            dict(
                source="h2h",
                call_id=f"{ds}|{task}|{track}|rep{r['rep']}",
                tool=tool,
                raw_params=as_obj(r["parsed_params"]),
                dataset=f"h2h_benchmark/datasets/{ds}.h5ad",
                input=str(H2H / "datasets" / f"{ds}.h5ad"),
                status=status,
                expected_error=r.get("error", ""),
                stored=stored,
                ctx="bench",
                ctx_type=H2H_PLATFORM[ds].lower().replace("-", "").replace(" ", ""),
                reference=(
                    str(H2H / "references" / f"{ds}_reference.h5ad")
                    if task == "T5"
                    else None
                ),
                top_n=100,
            )
        )
    return calls


INVENTORY = {
    "dlpfc": inv_dlpfc,
    "e2e": inv_e2e,
    "ablation": inv_ablation,
    "casestudy": inv_casestudy,
    "h2h": inv_h2h,
}


def resolve(call: dict) -> None:
    """Attach effective params and the execution group key to a call."""
    call["dropped"], call["validation"], call["now_valid"] = [], "", False
    if call["tool"] not in param_classes():
        call["group"] = None
        return
    raw = dict(call["raw_params"] or {})
    if call.get("reference"):
        raw["reference_data_id"] = "ref_1"  # what h2h_benchmark.py substituted
    try:
        p, dropped, path = effective_params(
            call["tool"], raw, allow_remap=call["source"] in ("ablation", "casestudy")
        )
    except Exception as e:
        call["group"] = None
        call["validation"] = f"current schema rejects: {str(e).splitlines()[0][:160]}"
        return
    call["params"], call["dropped"], call["validation"] = p, dropped, path
    call["now_valid"] = True
    if call["status"] == "not_executed":
        call["group"] = None
        return
    key = json.dumps(
        [call["source"], call["input"], call["tool"], canonical(p)], sort_keys=True
    )
    call["group"] = hashlib.sha1(key.encode()).hexdigest()[:16]


# ---------------------------------------------------------------------------
# Execution
# ---------------------------------------------------------------------------


class Ctx:
    """Minimal ToolContext, identical in behaviour to the experiment scripts'."""

    def __init__(self, datasets, dtype="visium"):
        self._datasets, self._type = datasets, dtype

    async def get_adata(self, data_id):
        if data_id not in self._datasets:
            raise ValueError(
                f"Dataset '{data_id}' not found. Available: {list(self._datasets)}"
            )
        return self._datasets[data_id]

    async def get_dataset_info(self, data_id):
        return {"adata": self._datasets[data_id], "name": data_id, "type": self._type}

    async def set_adata(self, data_id, adata):
        self._datasets[data_id] = adata

    async def add_dataset(self, adata, prefix="data", name=None, metadata=None):
        new_id = f"{prefix}_{len(self._datasets)}"
        self._datasets[new_id] = adata
        return new_id

    async def info(self, msg):
        pass

    async def warning(self, msg):
        pass

    async def error(self, msg):
        pass

    def debug(self, msg):
        pass

    def log_config(self, title, config):
        pass


_CACHE: dict[str, object] = {}


def oscc_prepared(path: str):
    """OSCC sample prepared as ablation_e2e.py / casestudy_reproducibility.py."""
    if path not in _CACHE:
        import anndata as ad
        import scanpy as sc

        adata = ad.read_h5ad(path)
        if "highly_variable" not in adata.var.columns:
            sc.pp.normalize_total(adata, target_sum=1e4)
            sc.pp.log1p(adata)
            adata.raw = adata
            sc.pp.highly_variable_genes(adata, n_top_genes=2000)
            sc.pp.pca(adata)
            sc.pp.neighbors(adata)
        elif "connectivities" not in adata.obsp:
            sc.pp.neighbors(adata)
        _CACHE[path] = adata
    return _CACHE[path]


def puram():
    if "puram" not in _CACHE:
        import anndata as ad

        _CACHE["puram"] = ad.read_h5ad(PURAM)
    return _CACHE["puram"]


@contextlib.contextmanager
def block_module(name: str):
    saved = {k: v for k, v in sys.modules.items() if k == name or k.startswith(name + ".")}
    for k in saved:
        del sys.modules[k]
    sys.modules[name] = None
    try:
        yield
    finally:
        del sys.modules[name]
        sys.modules.update(saved)


async def execute(call: dict) -> dict:
    """Run one call; return a serialisable output dict."""
    import anndata as ad
    import numpy as np
    import pandas as pd

    tool, params = call["tool"], call["params"].model_copy(deep=True)
    func = tool_functions()[tool]
    if call["ctx"] == "ablation":
        data_id = call["data_id"]
        datasets = {data_id: oscc_prepared(call["input"]).copy()}
        if tool == "deconvolve_data":
            datasets["puram_ref"] = puram().copy()
        ctx = Ctx(datasets, "visium")
    else:
        data_id = "bench_data"
        adata = ad.read_h5ad(call["input"])
        adata.var_names_make_unique()
        datasets = {data_id: adata}
        if call.get("reference"):
            ref = ad.read_h5ad(call["reference"])
            datasets[f"ref_{len(datasets)}"] = ref
        ctx = Ctx(datasets, call.get("ctx_type", "visium"))

    res = await func(data_id, ctx, params)
    out_adata = await ctx.get_adata(data_id)
    top_n = call.get("top_n")
    if tool == "identify_spatial_domains":
        return {
            "kind": "labels",
            "obs_names": out_adata.obs_names.tolist(),
            "labels": out_adata.obs[res.domain_key].astype(str).tolist(),
            "domain_key": res.domain_key,
        }
    if tool == "find_spatial_genes":
        return {"kind": "list", "value": list(res.spatial_genes[:top_n])}
    if tool == "analyze_spatial_statistics":
        return {"kind": "list", "value": list(res.top_features)}
    if tool == "analyze_cell_communication":
        return {"kind": "list", "value": list(res.top_lr_pairs[:top_n])}
    if tool == "deconvolve_data":
        props = out_adata.obsm[res.proportions_key]
        if isinstance(props, pd.DataFrame):
            cols, vals = props.columns.tolist(), props.values
        else:
            cols, vals = list(res.cell_types), np.asarray(props)
        return {
            "kind": "matrix",
            "columns": [str(c) for c in cols],
            "values": np.asarray(vals, dtype=float).tolist(),
        }
    raise ValueError(tool)


def run_group(call: dict, expect_error: bool) -> dict:
    t0 = time.time()
    try:
        if expect_error and "cell2location" in (call.get("expected_error") or ""):
            with block_module("cell2location"):
                out = asyncio.run(execute(call))
        else:
            out = asyncio.run(execute(call))
        out["error"] = None
    except Exception as e:
        out = {
            "kind": "error",
            "error": f"{type(e).__name__}: {str(e)[:400]}",
            "error_type": type(e).__name__,
            "traceback": traceback.format_exc()[-1500:],
        }
    out["seconds"] = round(time.time() - t0, 1)
    return out


def execute_source(source: str, cache_dir: Path, force: bool) -> None:
    calls = INVENTORY[source]()
    for c in calls:
        resolve(c)
    groups: dict[str, list[dict]] = defaultdict(list)
    for c in calls:
        if c["group"] and c["status"] in ("ok", "error"):
            groups[c["group"]].append(c)
    # Error reproductions first (the cell2location block must precede any
    # successful import of that package in this process).
    order = sorted(groups, key=lambda g: (groups[g][0]["status"] != "error", g))
    log(f"[{source}] {len(calls)} recorded calls -> {len(groups)} distinct executions")
    for i, g in enumerate(order, 1):
        path = cache_dir / f"{source}_{g}.json"
        members = groups[g]
        c0 = members[0]
        if path.exists() and not force:
            log(f"[{source}] {i}/{len(order)} {g} cached")
            continue
        log(
            f"[{source}] {i}/{len(order)} {g} {c0['tool']} "
            f"{json.dumps(c0['params'].model_dump(mode='json', exclude_defaults=True))[:160]} "
            f"on {Path(c0['input']).name} ({len(members)} recorded calls, "
            f"status {c0['status']})"
        )
        out = run_group(c0, expect_error=c0["status"] == "error")
        out["group"] = g
        path.write_text(json.dumps(out))
        log(
            f"[{source}]    -> {out.get('error') or out['kind']} in {out['seconds']}s"
        )


# ---------------------------------------------------------------------------
# Stored outputs and comparison
# ---------------------------------------------------------------------------


def local_path(p: str) -> str:
    """Map a recorded absolute path onto the current DATA location."""
    rec = RECORDED_REPO + "/paper/data/"
    return str(DATA / p[len(rec):]) if p.startswith(rec) else p


def load_stored(spec: dict):
    import pandas as pd

    kind = spec["kind"]
    if "path" in spec:
        spec = dict(spec, path=local_path(spec["path"]))
    if kind == "h5ad_obs":
        import anndata as ad
        import h5py

        with h5py.File(spec["path"], "r") as f:
            obs = ad.io.read_elem(f["obs"])
        return {
            "kind": "labels",
            "obs_names": obs.index.astype(str).tolist(),
            "labels": obs[spec["key"]].astype(str).tolist(),
        }
    if kind == "label_csv":
        df = pd.read_csv(spec["path"], dtype=str)
        return {
            "kind": "labels",
            "obs_names": df["barcode"].tolist(),
            "labels": df["label"].tolist(),
        }
    if kind == "csv_col":
        df = pd.read_csv(spec["path"], dtype=str, keep_default_na=False)
        return {"kind": "list", "value": df[spec["col"]].tolist()}
    if kind == "inline":
        return {"kind": "list", "value": [str(v) for v in spec["value"]]}
    if kind == "artifact_json":
        a = json.loads(Path(spec["path"]).read_text())
        if spec["task"] == "spatial_domains":
            return {"kind": "labels", "obs_names": None,
                    "labels": [str(v) for v in a["domain_labels"]]}
        if spec["task"] == "svg_detection":
            return {"kind": "list", "value": list(a["spatial_genes"])}
        return {"kind": "matrix", "columns": [str(c) for c in a["cell_types"]],
                "values": a["proportions"]}
    raise ValueError(kind)


def compare(stored: dict, new: dict) -> tuple[str, float, bool, str]:
    """Return (metric, value, reproduced_exactly, note)."""
    import numpy as np
    import pandas as pd

    if new.get("error"):
        return "error", float("nan"), False, f"replay raised {new['error'][:200]}"
    if stored["kind"] != new["kind"]:
        return "kind", float("nan"), False, f"kind {stored['kind']} vs {new['kind']}"
    if stored["kind"] == "labels":
        from sklearn.metrics import adjusted_rand_score

        old = pd.Series(stored["labels"], index=stored["obs_names"] or new["obs_names"])
        rep = pd.Series(new["labels"], index=new["obs_names"])
        if len(old) != len(rep) or set(old.index) != set(rep.index):
            return "ARI", float("nan"), False, (
                f"spot sets differ ({len(old)} vs {len(rep)})"
            )
        rep = rep.loc[old.index]
        ari = float(adjusted_rand_score(old.values, rep.values))
        ct = pd.crosstab(old.values, rep.values)
        bijective = bool(((ct > 0).sum(1) == 1).all() and ((ct > 0).sum(0) == 1).all())
        raw = bool((old.values == rep.values).all())
        return "ARI", ari, bijective, (
            f"raw_identical={raw}; n_domains {old.nunique()} vs {rep.nunique()}"
        )
    if stored["kind"] == "list":
        a, b = list(stored["value"]), list(new["value"])
        jac = len(set(a) & set(b)) / max(1, len(set(a) | set(b)))
        same = a == b
        note = f"len {len(a)} vs {len(b)}"
        if not same:
            first = next(
                (i for i, (x, y) in enumerate(zip(a, b)) if x != y), min(len(a), len(b))
            )
            note += f"; first difference at rank {first + 1}; order_identical=False"
        return "Jaccard", jac, same, note
    old = pd.DataFrame(stored["values"], columns=stored["columns"])
    rep = pd.DataFrame(new["values"], columns=new["columns"])
    if set(old.columns) != set(rep.columns) or old.shape != rep.shape:
        return "max_abs_diff", float("nan"), False, (
            f"shape/columns differ {old.shape} vs {rep.shape}"
        )
    dev = float(np.abs(rep[old.columns].to_numpy() - old.to_numpy()).max())
    return "max_abs_diff", dev, dev <= TOL, f"bitwise_identical={dev == 0.0}"


def compare_all(cache_dir: Path, sources: list[str], version: str):
    import numpy as np
    import pandas as pd

    rows, err_rows, side, first_stored = [], [], [], {}
    for source in sources:
        calls = INVENTORY[source]()
        for c in calls:
            resolve(c)
        for c in calls:
            base = dict(
                source=source,
                call_id=c["call_id"],
                tool=c["tool"],
                method=(
                    getattr(c.get("params"), "method", None)
                    or getattr(c.get("params"), "analysis_type", None)
                    or ""
                ),
                params=json.dumps(c["raw_params"], sort_keys=True)[:300],
                dataset=c["dataset"],
            )
            if c["status"] == "not_executed":
                # Side count: does the current schema reach the same decision?
                side.append(dict(source=source, recorded_valid=False,
                                 now_valid=c["now_valid"]))
                continue
            if source in ("ablation", "casestudy"):
                side.append(dict(source=source, recorded_valid=True,
                                 now_valid=c["now_valid"]))
            new = None
            if c["group"]:
                p = cache_dir / f"{source}_{c['group']}.json"
                if p.exists():
                    new = json.loads(p.read_text())
            dropped = f"dropped keys {c['dropped']}; " if c["dropped"] else ""
            if c["status"] == "no_output":
                rows.append(dict(base, in_N=False, comparison_metric="", value=np.nan,
                                 reproduced_exactly=None,
                                 note="original output not stored (excluded from N)"))
                continue
            if c["status"] == "error":
                exp = c.get("expected_error") or ""
                if new is None:
                    got, same = "not replayed", False
                else:
                    got = new.get("error") or "no error (call succeeded)"
                    exp_type = exp.split(":")[0].replace("execution_error", "").strip()
                    if exp.startswith("execution_error:"):
                        exp_type = exp.split(":")[1]
                    same = bool(new.get("error")) and new.get("error_type") == exp_type
                err_rows.append(dict(base, in_N=False, comparison_metric="same_error",
                                     value=np.nan, reproduced_exactly=same,
                                     note=f"{dropped}recorded: {exp[:120]} | replay: {got[:160]}"))
                continue
            # status ok
            if new is None:
                why = c["validation"] or "not executed in this run"
                rows.append(dict(base, in_N=True, comparison_metric="", value=np.nan,
                                 reproduced_exactly=False, note=f"{dropped}{why}"))
                continue
            stored = load_stored(c["stored"])
            metric, val, same, note = compare(stored, new)
            # Were the original outputs of this identical call identical to
            # each other? (distinguishes original nondeterminism from drift)
            first = first_stored.setdefault(c["group"], stored)
            orig_same = compare(first, dict(stored, error=None))[2]
            rows.append(dict(base, in_N=True, comparison_metric=metric, value=val,
                             reproduced_exactly=bool(same), group=c["group"],
                             same_as_first_original=bool(orig_same),
                             note=f"{dropped}{note}; replay {new['seconds']}s"))
    df = pd.DataFrame(rows + err_rows)
    lines = [f"=== Replay with ChatSpatial {version} ===", ""]
    main = df[df.in_N == True]  # noqa: E712
    table = []
    for source in sources:
        s_all = df[df.source == source]
        s = main[main.source == source]
        n_exec = s_all[s_all.comparison_metric.astype(str) != ""]
        devs = []
        for metric, grp in s.groupby("comparison_metric"):
            v = pd.to_numeric(grp.value, errors="coerce")
            if metric == "max_abs_diff":
                devs.append(f"max|diff|={v.max():.3g}")
            elif metric == "ARI":
                devs.append(f"min ARI={v.min():.4f}")
            elif metric == "Jaccard":
                devs.append(f"min Jaccard={v.min():.3f}")
        e = df[(df.source == source) & (df.comparison_metric == "same_error")]
        table.append(dict(
            source=source,
            N_recorded=len(s_all) + sum(1 for x in side if x["source"] == source and not x["recorded_valid"]),
            N_stored_output=len(s),
            N_replayed=int(s.comparison_metric.astype(str).ne("").sum()),
            n_exact=int(s.reproduced_exactly.sum()),
            max_deviation="; ".join(devs),
            errors_same=f"{int(e.reproduced_exactly.sum())}/{len(e)}" if len(e) else "",
            no_output=int((s_all.in_N == False).sum() - len(e)),  # noqa: E712
        ))
    t = pd.DataFrame(table)
    with pd.option_context("display.width", 250, "display.max_colwidth", 80):
        lines.append(t.to_string(index=False))
    n, N = int(main.reproduced_exactly.sum()), len(main)
    lines += ["", f"OVERALL: {n} of {N} ({100 * n / max(N, 1):.1f}%) reproduced exactly."]
    if side:
        sd = pd.DataFrame(side)
        agree = int((sd.recorded_valid == sd.now_valid).sum())
        lines.append(
            f"Side count (ablation + case study): the {version} schema reaches the recorded "
            f"accept/reject decision for {agree}/{len(sd)} recorded LLM responses "
            "(validation as in the original scripts, i.e. unknown keys ignored)."
        )
    lines += ["", "Per distinct execution (calls with identical tool+validated params+input):",
              "  source | tool/method | input | n_calls | n_exact | originals mutually "
              "identical | value range | example note"]
    for (src, g), grp in main.groupby(["source", "group"], sort=False):
        v = pd.to_numeric(grp.value, errors="coerce")
        r0 = grp.iloc[0]
        lines.append(
            f"  {src} | {r0.tool}/{r0.method} | {Path(str(r0.dataset)).name[:40]} | "
            f"{len(grp)} | {int(grp.reproduced_exactly.sum())} | "
            f"{int(grp.same_as_first_original.sum())}/{len(grp)} | "
            f"{r0.comparison_metric} {v.min():.4g}..{v.max():.4g} | {str(r0.note)[:150]}"
        )
    unexec = main[main.group.isna()]
    for _, r in unexec.iterrows():
        lines.append(f"  {r.source} {r.call_id}: not executed: {r.note[:150]}")
    errs = df[df.comparison_metric == "same_error"]
    if len(errs):
        lines += ["", "Explicit-error calls (excluded from N):"]
        for _, r in errs.iterrows():
            lines.append(f"  {r.source} {r.call_id}: same_error={r.reproduced_exactly}; {r.note[:220]}")
    times = [json.loads(p.read_text()).get("seconds", 0) for p in cache_dir.glob("*.json")]
    lines += ["", f"Distinct executions: {len(times)}; summed execution time "
              f"{sum(times) / 60:.1f} min"]
    return df, pd.DataFrame(table), "\n".join(lines)


def package_version(root: Path | None) -> str:
    if root is None:
        import chatspatial

        return chatspatial.__version__
    import tomllib

    with open(root / "pyproject.toml", "rb") as fh:
        return tomllib.load(fh)["project"]["version"]


HEADER = [
    "Experiment B item 4: LLM-free replay of recorded ChatSpatial tool calls",
    f"Rules written {RULES_DATE} (see expB_replay.py docstring).",
    "Exact = identical partition (labels), identical ordered list (genes/pairs), "
    f"max|diff| <= {TOL:g} (proportions).",
    f"Machine: python {platform.python_version()}, {platform.platform()}, "
    f"cpus {os.cpu_count()}; SpaGCN 1.2.7 backend from the overlay.",
    "Original runs: 2026-05-01..04, ChatSpatial 1.2.x (commits 42d1b4f..02555e7,"
    " no analysis-code changes in between), SpaGCN 1.2.7.",
    "",
]


def write_tag_report(out_dir: Path, sources: list[str], tag: str, cache_dir: Path,
                     version: str) -> None:
    df, table, text = compare_all(cache_dir, sources, version)
    df.to_csv(out_dir / f"replay_per_call_{tag}.csv", index=False)
    table.to_csv(out_dir / f"replay_table_{tag}.csv", index=False)
    (out_dir / f"replay_summary_{tag}.txt").write_text(text + "\n")
    print(text)


def merge_reports(out_dir: Path, tags: list[str]) -> None:
    """Combine per-tag reports; the first tag is the primary one."""
    import pandas as pd

    merged, texts = None, []
    for tag in tags:
        df = pd.read_csv(out_dir / f"replay_per_call_{tag}.csv")
        texts.append((out_dir / f"replay_summary_{tag}.txt").read_text())
        if merged is None:
            merged = df
        else:
            extra = df.set_index(["source", "call_id"])[
                ["value", "reproduced_exactly", "note"]
            ].add_prefix(f"{tag}_")
            merged = merged.join(extra, on=["source", "call_id"])
    merged.to_csv(out_dir / "replay_per_call.csv", index=False)
    text = "\n".join(HEADER) + "\n".join(texts)
    (out_dir / "replay_summary.txt").write_text(text)
    print(text)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--sources", default=",".join(SOURCES))
    ap.add_argument("--out", type=Path, default=OUT_DIR)
    ap.add_argument("--overlay", type=Path, default=DEFAULT_OVERLAY)
    ap.add_argument("--compare-only", action="store_true")
    ap.add_argument("--inventory", action="store_true")
    ap.add_argument("--force", action="store_true")
    ap.add_argument(
        "--package-root",
        type=Path,
        default=None,
        help="Directory holding a chatspatial/ package to replay with instead of "
        "the installed one (e.g. the manuscript-era tree from git archive).",
    )
    ap.add_argument("--tag", default="current", help="cache/report name of this run")
    ap.add_argument("--merge", default=None,
                    help="comma-separated tags to merge into the combined report")
    args = ap.parse_args(argv)
    if args.merge:
        merge_reports(args.out, [t for t in args.merge.split(",") if t])
        return 0
    setup_overlay(args.overlay)
    if args.package_root is not None:
        sys.path.insert(0, str(args.package_root.resolve()))
    sys.path.insert(0, str(REPO / "reproducibility/scripts"))
    sources = [s.strip() for s in args.sources.split(",") if s.strip()]
    cache = args.out / ("cache" if args.tag == "current" else f"cache_{args.tag}")
    cache.mkdir(parents=True, exist_ok=True)

    import chatspatial

    log(
        f"chatspatial {package_version(args.package_root)} from {chatspatial.__file__}; "
        f"overlay {args.overlay}"
    )
    if args.inventory:
        for s in sources:
            calls = INVENTORY[s]()
            for c in calls:
                resolve(c)
            st = defaultdict(int)
            for c in calls:
                st[c["status"]] += 1
            ng = len({c["group"] for c in calls if c["group"] and c["status"] in ("ok", "error")})
            rej = sum(1 for c in calls if c["status"] == "ok" and not c["group"])
            drop = sum(1 for c in calls if c["dropped"])
            log(f"{s}: {dict(st)}; distinct executions {ng}; ok-but-rejected-now {rej}; "
                f"calls with dropped keys {drop}")
        return 0
    if not args.compare_only:
        for s in sources:
            execute_source(s, cache, args.force)
        return 0
    write_tag_report(args.out, sources, args.tag, cache,
                     package_version(args.package_root))
    return 0


if __name__ == "__main__":
    sys.exit(main())
