#!/usr/bin/env python3
"""LLM-free replay of one recorded ChatSpatial head-to-head run (Fig. 2) under the ChatSpatial source on PYTHONPATH,
with the spatial-domain parameter selector switched by REPLAY_PARAM_SELECTION (expBX_rules_labelfree_2026-11-08.txt).

Identical to expBX_replay_v170.py except: every identify_spatial_domains call (agent arm) and the single call get
parameter_selection = $REPLAY_PARAM_SELECTION ("count_split" or "none"); the selector's summary is saved in
result.json (parameter_selection).

No LLM is called. The recorded tool calls are re-executed on a fresh copy of the fixture:
  chatspatial         (agent arm) every recorded tool call except visualize_data (rendering only, does not change the
                      data), in the recorded order, through the in-process MCP client exactly as the agent harness
                      (expBX_chatspatial_agent.py) called them; data_ids are remapped to the ids the new server returns.
                      Labels = last successful identify_spatial_domains call, refined labels when produced (harness rule).
  chatspatial_single  the recorded parsed_params validated with the current SpatialDomainParameters and executed once
                      with identify_spatial_domains on a fresh copy of the section (expBX_single_call.py); scored label =
                      domain_key (unrefined), refined kept as label_refined.
Writes OUT/labels.csv and OUT/result.json, and compares the new labels with the recorded labels.csv.

Usage: python expBX_replay_v170.py TASKFILE INDEX OUT_ROOT
  EXPBX_ROOT          original expBX root (as recorded)
  EXPBX_HOST_PREFIX   prefix under which the recorded tree lives on this host (geocellar mirror), default ''
"""
from __future__ import annotations

import ast
import asyncio
import json
import os
import re
import sys
import time
import traceback
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import expBX_common as C  # noqa: E402

HOSTP = os.environ.get("EXPBX_HOST_PREFIX", "")
SELECTION = os.environ["REPLAY_PARAM_SELECTION"]
assert SELECTION in ("count_split", "none"), SELECTION


def host(p) -> Path:
    return Path(HOSTP + str(p))


def as_dict(x):
    if isinstance(x, dict):
        return x
    try:
        return json.loads(x)
    except Exception:
        return ast.literal_eval(x)


def compare(new_df, rec_file: Path, cols) -> dict:
    import pandas as pd
    from sklearn.metrics import adjusted_rand_score
    out = {}
    if not rec_file.exists():
        return {"recorded_labels": False}
    rec = pd.read_csv(rec_file, index_col=0, dtype=str)
    for c in cols:
        if c in rec and c in new_df:
            a, b = rec[c], new_df[c].astype(str).reindex(rec.index)
            out[f"{c}_identical"] = bool((a.values == b.values).all())
            out[f"{c}_ari_vs_recorded"] = float(adjusted_rand_score(a.values, b.fillna("NA").values))
    return out


class BenchCtx:
    """Minimal ToolContext, identical to expBX_single_call.BenchCtx."""

    def __init__(self, datasets):
        self._datasets = datasets
        self.warnings = []

    async def get_adata(self, data_id):
        return self._datasets[data_id]

    async def get_dataset_info(self, data_id):
        return {"adata": self._datasets[data_id], "name": data_id, "type": "visium"}

    async def set_adata(self, data_id, adata):
        self._datasets[data_id] = adata

    async def add_dataset(self, adata, prefix="data", name=None, metadata=None):
        new_id = f"{prefix}_{len(self._datasets)}"
        self._datasets[new_id] = adata
        return new_id

    async def info(self, msg):
        pass

    async def warning(self, msg):
        self.warnings.append(str(msg)[:300])

    async def error(self, msg):
        pass

    def debug(self, msg):
        pass

    def log_config(self, title, config):
        pass


def replay_single(t, rd, out, result):
    import anndata as ad
    from chatspatial.models.data import SpatialDomainParameters
    from chatspatial.tools.spatial_domains import identify_spatial_domains
    rec = json.loads((rd / "result.json").read_text())
    pp = rec.get("parsed_params") or {}
    result["parsed_params"] = pp
    params = SpatialDomainParameters(**{**pp, "parameter_selection": SELECTION})
    result["method"] = params.method
    result["validated_params"] = params.model_dump(mode="json")
    adata = ad.read_h5ad(host(C.dlpfc_input(t["unit"])))
    adata.var_names_make_unique()
    ctx = BenchCtx({"bench_data": adata})
    tr = asyncio.run(identify_spatial_domains("bench_data", ctx, params))
    a2 = ctx._datasets["bench_data"]
    df = a2.obs[[tr.domain_key]].rename(columns={tr.domain_key: "label"}).astype(str)
    if getattr(tr, "refined_domain_key", None) and tr.refined_domain_key in a2.obs:
        df["label_refined"] = a2.obs[tr.refined_domain_key].astype(str).values
    df.to_csv(out / "labels.csv")
    result.update(success=True, domain_key=tr.domain_key, refined_domain_key=getattr(tr, "refined_domain_key", None),
                  n_labels=int(df["label"].nunique()), tool_warnings=ctx.warnings,
                  statistics=getattr(tr, "statistics", None), parameter_selection=getattr(tr, "parameter_selection", None))
    result["vs_recorded"] = compare(df, rd / "labels.csv", ["label", "label_refined"])


async def replay_agent_async(t, rd, out, result):
    from mcp.client import Client
    from chatspatial import server
    ev = [json.loads(l) for l in open(rd / "transcript.jsonl") if l.strip()]
    calls = [e for e in ev if e.get("event") == "tool_result"]
    result["recorded_sequence"] = [e["name"] for e in calls]
    idmap, replayed = {}, []
    async with Client(server.mcp) as mcpc:
        for e in calls:
            name = e["name"]
            if name == "visualize_data":
                continue
            inp = as_dict(e["input"])
            if "data_id" in inp:
                inp["data_id"] = idmap.get(inp["data_id"], inp["data_id"])
            if name == "identify_spatial_domains":
                p = inp.get("params") or {}
                p = json.loads(p) if isinstance(p, str) else dict(p)
                p["parameter_selection"] = SELECTION
                inp["params"] = p
            t0 = time.time()
            try:
                res = await mcpc.call_tool(name, inp)
                is_err = bool(getattr(res, "is_error", False) or getattr(res, "isError", False))
                text = "\n".join(getattr(c, "text", "[non-text]") for c in (getattr(res, "content", None) or []))
            except Exception as ex:
                is_err, text = True, f"Error executing tool {name}: {type(ex).__name__}: {ex}"
            rec_err = str(e.get("is_error")) in ("True", "true", "1")
            if name == "load_data" and not is_err:
                m_new = re.search(r'"id":\s*"([^"]+)"', text)
                m_old = re.search(r'"id":\s*"([^"]+)"', e.get("result_text") or "")
                if m_new and m_old:
                    idmap[m_old.group(1)] = m_new.group(1)
            replayed.append({"name": name, "input": inp, "is_error": is_err, "recorded_is_error": rec_err,
                             "seconds": round(time.time() - t0, 2), "result_text": text})
        result["replayed_calls"] = [{k: (v if k != "result_text" else v[:4000]) for k, v in c.items()} for c in replayed]
        result["error_pattern_matches_recording"] = all(c["is_error"] == c["recorded_is_error"] for c in replayed)
        dom = [c for c in replayed if c["name"] == "identify_spatial_domains" and not c["is_error"]]
        if not dom:
            result["error"] = "no_successful_domain_call"
            return
        last = dom[-1]
        info = json.loads(last["result_text"])
        params = last["input"].get("params") or {}
        if isinstance(params, str):
            params = json.loads(params)
        key, rkey = info.get("domain_key"), info.get("refined_domain_key")
        result.update(method=params.get("method", "default"), domain_params=params, domain_key=key,
                      refined_domain_key=rkey, statistics=info.get("statistics"),
                      parameter_selection=info.get("parameter_selection"),
                      domain_call_seconds=last["seconds"])
        ds = await server.data_manager.get_dataset(last["input"]["data_id"])
        ad_ = ds["adata"] if isinstance(ds, dict) else ds.adata
        prim = rkey if (rkey and rkey in ad_.obs) else key
        df = ad_.obs[[prim]].rename(columns={prim: "label"}).astype(str)
        df["label_unrefined"] = ad_.obs[key].astype(str).values
        df.to_csv(out / "labels.csv")
        result.update(success=True, label_column_used=prim, n_labels=int(df["label"].nunique()))
        result["vs_recorded"] = compare(df, rd / "labels.csv", ["label", "label_unrefined"])


def main():
    taskfile, idx, out_root = sys.argv[1], int(sys.argv[2]), Path(sys.argv[3])
    tasks = [json.loads(l) for l in open(taskfile) if l.strip()]
    t = tasks[idx]
    rd = host(C.run_dir(t))
    out = out_root / t.get("tag", "main") / t["part"] / t["system"] / t["unit"] / f"rep_{t['rep']}"
    out.mkdir(parents=True, exist_ok=True)
    os.chdir(out)
    import chatspatial
    result = {"task": t, "recorded_run_dir": str(rd), "chatspatial_version": chatspatial.__version__,
              "chatspatial_file": chatspatial.__file__, "host": os.uname().nodename,
              "slurm_job": os.environ.get("SLURM_JOB_ID"), "success": False, "error": ""}
    print("REPLAY", t["task_id"], chatspatial.__version__, chatspatial.__file__, flush=True)
    t0 = time.time()
    try:
        if t["system"] == "chatspatial_single":
            replay_single(t, rd, out, result)
        elif t["system"] == "chatspatial":
            asyncio.run(replay_agent_async(t, rd, out, result))
        else:
            raise ValueError(t["system"])
    except Exception as e:
        result["error"] = f"{type(e).__name__}: {str(e)[:1000]}"
        result["traceback"] = traceback.format_exc()[-3000:]
    result["wall_time"] = time.time() - t0
    (out / "result.json").write_text(json.dumps(result, indent=1, default=str))
    print("REPLAY_DONE", t["task_id"], result["success"], result["error"][:200], json.dumps(result.get("vs_recorded")),
          flush=True)


if __name__ == "__main__":
    main()
