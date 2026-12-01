#!/usr/bin/env python3
"""30-seed SpaGCN sensitivity for one ChatSpatial-agent head-to-head run, by replay through the same MCP server.
Replays the run's successful load_data / preprocess_data / compute_embeddings calls with their recorded arguments
(fixture path mapped to the host mirror), then repeats its final identify_spatial_domains call with only
spagcn_random_seed changed (seed 100, then 1..29, as spagcn_forensics/h2h_seeds.sbatch). Labels are taken as the
harness does (refined key when present) and scored with expBX_analysis.score against the same ground truth.
Usage: EXPBX_ROOT=<root> python expBX_h2h_spagcn_seed_replay.py RUN_DIR HOST_PREFIX GT_DIR OUT_JSON"""
import asyncio
import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
import expBX_analysis as A  # noqa: E402

rd, prefix, gt_dir, out = Path(sys.argv[1]), sys.argv[2], Path(sys.argv[3]), Path(sys.argv[4])
A.GT_DIR = gt_dir
sid = rd.parent.name
calls = [e for e in map(json.loads, open(rd / "transcript.jsonl")) if e.get("event") == "tool_result" and not e["is_error"]]
last_dom = max(i for i, e in enumerate(calls) if e["name"] == "identify_spatial_domains")
prep = [e for e in calls[:last_dom] if e["name"] in ("load_data", "preprocess_data", "compute_embeddings")]
dom = calls[last_dom]
SEEDS = [100] + list(range(1, 30))


def fix(inp):
    inp = dict(inp)
    if "data_path" in inp:
        inp["data_path"] = prefix + inp["data_path"]
    return inp


async def main():
    from chatspatial import server
    from mcp.client import Client
    recs = []
    async with Client(server.mcp) as c:
        for e in prep:
            r = await c.call_tool(e["name"], fix(e["input"]))
            assert not (getattr(r, "is_error", False) or getattr(r, "isError", False)), (e["name"], r.content)
        for s in SEEDS:
            inp = dict(dom["input"])
            p = inp.get("params") or {}
            p = json.loads(p) if isinstance(p, str) else dict(p)
            p["spagcn_random_seed"] = s
            inp["params"] = p
            r = await c.call_tool("identify_spatial_domains", inp)
            info = json.loads("\n".join(x.text for x in r.content if getattr(x, "type", "") == "text"))
            ds = await server.data_manager.get_dataset(inp["data_id"])
            ad_ = ds["adata"] if isinstance(ds, dict) else ds.adata
            k, rk = info.get("domain_key"), info.get("refined_domain_key")
            prim = rk if (rk and rk in ad_.obs) else k
            lab = ad_.obs[prim].astype(str)
            ari, nmi, n = A.score(lab, A.gt(sid))
            recs.append(dict(seed=s, ari=ari, nmi=nmi, n_scored=n, n_labels=int(lab.nunique()), key=prim))
            print(json.dumps(recs[-1]), flush=True)
    out.write_text(json.dumps({"run": str(rd), "recorded_ari": None, "seeds": recs}, indent=1))


asyncio.run(main())
