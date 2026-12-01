#!/usr/bin/env python3
"""SpaGCN 30-seed expected value of the Fig. 2 inputs with the parameter selector on or off.

Pre-specified in paper/data/expBX/expBX_rules_labelfree_2026-11-08.txt (section 4.2); forensics protocol
(spagcn_forensics_2026-11.md, "30-seed expected value"), run through the package rather than direct ez_mode so
that the selector is included:
  agent   load_data through the in-process MCP server with the recorded load_data input of the section's rep-0 run,
          then identify_spatial_domains(method=spagcn, n_domains=N, spagcn_use_histology=False, seed, selection);
          scored on the refined labels (agent rule).
  single  read_h5ad of the fixture (as expBX_single_call.py), the recorded single-call parameters with the seed and
          the selection; scored on the unrefined labels (single-call rule).
Usage: expBX_spagcn_ev_labelfree.py --path agent|single --section SID --n N --mode on|off --seeds 100,1,... --out CSV
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
import time
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
import expBX_analysis as A  # noqa: E402
import expBX_common as C  # noqa: E402

os.environ.setdefault("REPLAY_PARAM_SELECTION", "none")  # module-level switch of the replay script; unused here
from expBX_replay_labelfree import BenchCtx, as_dict, host  # noqa: E402


def recorded_single_params(sid):
    t = {"part": "h2h", "system": "chatspatial_single", "unit": sid, "rep": 0, "tag": "v159",
         "task_id": f"v159__h2h__chatspatial_single__{sid}__r0"}
    return json.loads((host(C.run_dir(t)) / "result.json").read_text())["parsed_params"]


def recorded_load_input(sid):
    t = {"part": "h2h", "system": "chatspatial", "unit": sid, "rep": 0, "tag": "v159",
         "task_id": f"v159__h2h__chatspatial__{sid}__r0"}
    ev = [json.loads(line) for line in open(host(C.run_dir(t)) / "transcript.jsonl") if line.strip()]
    return next(as_dict(e["input"]) for e in ev if e.get("event") == "tool_result" and e["name"] == "load_data")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--path", required=True, choices=["agent", "single"])
    ap.add_argument("--section", required=True)
    ap.add_argument("--n", type=int, required=True)
    ap.add_argument("--mode", required=True, choices=["on", "off"])
    ap.add_argument("--seeds", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    import chatspatial
    selection = "count_split" if a.mode == "on" else "none"
    seeds = [int(s) for s in a.seeds.split(",")]
    out = Path(a.out)
    done = set(pd.read_csv(out).seed) if out.exists() else set()
    gt = A.gt(a.section)
    print("EV", a.path, a.section, a.n, a.mode, chatspatial.__file__, flush=True)

    def write(row):
        pd.DataFrame([row]).to_csv(out, mode="a", header=not out.exists(), index=False)

    if a.path == "single":
        import anndata as ad
        from chatspatial.models.data import SpatialDomainParameters
        from chatspatial.tools.spatial_domains import identify_spatial_domains
        pp = recorded_single_params(a.section)
        base = ad.read_h5ad(host(C.dlpfc_input(a.section)))
        base.var_names_make_unique()
        for s in seeds:
            if s in done:
                continue
            params = SpatialDomainParameters(**{**pp, "n_domains": a.n, "spagcn_random_seed": s,
                                                "parameter_selection": selection})
            ctx = BenchCtx({"d": base.copy()})
            t0 = time.time()
            tr = asyncio.run(identify_spatial_domains("d", ctx, params))
            lab = ctx._datasets["d"].obs[tr.domain_key].astype(str)
            ari, nmi, n = A.score(lab, gt)
            write(dict(path=a.path, section=a.section, n=a.n, mode=a.mode, seed=s, ari=ari, nmi=nmi, n_scored=n,
                       n_labels=lab.nunique(), seconds=round(time.time() - t0, 1),
                       selection=json.dumps(tr.parameter_selection)))
            print(s, round(ari, 4), flush=True)
        return

    async def agent():
        from mcp.client import Client
        from chatspatial import server
        async with Client(server.mcp) as mcpc:
            res = await mcpc.call_tool("load_data", recorded_load_input(a.section))
            text = "\n".join(getattr(c, "text", "") for c in res.content)
            import re

            data_id = re.search(r'"id":\s*"([^"]+)"', text).group(1)
            for s in seeds:
                if s in done:
                    continue
                p = {"method": "spagcn", "n_domains": a.n, "spagcn_use_histology": False,
                     "spagcn_random_seed": s, "parameter_selection": selection}
                t0 = time.time()
                r = await mcpc.call_tool("identify_spatial_domains", {"data_id": data_id, "params": p})
                info = json.loads("\n".join(getattr(c, "text", "") for c in r.content))
                ds = await server.data_manager.get_dataset(data_id)
                ad_ = ds["adata"] if isinstance(ds, dict) else ds.adata
                key = info["refined_domain_key"] or info["domain_key"]
                lab = ad_.obs[key].astype(str)
                ari, nmi, n = A.score(lab, gt)
                write(dict(path=a.path, section=a.section, n=a.n, mode=a.mode, seed=s, ari=ari, nmi=nmi, n_scored=n,
                           n_labels=lab.nunique(), seconds=round(time.time() - t0, 1),
                           selection=json.dumps(info.get("parameter_selection"))))
                print(s, round(ari, 4), flush=True)

    os.chdir(out.parent)
    asyncio.run(agent())


if __name__ == "__main__":
    main()
