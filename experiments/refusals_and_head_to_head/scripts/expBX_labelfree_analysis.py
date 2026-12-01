#!/usr/bin/env python3
"""Endpoints of the label-free selector head-to-head (expBX_rules_labelfree_2026-11-08.txt, section 5).

Written before any selector head-to-head output was scored. Inputs (local copies):
  REPLAY/runs_{on,off}/v159/h2h/<system>/<sid>/rep_<k>/{labels.csv,result.json}   LLM-free replays
  EV/<path>_<sid>_n<N>_<mode>.csv                                                  SpaGCN 30-seed runs
  analysis/h2h_v159/h2h_per_run_audit2.csv, h2h_cross_rep_audit2.csv               recorded competitors
Per-run expected ARI/NMI: SpaGCN runs take the 30-seed mean of their (path, section, n_domains, mode) input; all other
runs their replay value. Statistics: expBX_analysis.paired (bootstrap over sections and runs, exact sign-flip),
expBX_analysis.boot_mean, rng seeded with expBX_common.SEED, as in replay_fig2_audit2.md.
Usage: expBX_labelfree_analysis.py REPLAY_DIR EV_DIR OUT_DIR
"""
from __future__ import annotations

import itertools
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
import expBX_analysis as A  # noqa: E402
import expBX_common as C  # noqa: E402

import os  # noqa: E402

H = Path(os.environ.get("H2H_RECORDED_DIR",
                        Path(__file__).resolve().parents[2] / "data" / "expBX" / "analysis" / "h2h_v159"))
ARMS = {"agent": ("chatspatial", "agent"), "single": ("chatspatial_single", "single")}


def load_ev(ev_dir: Path) -> pd.DataFrame:
    rows = [pd.read_csv(f, dtype={"section": str}) for f in ev_dir.glob("*.csv")]
    ev = pd.concat(rows, ignore_index=True)
    return ev


def replay_runs(replay: Path, mode: str, ev_mean: pd.DataFrame, rec: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for arm, (system, path) in ARMS.items():
        for r in rec[rec.system == system].itertuples():
            sid = str(r.section)
            rd = replay / f"runs_{mode}" / "v159" / "h2h" / system / sid / f"rep_{int(r.rep)}"
            res = json.loads((rd / "result.json").read_text()) if (rd / "result.json").exists() else {}
            row = dict(arm=arm, mode=mode, system=f"cs_{arm}_{mode}", section=int(sid), rep=int(r.rep),
                       task_id=r.task_id, success=bool(res.get("success")), method=res.get("method"),
                       wall_time=res.get("wall_time"), domain_call_seconds=res.get("domain_call_seconds"))
            if arm == "agent":
                params = res.get("domain_params") or {}
            else:
                params = res.get("parsed_params") or {}
            n = int(params.get("n_domains", 7))
            row["n_domains"] = n
            sel = res.get("parameter_selection") or {}
            row["selection_kept_call"] = sel.get("kept_call_configuration") if sel else None
            row["selection_chosen"] = json.dumps(sel.get("chosen_overrides")) if sel else None
            row["selection_s"] = sel.get("runtime_s") if sel else None
            f = rd / "labels.csv"
            if f.exists() and row["success"]:
                lab = pd.read_csv(f, index_col=0, dtype=str)["label"]
                row["ari_replay"], row["nmi_replay"], _ = A.score(lab, A.gt(sid))
                row["_labels"] = lab
            else:
                row["ari_replay"] = row["nmi_replay"] = np.nan
            if row["method"] == "spagcn":
                key = (path, sid, n, mode)
                row["ari"] = ev_mean.loc[key, "ari"] if key in ev_mean.index else np.nan
                row["nmi"] = ev_mean.loc[key, "nmi"] if key in ev_mean.index else np.nan
                row["n_seeds"] = ev_mean.loc[key, "n_seeds"] if key in ev_mean.index else 0
            else:
                row["ari"], row["nmi"], row["n_seeds"] = row["ari_replay"], row["nmi_replay"], None
            rows.append(row)
    return pd.DataFrame(rows)


def xrep(df: pd.DataFrame) -> pd.DataFrame:
    from sklearn.metrics import adjusted_rand_score
    out = []
    for (system, sid), g in df.groupby(["system", "section"]):
        labs = [x for x in g["_labels"] if isinstance(x, pd.Series)]
        vals = []
        for a, b in itertools.combinations(labs, 2):
            common = a.index.intersection(b.index)
            if len(common) >= 10:
                vals.append(adjusted_rand_score(a[common], b[common]))
        out.append(dict(system=system, section=sid, xrep_ari=np.mean(vals) if vals else np.nan, n_pairs=len(vals)))
    return pd.DataFrame(out)


def main():
    replay, ev_dir, out = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
    out.mkdir(parents=True, exist_ok=True)
    rec = pd.read_csv(H / "h2h_per_run_audit2.csv")
    rec_xr = pd.read_csv(H / "h2h_cross_rep_audit2.csv")
    ev = load_ev(ev_dir)
    ev_mean = ev.groupby(["path", "section", "n", "mode"]).agg(ari=("ari", "mean"), nmi=("nmi", "mean"),
                                                               n_seeds=("seed", "nunique"))
    runs = pd.concat([replay_runs(replay, m, ev_mean, rec) for m in ("on", "off")], ignore_index=True)
    comp = rec[rec.system.isin(["stagent", "spatialagent"])][["system", "section", "rep", "task_id", "ari", "nmi"]]
    df = pd.concat([runs.drop(columns=["_labels"]), comp], ignore_index=True)
    xr = pd.concat([xrep(runs), rec_xr[rec_xr.system.isin(["stagent", "spatialagent"])]], ignore_index=True)
    rng = np.random.default_rng(C.SEED)
    systems = ["cs_agent_on", "cs_agent_off", "cs_single_on", "cs_single_off", "stagent", "spatialagent"]
    per_sec = {}
    summ = {"systems": {}, "paired": {}, "notes": [
        "SpaGCN runs: 30-seed expected value of their input; other runs: replay value (selector on/off).",
        "Competitors as recorded (h2h_per_run_audit2.csv).",
    ]}
    for s in systems:
        d = df[df.system == s]
        ps = d.groupby("section")["ari"].mean()
        per_sec[s] = {"ari": ps, "itt": d.assign(ari=d.ari.fillna(0)).groupby("section")["ari"].mean(),
                      "nmi": d.groupby("section")["nmi"].mean(),
                      "xrep": xr[xr.system == s].set_index("section")["xrep_ari"]}
        summ["systems"][s] = dict(n=int(len(d)), scorable=int(d.ari.notna().sum()), ari_mean=float(ps.mean()),
                                  nmi_mean=float(per_sec[s]["nmi"].mean()),
                                  xrep_ari_mean=float(per_sec[s]["xrep"].mean()),
                                  ari_ci=A.boot_mean(d, "ari", rng),
                                  ari_per_section={str(k): round(float(v), 4) for k, v in ps.items()})
    pairs = [("cs_agent_on", "stagent"), ("cs_agent_on", "spatialagent"),           # primary
             ("cs_agent_on", "cs_agent_off"), ("cs_single_on", "cs_single_off"),     # S1, S2
             ("cs_agent_off", "stagent"), ("cs_agent_off", "spatialagent")]          # reference
    for a, b in pairs:
        for metric in ("ari", "nmi", "xrep"):
            summ["paired"][f"{a}-{b}:{metric}"] = A.paired(df, xr, a, b, metric, per_sec, rng)
    # S5 runtime and kept share; S6 per-method on - off
    on = runs[runs["mode"] == "on"]
    off = runs[runs["mode"] == "off"]
    summ["runtime"] = {
        arm: dict(selection_s_median=float(on[on.arm == arm].selection_s.median()),
                  wall_on_median=float(on[on.arm == arm].wall_time.median()),
                  wall_off_median=float(off[off.arm == arm].wall_time.median()),
                  kept_call_share=float(on[on.arm == arm].selection_kept_call.astype(float).mean()),
                  chosen=on[on.arm == arm].selection_chosen.value_counts().to_dict())
        for arm in ARMS}
    m = on.merge(off[["task_id", "ari", "nmi"]], on="task_id", suffixes=("_on", "_off"))
    per_method = {}
    for (arm, meth), g in m.groupby(["arm", "method"]):
        d = g.groupby("section")[["ari_on", "ari_off"]].mean()
        diffs = (d.ari_on - d.ari_off).values
        p = None
        if len(diffs):
            obs = abs(diffs.mean())
            p = float(np.mean([abs((diffs * np.array(sg)).mean()) >= obs - 1e-12
                               for sg in itertools.product([1, -1], repeat=len(diffs))]))
        per_method[f"{arm}:{meth}"] = dict(n_runs=int(len(g)), n_sections=int(len(d)),
                                           mean_diff=float(diffs.mean()) if len(diffs) else None,
                                           n_sections_positive=int((diffs > 0).sum()), p_signflip=p)
    summ["per_method_on_minus_off"] = per_method
    df.to_csv(out / "h2h_per_run_labelfree.csv", index=False)
    xr.to_csv(out / "h2h_cross_rep_labelfree.csv", index=False)
    ev.to_csv(out / "h2h_spagcn_ev_labelfree.csv", index=False)
    (out / "h2h_summary_labelfree.json").write_text(json.dumps(summ, indent=1, default=float))
    print(json.dumps({k: {kk: vv for kk, vv in v.items() if kk != "ari_per_section"} for k, v in summ["systems"].items()},
                     indent=1, default=float))
    for k, v in summ["paired"].items():
        print(k, json.dumps(v, default=float))
    print(json.dumps(summ["runtime"], indent=1, default=float))
    print(json.dumps(per_method, indent=1, default=float))


if __name__ == "__main__":
    main()
