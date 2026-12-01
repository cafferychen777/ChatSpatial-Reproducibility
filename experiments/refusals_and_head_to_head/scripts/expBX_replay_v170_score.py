#!/usr/bin/env python3
"""Re-score the DLPFC head-to-head with the replayed ChatSpatial labels (expBX_replay_v170.py).

For each arm (v159 = Claude Sonnet 5.5, qwen38 = Qwen3.8 27B) the recorded per-run table and cross-replicate table are
the starting point; the rows of the replayed systems are recomputed from the replay labels with the unchanged
expBX_analysis scoring (score, rule 3.3 label choice, cross-replicate ARI, boot_mean, paired, same seed and system
order). Rows of systems that were not replayed (STAgent, SpatialAgent, and the Qwen agent arm) are kept as recorded.
Check mode (--check) rebuilds the summary from the recorded tables only; it must equal the recorded h2h_summary.json.

Usage (ChatSpatial env, EXPBX_ROOT set):
  python expBX_replay_v170_score.py ARM_DIR REPLAY_ROOT TAG SYSTEMS [--check]
    ARM_DIR      directory holding the recorded h2h_per_run.csv / h2h_cross_rep.csv / h2h_summary.json
    REPLAY_ROOT  replay output root (runs_v170); labels at REPLAY_ROOT/TAG/h2h/<system>/<sid>/rep_<k>/labels.csv
    SYSTEMS      comma-separated replayed systems (chatspatial,chatspatial_single)
Writes ARM_DIR/h2h_per_run_v170.csv, h2h_cross_rep_v170.csv, h2h_summary_v170.json.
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

SUF = os.environ.get("REPLAY_SUFFIX", "_v170")  # output suffix (_audit2 for the e8e86a2 round)


def summarize(df, xr):
    """Tail of expBX_analysis.h2h (summary + paired), unchanged."""
    rng = np.random.default_rng(C.SEED)
    systems = [s for s in C.SYSTEMS_H2H if s in set(df.system)]
    summ = {"n_runs": int(len(df)), "systems": {}}
    per_sec = {}
    for s in systems:
        d = df[df.system == s]
        ps = d.groupby("section")["ari"].mean()
        ps_itt = d.assign(ari=d["ari"].fillna(0)).groupby("section")["ari"].mean()
        psn = d.groupby("section")["nmi"].mean()
        per_sec[s] = {"ari": ps, "itt": ps_itt, "nmi": psn,
                      "xrep": xr[xr.system == s].set_index("section")["xrep_ari"]}
        summ["systems"][s] = dict(
            n=int(len(d)), success=f"{int(d.success.sum())}/{len(d)}", verified=f"{int(d.verified.sum())}/{len(d)}",
            scorable=f"{int(d.ari.notna().sum())}/{len(d)}", timeouts=int(d.timed_out.fillna(False).sum()),
            ari_mean=float(ps.mean()), ari_itt_mean=float(ps_itt.mean()), nmi_mean=float(psn.mean()),
            xrep_ari_mean=float(per_sec[s]["xrep"].mean()),
            ari_per_section={str(k): round(float(v), 4) for k, v in ps.items()},
            method_counts=(d["method"].fillna("none").value_counts().to_dict() if "method" in d and s.startswith("chatspatial")
                           else d.get("methods_in_code", pd.Series(dtype=str)).fillna("").value_counts().to_dict()),
            ari_ci=A.boot_mean(d, "ari", rng))
    comps = {}
    for a_ in ("chatspatial", "chatspatial_single"):
        for b_ in ("stagent", "spatialagent"):
            if a_ in systems and b_ in systems:
                for metric in ("ari", "itt", "nmi", "xrep"):
                    comps[f"{a_}-{b_}:{metric}"] = A.paired(df, xr, a_, b_, metric, per_sec, rng)
    summ["paired"] = comps
    return summ


def max_abs_diff(a, b, path=""):
    if isinstance(a, dict):
        return max([max_abs_diff(a[k], b.get(k), f"{path}.{k}") for k in a] or [0.0])
    if isinstance(a, list):
        return max([max_abs_diff(x, y, path) for x, y in zip(a, b)] or [0.0])
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        return abs(float(a) - float(b))
    if a != b:
        print("MISMATCH", path, a, b)
        return float("inf")
    return 0.0


def main():
    arm, rroot, tag, systems = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3], sys.argv[4].split(",")
    check = "--check" in sys.argv
    df = pd.read_csv(arm / "h2h_per_run.csv", dtype={"section": str})
    xr = pd.read_csv(arm / "h2h_cross_rep.csv", dtype={"section": str})
    df["section"] = df["section"].astype(int)
    xr["section"] = xr["section"].astype(int)
    if check:
        summ = summarize(df, xr)
        rec = json.loads((arm / "h2h_summary.json").read_text())
        d = max_abs_diff(rec, json.loads(json.dumps(summ, default=float)))
        print("CHECK max |recorded - rebuilt| =", d)
        return
    label_store = {}
    df = df.copy()
    df["replayed"] = False
    df["replay_identical_to_recorded"] = np.nan
    df["ari_recorded"] = df["ari"]
    for i, r in df[df.system.isin(systems)].iterrows():
        sid = str(r.section)
        rd = rroot / tag / "h2h" / r.system / sid / f"rep_{int(r.rep)}"
        res = json.loads((rd / "result.json").read_text())
        f = rd / "labels.csv"
        for c in ("ari", "nmi", "n_scored", "n_labels", "coverage", "ari_alt_labels"):
            df.at[i, c] = np.nan
        df.at[i, "replayed"] = True
        df.at[i, "method"] = res.get("method")
        df.at[i, "replay_error"] = res.get("error", "")
        if r.system == "chatspatial":
            df.at[i, "success"] = bool(r.success) and bool(res.get("success"))
        else:
            df.at[i, "success"] = bool(res.get("success"))
        vs = res.get("vs_recorded") or {}
        df.at[i, "replay_identical_to_recorded"] = vs.get("label_identical")
        df.at[i, "replay_ari_vs_recorded"] = vs.get("label_ari_vs_recorded")
        st = res.get("statistics") or {}
        df.at[i, "replay_input"] = str(st.get("input_representation") or st.get("input") or "")
        if f.exists():
            ldf = pd.read_csv(f, index_col=0, dtype=str)
            lab = ldf["label"]
            alt_col = "label_unrefined" if r.system == "chatspatial" else "label_refined"
            lab_alt = ldf[alt_col] if alt_col in ldf else None
            df.at[i, "verified"] = bool(lab.notna().all() and lab.nunique() >= 2)
            ari, nmi, n = A.score(lab, A.gt(sid))
            df.at[i, "ari"], df.at[i, "nmi"], df.at[i, "n_scored"] = ari, nmi, n
            df.at[i, "n_labels"], df.at[i, "coverage"] = lab.nunique(), 1.0
            label_store[r.task_id] = lab
            if lab_alt is not None:
                df.at[i, "ari_alt_labels"] = A.score(lab_alt, A.gt(sid))[0]
        else:
            df.at[i, "verified"] = False
    # cross-replicate ARI for the replayed systems (expBX_analysis.h2h code)
    from sklearn.metrics import adjusted_rand_score
    rows = []
    for (sysn, sid), g in df[df.system.isin(systems)].groupby(["system", "section"]):
        labs = [label_store[t] for t in g["task_id"] if t in label_store]
        vals = []
        for a, b in itertools.combinations(labs, 2):
            common = a.index.intersection(b.index)
            if len(common) >= 10:
                vals.append(adjusted_rand_score(a[common], b[common]))
        rows.append(dict(system=sysn, section=sid, xrep_ari=np.mean(vals) if vals else np.nan, n_pairs=len(vals)))
    new_xr = pd.DataFrame(rows)
    xr2 = pd.concat([xr[~xr.system.isin(systems)], new_xr], ignore_index=True)
    xr2["replayed"] = xr2.system.isin(systems)
    df.to_csv(arm / f"h2h_per_run{SUF}.csv", index=False)
    xr2.to_csv(arm / f"h2h_cross_rep{SUF}.csv", index=False)
    summ = summarize(df, xr2)
    summ["replayed_systems"] = systems
    summ["note"] = (f"ChatSpatial rows of the replayed systems recomputed from LLM-free replays ({SUF}: "
                    + os.environ.get("REPLAY_SRC_DESC", "fix/audit-2026-11 @ 6cfea3c") + "); all other rows as recorded.")
    (arm / f"h2h_summary{SUF}.json").write_text(json.dumps(summ, indent=1, default=float))
    print(json.dumps({s: {k: v for k, v in summ["systems"][s].items() if k in ("success", "ari_mean", "ari_itt_mean",
                                                                              "xrep_ari_mean", "method_counts", "ari_ci")}
                      for s in summ["systems"]}, indent=1, default=float))


if __name__ == "__main__":
    main()
