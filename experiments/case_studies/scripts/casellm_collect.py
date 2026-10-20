#!/usr/bin/env python
"""Collect per-sample tables from an LLM-driven (or scripted-control) case-study run, in the formats of the
published collect scripts (oscc157_collect.py, cnv_v2_collect.py), so the published statistics code can be reused.

Reads only what the tools wrote (exported h5ad files) and the call record (geocellar compute node only).
Dataset choice per sample: the data ids returned by successful load_data calls on that sample's input path; the
harness export (scripted control: exports/) of the id with the most of the expected outputs is used (ties: the
latest id). Output keys are read from the successful tool results (output_key of annotate_cell_types, domain_key of
identify_spatial_domains), falling back to the value sets TC/LE/Other and tumor_enriched/low_tumor.
Usage: casellm_collect.py {oscc|hgsoc} RUN_DIR OUT_DIR
"""
import json
import re
import sys
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
from scipy import sparse

STUDY, RUN, OUT = sys.argv[1], Path(sys.argv[2]), Path(sys.argv[3])
(OUT / "spots").mkdir(parents=True, exist_ok=True)
if STUDY == "oscc":
    (OUT / "proportions").mkdir(parents=True, exist_ok=True)
SAMPLES = [f"s{i}" for i in range(1, 13)] if STUDY == "oscc" else [f"P{i}" for i in range(1, 9)]
SCRIPTED = not (RUN / "harness_export").exists()

calls = [json.loads(x) for x in open(RUN / "tool_calls.jsonl")]
calls = [c for c in calls if c.get("record") == "tool_call" and c.get("who", "model") != "harness"]


def res(c):
    r = c.get("result")
    if isinstance(r, dict) and set(r) == {"result"}:
        r = r["result"]
    if r is None:
        try:
            r = json.loads(c.get("result_text") or "")
        except Exception:
            r = {}
    return r if isinstance(r, (dict, list)) else {}


def params_of(c):
    p = (c.get("arguments") or {}).get("params") or {}
    if isinstance(p, str):
        try:
            p = json.loads(p)
        except Exception:
            p = {"_unparsed": p}
    return p


def sample_of_path(path: str):
    m = re.search(r"/(s\d+|P\d+)(/|$)", str(path))
    return m.group(1) if m else None


ok = [c for c in calls if not c["is_error"]]
ids_by_sample = {}
for c in ok:
    if c["tool"] == "load_data":
        s = sample_of_path((c.get("arguments") or {}).get("data_path", ""))
        r = res(c)
        did = r.get("id") or r.get("data_id") if isinstance(r, dict) else None
        if s and did:
            ids_by_sample.setdefault(s, []).append(did)


def calls_on(did, tool=None):
    return [c for c in ok if (c.get("arguments") or {}).get("data_id") == did and (tool is None or c["tool"] == tool)]


def h5_of(did, sample):
    if SCRIPTED:
        return RUN / "exports" / f"{sample}.h5ad"
    return RUN / "harness_export" / f"{did}.h5ad"


def score(did):
    tools = {c["tool"] for c in calls_on(did)}
    need = ({"preprocess_data", "identify_spatial_domains", "annotate_cell_types", "deconvolve_data", "find_markers",
             "analyze_spatial_statistics"} if STUDY == "oscc" else
            {"preprocess_data", "deconvolve_data", "annotate_cell_types", "analyze_cnv", "find_markers",
             "analyze_spatial_statistics"})
    return len(tools & need)


def obs_col_with_values(a, allowed, must):
    hits = []
    for col in a.obs.columns:
        s = a.obs[col]
        if s.dtype.name in ("category", "object"):
            vals = set(map(str, s.dropna().unique()))
            if vals and vals <= allowed and must in vals:
                hits.append(col)
    return hits


def rank_tables(a, groupby_pred):
    rows = []
    for k in [k for k in a.uns if k.startswith("rank_genes_groups")]:
        rg = a.uns[k]
        prm = rg.get("params", {})
        if not groupby_pred(str(prm.get("groupby"))):
            continue
        for g in rg["names"].dtype.names:
            for i in range(len(rg["names"][g])):
                rows.append({"uns_key": k, "groupby": prm.get("groupby"), "group": g,
                             "reference": prm.get("reference"), "rank": i + 1, "gene": rg["names"][g][i],
                             "score": float(rg["scores"][g][i]), "log2fc": float(rg["logfoldchanges"][g][i]),
                             "pvalue": float(rg["pvals"][g][i]), "pvalue_adj": float(rg["pvals_adj"][g][i])})
    d = pd.DataFrame(rows)
    if len(d):  # find_markers stores each result under two uns keys (rank_genes_groups and a per-call key)
        d = d.drop_duplicates(["groupby", "group", "reference", "rank", "gene", "score"])
    return d


def deconv(a, method):
    key = f"deconvolution_{method}"
    if key not in a.obsm:
        return None
    m = a.obsm[key]
    if isinstance(m, pd.DataFrame):
        return m.astype(float)
    cts = [str(c) for c in a.uns[f"{key}_cell_types"]]
    return pd.DataFrame(np.asarray(m, dtype=float), index=a.obs_names, columns=cts)


choices, qc_rows, deg_parts, moran_parts, marker_parts = [], [], [], [], []
for s in SAMPLES:
    ids = ids_by_sample.get(s, [])
    if not ids:
        choices.append({"sample": s, "status": "not loaded"})
        continue
    best = max(ids, key=lambda d: (score(d), ids.index(d)))
    p = h5_of(best, s)
    if not p.exists():
        choices.append({"sample": s, "status": f"no export {p.name}", "data_id": best})
        continue
    a = ad.read_h5ad(p)
    rec = {"sample": s, "status": "ok", "data_id": best, "n_load_calls": len(ids), "n_spots": a.n_obs,
           "n_genes": a.n_vars}
    for c in calls_on(best):
        rec.setdefault("tools", []).append(c["tool"])
    for tool in ["preprocess_data", "compute_embeddings", "identify_spatial_domains", "annotate_cell_types",
                 "deconvolve_data", "find_markers", "analyze_spatial_statistics", "analyze_cnv"]:
        cs = calls_on(best, tool)
        if cs:
            rec[f"params_{tool}"] = json.dumps([params_of(c) for c in cs], sort_keys=True)
    ld = [c for c in ok if c["tool"] == "load_data" and (res(c).get("id") or res(c).get("data_id")) == best][-1]
    pr = calls_on(best, "preprocess_data")
    qc = {"sample": s, "spots_before": res(ld).get("n_cells"), "genes_before": res(ld).get("n_genes"),
          "spots_after": a.n_obs, "genes_after": a.n_vars,
          "n_hvgs": res(pr[-1]).get("n_hvgs") if pr else None}
    sp_df = pd.DataFrame(index=pd.Index(a.obs_names, name="barcode"))
    xy = np.asarray(a.obsm["spatial"], dtype=float)
    sp_df["spatial_x"], sp_df["spatial_y"] = xy[:, 0], xy[:, 1]

    if STUDY == "oscc":
        ann = [c for c in calls_on(best, "annotate_cell_types") if params_of(c).get("method") == "marker_score"]
        lab = res(ann[-1]).get("output_key") if ann else None
        cands = obs_col_with_values(a, {"TC", "LE", "Other"}, "TC")
        if lab not in a.obs.columns:
            lab = cands[-1] if cands else None
        rec["tc_le_key"], rec["tc_le_candidates"] = lab, json.dumps(cands)
        dkey = params_of(ann[-1]).get("cluster_label") if ann else None
        rec["domain_key"] = dkey
        doms = calls_on(best, "identify_spatial_domains")
        rec["n_domain_calls"] = len(doms)
        if dkey in a.obs:
            sp_df["leiden_domain"] = a.obs[dkey].astype(str).values
            qc["n_leiden_domains"] = int(a.obs[dkey].nunique())
        reg = a.obs[lab].astype(str) if lab else pd.Series("NA", index=a.obs_names)
        sp_df["tc_le_region"] = reg.values
        for r in ("TC", "LE", "Other"):
            qc[f"n_{r}"] = int((reg == r).sum())
        if "FN1" in a.var_names:
            v = a.X[:, a.var_names.get_loc("FN1")]
            sp_df["FN1_lognorm"] = v.toarray().ravel() if sparse.issparse(v) else np.asarray(v).ravel()
        if ann:
            gl = res(ann[-1]).get("group_labels") or {}
            rec["tc_domains"] = json.dumps(sorted(k for k, v in gl.items() if v == "TC"))
            rec["le_domains"] = json.dumps(sorted(k for k, v in gl.items() if v == "LE"))
        props, meth = None, None
        for mth in ("flashdeconv", "rctd", "card", "cell2location", "tangram", "spotlight", "destvi", "stereoscope"):
            props = deconv(a, mth)
            if props is not None:
                meth = mth
                break
        rec["deconv_method"] = meth
        if props is not None:
            props = props.copy()
            props["tc_le_region"] = reg.values
            props.index.name = "barcode"
            props.to_csv(OUT / "proportions" / f"{s}.csv")
        d = rank_tables(a, lambda g: g == lab)
        if len(d):
            d.insert(0, "sample", s)
            deg_parts.append(d)
    else:
        props = deconv(a, "rctd")
        if props is not None:
            sp_df = sp_df.join(props.add_prefix("RCTD_"))
        ann = [c for c in calls_on(best, "annotate_cell_types") if params_of(c).get("method") == "threshold"]
        lab = res(ann[-1]).get("output_key") if ann else None
        cands = obs_col_with_values(a, {"tumor_enriched", "low_tumor"}, "tumor_enriched")
        if lab not in a.obs.columns:
            lab = cands[-1] if cands else None
        rec["tumor_class_key"] = lab
        sp_df["rctd_tumor_class"] = a.obs[lab].astype(str).values if lab else "NA"
        te = (sp_df["rctd_tumor_class"] == "tumor_enriched").to_numpy()
        cnv = calls_on(best, "analyze_cnv")
        r = res(cnv[-1]) if cnv else {}
        rec["cnv_result"] = json.dumps({k: v for k, v in r.items() if k not in ("visualization_available",)},
                                       default=str)[:4000]
        ck = "cnv_clusters" if "cnv_clusters" in a.obs else None
        sp_df["cnv_score"] = a.obs["cnv_score"].astype(float).values if "cnv_score" in a.obs else np.nan
        sp_df["cnv_clusters"] = (a.obs[ck].astype(object).where(a.obs[ck].notna(), "").astype(str).values
                                 if ck else "")
        qc.update({"n_low_tumor": int((~te).sum()), "n_tumor_enriched": int(te.sum()),
                   "n_cnv_clusters": int(a.obs[ck].dropna().nunique()) if ck else 0,
                   "n_clustered_spots": int(a.obs[ck].notna().sum()) if ck else 0,
                   "n_genes_cnv": r.get("n_genes_analyzed"), "n_windows": int(a.obsm["X_cnv"].shape[1])
                   if "X_cnv" in a.obsm else None})
        m = rank_tables(a, lambda g: g == "cnv_clusters")
        if len(m):
            m.insert(0, "patient", s)
            m.rename(columns={"group": "cluster"}).to_csv(OUT / f"cnv_cluster_markers_{s}.csv", index=False)
    if "moranI" in a.uns:
        m = a.uns["moranI"].copy().sort_values("I", ascending=False)
        m["rank"] = np.arange(1, len(m) + 1)
        m["n_genes_tested"] = len(m)
        m["gene"] = m.index.astype(str)
        m["sample"] = s
        if STUDY == "hgsoc":
            m.set_index("gene")[["I", "pval_norm", "rank"] + [c for c in m.columns if "fdr" in c]].to_csv(
                OUT / f"moranI_{s}.csv")
        moran_parts.append(m.reset_index(drop=True))
        rec["moran_n_genes"] = len(m)
    sp_df.to_csv(OUT / "spots" / f"{s}.csv")
    qc_rows.append(qc)
    choices.append(rec)
    print(s, rec.get("status"), best, a.n_obs, {k: qc.get(k) for k in ("n_TC", "n_LE", "n_tumor_enriched",
                                                                      "n_cnv_clusters")}, flush=True)

pd.DataFrame(choices).to_csv(OUT / "run_choices.csv", index=False)
pd.DataFrame(qc_rows).to_csv(OUT / "qc_statistics.csv", index=False)
if moran_parts:
    pd.concat(moran_parts, ignore_index=True).to_csv(
        OUT / ("moranI_results_all_samples.csv" if STUDY == "oscc" else "moranI_all.csv"), index=False)
if STUDY == "oscc":
    deg = pd.concat(deg_parts, ignore_index=True) if deg_parts else pd.DataFrame(
        columns=["sample", "group", "gene", "log2fc", "pvalue_adj"])
    deg.to_csv(OUT / "deg_tc_vs_le_top500.csv", index=False)
    for g in ("LE", "TC"):
        sig = deg[(deg["group"] == g) & (deg["pvalue_adj"] < 0.05) & (deg["log2fc"] > 0.5)]
        cnt = sig.groupby("gene")["sample"].nunique()
        cnt[cnt >= 9].sort_values(ascending=False).rename("sample").to_csv(
            OUT / f"consensus_{g.lower()}_upregulated_genes.csv", index_label="gene")
    # CellChat: every dataset analysed with analyze_cell_communication
    cc_rows = []
    for c in [c for c in calls if c["tool"] == "analyze_cell_communication"]:
        prm = params_of(c)
        cc_rows.append({"seq": c["seq"], "data_id": (c.get("arguments") or {}).get("data_id"), "is_error": c["is_error"],
                        "params": json.dumps(prm, sort_keys=True), "result": (c.get("result_text") or "")[:3000]})
        if c["is_error"]:
            continue
        did = (c.get("arguments") or {}).get("data_id")
        p = (RUN / "exports" / f"cellchat_{'le_only' if prm.get('subset_categories') == ['LE'] else 'tc_le'}.h5ad"
             if SCRIPTED else RUN / "harness_export" / f"ccc_seq{c['seq']}_{did}.h5ad")
        if not p.exists():
            continue
        cc = ad.read_h5ad(p, backed="r")
        if "ccc" not in cc.uns:
            continue
        sub = prm.get("subset_categories")
        label = ("le_only" if sub == ["LE"] else "tc_le" if sub and set(sub) == {"TC", "LE"} else
                 f"seq{c['seq']}_" + ("_".join(map(str, sub)) if sub else "all_spots"))
        if SCRIPTED:
            label = p.stem.replace("cellchat_", "")
        ccc = cc.uns["ccc"]
        md_ = ccc["method_data"]
        prob, pval = np.asarray(md_["prob_matrix"]), np.asarray(md_["pval_matrix"])
        lr_names = [str(x) for x in md_["lr_names"]]
        cts = [str(x) for x in md_["cell_type_names"]]
        lrsig = pd.DataFrame(ccc["results"]).copy()
        lrsig.index = lrsig["interaction_name"].astype(str) if "interaction_name" in lrsig else lrsig.index.astype(str)
        rows = []
        for i, so in enumerate(cts):
            for j, t in enumerate(cts):
                for k, lr in enumerate(lr_names):
                    if prob[i, j, k] > 0 and pval[i, j, k] < 0.05:
                        info = lrsig.loc[lr] if lr in lrsig.index else {}
                        rows.append({"source": so, "target": t, "ligand": info.get("ligand"),
                                     "receptor": info.get("receptor"), "prob": float(prob[i, j, k]),
                                     "pval": float(pval[i, j, k]), "interaction_name": lr,
                                     "interaction_name_2": info.get("interaction_name_2"),
                                     "pathway_name": info.get("pathway_name"), "annotation": info.get("annotation"),
                                     "evidence": info.get("evidence")})
        lr_df = pd.DataFrame(rows).sort_values(["source", "target", "prob"], ascending=[True, True, False])
        lr_df.to_csv(OUT / f"cellchat_{label}_lr_pairs.csv", index=False)
        fib = lr_df["source"].str.contains("Fibroblast|fibroblast|CAF") & lr_df["target"].str.contains("Cancer|cancer")
        fib |= lr_df["target"].str.contains("Fibroblast|fibroblast|CAF") & lr_df["source"].str.contains("Cancer|cancer")
        lr_df[fib].sort_values("prob", ascending=False).to_csv(OUT / f"cellchat_{label}_caf_cancer_interactions.csv",
                                                               index=False)
        cc_rows[-1].update({"label": label, "n_spots": cc.n_obs, "n_genes": cc.n_vars, "cell_types": json.dumps(cts),
                            "n_sig": len(lr_df), "n_fib_cancer": int(fib.sum())})
        print("cellchat", label, cc.n_obs, len(lr_df), flush=True)
    pd.DataFrame(cc_rows).to_csv(OUT / "cellchat_calls.csv", index=False)
print("COLLECT_DONE")
