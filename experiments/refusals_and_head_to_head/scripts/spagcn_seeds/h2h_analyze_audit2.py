"""30-seed expected value of the Fig. 2 arms, adding integration/audit2 e8e86a2.

Arms: OLD (1.5.9), NEW (1.7.0 6cfea3c), UP (upstream tutorial input), AUD (audit2):
the agent arm uses AUDA (load_data > identify_spatial_domains input) and the single
call AUDS (read_h5ad > identify_spatial_domains input). Writes *_audit2.csv only.
Run on arseven (sbatch): reads results/h2h_seeds and the wrapper captures.
"""
import glob
import itertools
import json

import numpy as np
import pandas as pd
from sklearn.metrics import adjusted_rand_score as ARI

F = "$CHATSPATIAL_WORK_DIR/spagcn_forensics"
rng = np.random.default_rng(0)
NB = 10000
S = pd.DataFrame([json.load(open(f)) for f in glob.glob(f"{F}/results/h2h_seeds/*/*.json")])
S["section"] = S.section.astype(str)
S.to_csv(f"{F}/results/h2h_seed_scores_audit2.csv", index=False)
print("runs:", S.groupby(["variant", "n"]).size().to_dict())
pr = pd.read_csv(f"{F}/results/h2h_per_run_v170.csv")
pr["section"] = pr.section.astype(str)
pr["n_dom"] = [json.loads(p).get("n_domains") if isinstance(p, str) else None for p in pr.domain_params]
secs = sorted(pr.section.unique())
seeds = sorted(S.seed.unique())
VAR = {"OLD": ("OLD", "OLD"), "NEW": ("NEW", "NEW"), "UP": ("UP", "UP"), "AUD": ("AUDA", "AUDS")}
COL = {"chatspatial": "ari_refined", "chatspatial_single": "ari"}

# seed-100 direct run == ChatSpatial wrapper run on the same code (identity check)
print("\nSeed-100 direct vs audit2 wrapper capture (partition ARI, ARI vs truth):")
for v, arm, col in [("AUDS", "XAS", "pred"), ("AUDA", "XAA", "pred"), ("AUDA", "XAA", "refined_cs")]:
    out = []
    for sid in secs:
        w = pd.read_csv(f"{F}/results/wrapper/{arm}/{sid}_s100.csv").set_index("barcode")[col].astype(str)
        d = pd.read_csv(f"{F}/results/h2h_seeds/{v}_n7/{sid}_s100.csv").set_index("barcode")[col].astype(str)
        out.append(ARI(w, d.reindex(w.index)))
    print(f"  {v} {col}: min partition ARI {min(out):.4f} over 12 sections")
gene_info = {}
for arm in ["XN", "XAS", "XAA"]:
    j = json.load(open(f"{F}/results/wrapper/{arm}/151673_s100.spagcn_input.json"))
    gene_info[arm] = (j["n_vars"], j["n_genes_after_ez_prefilter"], j["first_genes"][:3])
print("genes at ez_mode entry / after SpaGCN prefilter (151673):", gene_info)


def pct(vals, x):
    vals = np.asarray(vals)
    return 100.0 * (np.sum(vals < x) + 0.5 * np.sum(vals == x)) / len(vals)


rows = []
for (sid, n), d in S.groupby(["section", "n"]):
    r = {"section": sid, "n_domains_passed": n}
    for v in ["OLD", "NEW", "UP", "AUDS", "AUDA"]:
        dv = d[d.variant == v]
        if not len(dv):
            continue
        for m, col in [("single", "ari"), ("agent", "ari_refined")]:
            r[f"{v}_{m}_mean"], r[f"{v}_{m}_sd"] = dv[col].mean(), dv[col].std()
            s100 = float(dv[dv.seed == 100][col].iloc[0])
            r[f"{v}_{m}_s100"], r[f"{v}_{m}_s100_pct"] = s100, pct(dv[col], s100)
    rows.append(r)
T = pd.DataFrame(rows)
T.to_csv(f"{F}/results/h2h_seed_per_section_audit2.csv", index=False)
pd.set_option("display.width", 250)
print(T[["section", "n_domains_passed"] + [c for c in T.columns if c.startswith(("AUDA_agent", "AUDS_single"))]].round(3).to_string(index=False))


def paired(a, b):
    d = np.asarray(a) - np.asarray(b)
    boots = [rng.choice(d, len(d)).mean() for _ in range(NB)]
    obs = abs(d.mean())
    cnt = sum(abs((d * np.array(sg)).mean()) >= obs - 1e-12 for sg in itertools.product([1, -1], repeat=len(d)))
    return f"{d.mean():+.4f} [{np.percentile(boots, 2.5):+.4f},{np.percentile(boots, 97.5):+.4f}] P={cnt / 2 ** len(d):.3f} {(d > 0).sum()}/12"


print("\nSection-paired contrasts at n_domains=7, seed-averaged:")
T7 = T[T.n_domains_passed == 7].sort_values("section")
for m, vmap in [("agent", {"AUD": "AUDA"}), ("single", {"AUD": "AUDS"})]:
    for a, b in [("AUD", "NEW"), ("AUD", "OLD"), ("AUD", "UP"), ("NEW", "OLD")]:
        va, vb = vmap.get(a, a), vmap.get(b, b)
        print(f"  {m:6s} {a}-{b}: {paired(T7[f'{va}_{m}_mean'], T7[f'{vb}_{m}_mean'])}")

# expected arm means and seed lottery


def arm_draws(system, variant, idx):
    """idx: (B, 12) seed indices; returns per-draw section means (B, 12)."""
    col = COL[system]
    d = pr[pr.system == system]
    out = np.zeros((idx.shape[0], len(secs)))
    for j, s in enumerate(secs):
        ds = d[d.section == s]
        acc = np.full(idx.shape[0], ds[ds.method != "spagcn"].ari.sum())
        for n, c in ds[ds.method == "spagcn"].n_dom.value_counts().items():
            vals = S[(S.variant == variant) & (S.section == s) & (S.n == int(n))].set_index("seed")[col].reindex(seeds).values
            acc = acc + c * (vals.mean() if idx is None else vals[idx[:, j]])
        out[:, j] = acc / len(ds)
    return out


comp = {c: pr[pr.system == c].groupby("section").ari.mean().reindex(secs).values for c in ["stagent", "spatialagent"]}
B = 20000
idx = rng.integers(0, len(seeds), size=(B, len(secs)))
i100 = np.full((1, len(secs)), seeds.index(100))
res = []
for system in ["chatspatial", "chatspatial_single"]:
    for arm, (va, vs) in VAR.items():
        v = va if system == "chatspatial" else vs
        draws = arm_draws(system, v, idx)
        mean_draw = draws.mean(1)
        sec_avg = np.array([arm_draws(system, v, np.arange(len(seeds))[:, None].repeat(len(secs), 1))[:, j].mean()
                            for j in range(len(secs))])
        s100 = arm_draws(system, v, i100)[0]
        row = {"system": system, "arm": arm, "variant": v, "seedavg_mean": sec_avg.mean(), "seed100_mean": s100.mean(),
               "lottery_sd": mean_draw.std(), "lottery_2.5": np.percentile(mean_draw, 2.5),
               "lottery_97.5": np.percentile(mean_draw, 97.5),
               "seed100_percentile": 100 * (mean_draw < s100.mean()).mean()}
        if system == "chatspatial":
            for c, cv in comp.items():
                row[f"seedavg_vs_{c}"] = paired(sec_avg, cv)
                row[f"seed100_vs_{c}"] = paired(s100, cv)
            row["p_draw_ge_stagent"] = float((mean_draw >= comp["stagent"].mean()).mean())
        res.append(row)
R = pd.DataFrame(res)
R.to_csv(f"{F}/results/h2h_expected_arms_audit2.csv", index=False)
print("\ncompetitors:", {c: round(v.mean(), 4) for c, v in comp.items()})
print(R.T.to_string())
