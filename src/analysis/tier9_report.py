"""
RQ1 Tier 9 reports (runs/rq1_tier9/PLAN.md). Reads runs/rq1_tier9/T1, T2, T3 and writes T1/T2/T3 .txt and .json.

    python -m src.analysis.tier9_report t1|t2|t3|all
"""
from __future__ import annotations

import glob
import itertools
import json
import sys

import numpy as np
from scipy.stats import spearmanr

T9 = "runs/rq1_tier9"
T8 = "runs/rq1_tier8"
REPS, SEED = 2000, 2026
METHODS = ["eig", "gnnshap", "ig", "sx_fixed", "gnnexplainer"]
MNAME = {"eig": "EiG", "gnnshap": "GNNShap", "ig": "IG", "sx_fixed": "SX fixed", "gnnexplainer": "GNNExplainer"}
GROUPS = ["bxaic_indole", "bxaic_PAINS", "mutagenicity_dmpnn", "mutagenicity_gin", "mutagenicity_gine", "mutagenicity_gcn"]
GNAME = {"bxaic_indole": "indole D-MPNN", "bxaic_PAINS": "PAINS D-MPNN", "mutagenicity_dmpnn": "Mutagenicity D-MPNN",
         "mutagenicity_gin": "Mutagenicity GIN", "mutagenicity_gine": "Mutagenicity GINE", "mutagenicity_gcn": "Mutagenicity GCN"}
OUT = []


def P(s=""):
    OUT.append(s); print(s)


def f3(v):
    return "  nan" if v is None or not np.isfinite(v) else f"{v:.3f}"


def ci(t):
    return f"{t[0]:+.3f} [{t[1]:+.3f}, {t[2]:+.3f}]"


# ------------------------------------------------------------------------------------------- T1
def load_group(g):
    """list over seeds of dicts of per-molecule arrays (molecules without an AUROC dropped)."""
    out = []
    for f in sorted(glob.glob(f"{T9}/T1/{g}_s*.npz"), key=lambda s: int(s.rsplit("_s", 1)[1][:-4])):
        z = np.load(f); ok = np.isfinite(z["eig__merged"])
        for w in METHODS:
            ok &= np.isfinite(z[f"{w}__merged"]) & np.isfinite(z[f"{w}__mincopy"])
        d = {"n_atoms": z["n_atoms"][ok], "two": (z["n_comp"][ok] >= 2), "dropped": int(np.sum(~ok)), "n": int(len(ok))}
        for w in METHODS:
            d[f"{w}__merged"] = z[f"{w}__merged"][ok]; d[f"{w}__mincopy"] = z[f"{w}__mincopy"][ok]
        out.append(d)
    return out


def bin_edges(seeds):
    na = np.concatenate([d["n_atoms"][d["two"]] for d in seeds])
    return np.quantile(na, [1 / 3, 2 / 3]), na


def binned_diff(x, b, two, w):
    """sum_b w_b [mean x(1 group, b) - mean x(2+, b)] / sum w_b over bins with both strata."""
    num = den = 0.0
    for k in range(3):
        a = x[(b == k) & ~two]; c = x[(b == k) & two]
        if len(a) and len(c):
            num += w[k] * (a.mean() - c.mean()); den += w[k]
    return num / den if den else np.nan


def hboot_binned(seeds, key, edges, w):
    """Point and 95% CI of binned_diff; replicate = seeds with replacement, then molecules within seed and stratum."""
    xs = [key(d) for d in seeds]; bs = [np.digitize(d["n_atoms"], edges, right=True) for d in seeds]; ts = [d["two"] for d in seeds]
    pt = binned_diff(np.concatenate(xs), np.concatenate(bs), np.concatenate(ts), w)
    rng = np.random.default_rng(SEED); S = len(seeds); vals = []
    I1 = [np.flatnonzero(~t) for t in ts]; I2 = [np.flatnonzero(t) for t in ts]
    for _ in range(REPS):
        X, B, T = [], [], []
        for s in rng.integers(0, S, S):
            for I in (I1[s], I2[s]):
                if len(I):
                    j = rng.choice(I, len(I)); X.append(xs[s][j]); B.append(bs[s][j]); T.append(ts[s][j])
        vals.append(binned_diff(np.concatenate(X), np.concatenate(B), np.concatenate(T), w))
    vals = np.array(vals)
    return pt, float(np.nanpercentile(vals, 2.5)), float(np.nanpercentile(vals, 97.5))


def hboot_mean2(seeds, key):
    """Pooled mean of key over 2+ group molecules; replicate = seeds, then 2+ molecules within seed."""
    xs = [key(d)[d["two"]] for d in seeds]; pt = float(np.concatenate(xs).mean())
    rng = np.random.default_rng(SEED); S = len(seeds); vals = []
    for _ in range(REPS):
        v = [xs[s][rng.integers(0, len(xs[s]), len(xs[s]))] for s in rng.integers(0, S, S) if len(xs[s])]
        vals.append(np.concatenate(v).mean())
    return pt, float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))


def t1():
    R8 = json.load(open(f"{T8}/T4.json"))["hide"]
    res = {}
    P("RQ1 Tier 9, T1: real-data redundancy test on the stored Tier 5 N1 explanations (runs/rq1_tier9/PLAN.md)")
    P("Per-molecule AUROC of the stored atom scores; GT groups = connected components of node_gt_mask.")
    P("Merged = all GT atoms vs non-GT atoms; min-copy = min over groups of (one group vs non-GT atoms).")
    P("Means are over molecules pooled across seeds. CIs: hierarchical bootstrap (seeds, then molecules within seed and stratum),")
    P(f"{REPS} reps, seed {SEED}, 95% percentile.")
    for g in GROUPS:
        S = load_group(g); edges, na2 = bin_edges(S); bins_all = np.digitize(na2, edges, right=True)
        w = np.array([np.sum(bins_all == k) for k in range(3)], float)
        n = sum(d["n"] for d in S); n2 = sum(int(d["two"].sum()) for d in S); drop = sum(d["dropped"] for d in S)
        r = {"n": n, "n_2plus": n2, "dropped": drop, "edges": edges.tolist(), "weights": w.tolist(), "seeds": len(S)}
        P(); P(f"== {GNAME[g]}: {len(S)} seeds, {n} molecules, {n2} with 2+ groups, {drop} without an AUROC (left out)")
        P(f"   atom-count bins (from the 2+ molecules): <= {edges[0]:.1f} | <= {edges[1]:.1f} | larger; 2+ molecules per bin "
          + "/".join(str(int(v)) for v in w))
        pool = {k: np.concatenate([d[k] for d in S]) for k in S[0] if isinstance(S[0][k], np.ndarray)}
        two = pool["two"]; b = np.digitize(pool["n_atoms"], edges, right=True)
        P("   1-group molecules per bin: " + "/".join(str(int(np.sum((b == k) & ~two))) for k in range(3)))
        P(f"   {'method':<13}{'merged 1':>10}{'merged 2+':>10}{'min-copy 2+':>12}   binned 1 - 2+ (merged)")
        r["methods"] = {}
        for m in METHODS:
            a1 = float(pool[f"{m}__merged"][~two].mean()); a2 = float(pool[f"{m}__merged"][two].mean())
            mc = float(pool[f"{m}__mincopy"][two].mean())
            bd = hboot_binned(S, lambda d, m=m: d[f"{m}__merged"], edges, w)
            r["methods"][m] = {"merged_1": a1, "merged_2": a2, "mincopy_2": mc, "binned_diff": bd}
            P(f"   {MNAME[m]:<13}{f3(a1):>10}{f3(a2):>10}{f3(mc):>12}   {ci(bd)}")
        did = hboot_binned(S, lambda d: d["eig__merged"] - d["gnnshap__merged"], edges, w)
        did_mc = hboot_binned(S, lambda d: d["eig__mincopy"] - d["gnnshap__mincopy"], edges, w)
        p3 = hboot_mean2(S, lambda d: d["eig__mincopy"] - d["gnnshap__mincopy"])
        r.update({"DiD": did, "DiD_mincopy": did_mc, "eig_minus_gnnshap_mincopy_2plus": p3,
                  "R_all2": R8[g]["R"][0], "R_exactly2": R8[g]["R_exactly2"][0]})
        P(f"   DiD [EiG - GNNShap](1) - [EiG - GNNShap](2+), merged AUROC: {ci(did)}")
        P(f"   DiD on min-copy AUROC:                                  {ci(did_mc)}")
        P(f"   2+ molecules, EiG - GNNShap min-copy AUROC (pooled mean): {ci(p3)}")
        res[g] = r
    # predictions
    P(); P("PREDICTIONS")
    d = res["bxaic_indole"]["DiD"]; h1 = d[0] > 0 and d[1] > 0
    P(f"P-1  indole D-MPNN DiD > 0 with CI above 0: DiD = {ci(d)} -> {'HELD' if h1 else 'FAILED'}")
    D = np.array([res[g]["DiD"][0] for g in GROUPS]); R = np.array([res[g]["R_all2"] for g in GROUPS])
    R2 = np.array([res[g]["R_exactly2"] for g in GROUPS])
    rho = float(spearmanr(D, R).statistic); rho2 = float(spearmanr(D, R2).statistic)
    perm = [spearmanr(D, R[list(q)]).statistic for q in itertools.permutations(range(6))]
    p_one = float(np.mean(np.array(perm) <= rho + 1e-12))
    h2 = rho < 0
    P("P-2  Spearman rho(DiD, Tier 8 R all 2+) < 0 (6 points, descriptive):")
    for g in GROUPS:
        P(f"       {GNAME[g]:<22} DiD {res[g]['DiD'][0]:+.3f}   R {res[g]['R_all2']:.3f}   (R exactly 2: {res[g]['R_exactly2']:.3f})")
    P(f"     rho = {rho:+.3f} (exact permutation share with rho <= observed: {p_one:.3f}); vs R exactly 2: rho = {rho2:+.3f}"
      f" -> {'HELD' if h2 else 'FAILED'}")
    p3 = res["bxaic_indole"]["eig_minus_gnnshap_mincopy_2plus"]
    v3 = "HELD" if (p3[0] < 0 and p3[2] < 0) else ("HELD on the point estimate only" if p3[0] < 0 else "FAILED")
    P(f"P-3  indole 2+ molecules, EiG min-copy AUROC < GNNShap min-copy AUROC: EiG - GNNShap = {ci(p3)} -> {v3}")
    res["verdicts"] = {"P-1": "HELD" if h1 else "FAILED", "P-2": "HELD" if h2 else "FAILED", "P-3": v3,
                       "rho": rho, "rho_exactly2": rho2, "perm_share": p_one}
    return res


# ------------------------------------------------------------------------------------------- T2
def t2():
    res = {}
    P("RQ1 Tier 9, T2: share of molecules with 2+ separate GT groups (connected components of the GT atom mask)")
    P("Denominator: molecules with a non-empty GT mask, whole dataset (WOMBAT: all rows of the shipped positive CSVs).")
    P(); P(f"{'dataset':<26}{'molecules':>10}{'with GT':>9}{'2+ groups':>11}{'share':>8}   second column")
    names = ["mutag_graphxai", "mutagenicity_graphxai"] + [f"bxaic_{t}" for t in ("B", "P", "X", "indole", "PAINS", "rings-count", "rings-max")]
    for dname in names:
        z = np.load(f"{T9}/T2/{dname}.npz"); n = int(z["n_all"]); ng = len(z["mol_idx"]); k = int(np.sum(z["n_comp"] >= 2))
        r = {"n_all": n, "n_gt": ng, "n_2plus": k, "share": k / ng if ng else np.nan}
        extra = ""
        if dname == "mutagenicity_graphxai":
            km = int(np.sum(z["n_motif"] >= 2)); r["share_2plus_motifs"] = km / ng; extra = f"2+ GraphXAI motifs: {km} ({km / ng:.3f})"
        P(f"{dname:<26}{n:>10}{ng:>9}{k:>11}{r['share']:>8.3f}   {extra}")
        res[dname] = r
    P(); P("WOMBAT positives; second column = Tier 8 copy strata S2d + S2m (2+ copies, at least one pair sharing no atom)")
    P(f"{'pattern':<26}{'rows':>10}{'w/ value':>9}{'2+ groups':>11}{'share':>8}   S2d+S2m (share)   S2d only")
    for p in range(1, 15):
        z = np.load(f"{T9}/T2/wombat_P{p}.npz"); ok = z["has_value"] == 1; nv = int(ok.sum()); k = int(np.sum(z["n_comp"][ok] >= 2))
        st = z["stratum"][ok]; kc = int(np.isin(st, ["S2d", "S2m"]).sum()); kd = int(np.sum(st == "S2d"))
        res[f"wombat_P{p}"] = {"rows": int(len(ok)), "n_value": nv, "n_2plus": k, "share": k / nv, "n_S2d_S2m": kc, "share_S2d_S2m": kc / nv,
                               "n_S2d": kd}
        P(f"{'WOMBAT pattern ' + str(p):<26}{len(ok):>10}{nv:>9}{k:>11}{k / nv:>8.3f}   {kc:>6} ({kc / nv:.3f})   {kd:>6}")
    return res


# ------------------------------------------------------------------------------------------- T3
TESTABLE = [p for p in range(1, 15) if p not in (2, 3, 5)]


def t3():
    res = {}
    P("RQ1 Tier 9, T3: WOMBAT peel and repeat for occlusion and EiG (Tier 8 T2 molecules: first 1,000 positives per pattern)")
    P("Peel: zero the hidden atoms (bonds kept); hide the positive-score connected set holding the argmax; stop at f <= 1e-6,")
    P("when no atom has a positive score (stalled), or after 5 rounds. Merged: earlier round first, then that round's score.")
    P("Tier 8 = the same method without peeling (one round), same molecules.")
    for r in ("r1", "r2"):
        for m in ("occ", "eig"):
            P(); P(f"== {('occlusion' if m == 'occ' else 'EiG')}, readout {r}")
            P(f"   {'pat':<4}{'n S1':>6}{'AUROC S1':>9}{'AP S1':>7}{'n S2d':>7}{'AUROC S2d':>10}{'Tier 8':>8}{'AP S2d':>8}{'APbase':>8}"
              f"{'reached0':>10}{'stalled':>9}{'cap':>6}{'rounds':>8}   S2o / S2m AUROC")
            hits = 0; det = []
            for p in range(1, 15):
                z = np.load(f"{T9}/T3/P{p}_{r}_{m}.npz"); st = z["stratum"]; ok = np.isfinite(z["auroc"])
                t8 = np.load(f"{T8}/T2/P{p}_{r}_{m}.npz"); t8a = dict(zip(t8["row"].astype(int), t8["auroc"]))
                c = {}
                for s in ("S1", "S2d", "S2o", "S2m"):
                    k = ok & (st == s); rows = z["row"][k].astype(int)
                    c[s] = {"n": int(k.sum()), "auroc": float(z["auroc"][k].mean()) if k.any() else np.nan,
                            "ap": float(z["ap"][k].mean()) if k.any() else np.nan, "apb": float(z["apb"][k].mean()) if k.any() else np.nan,
                            "tier8": float(np.nanmean([t8a[i] for i in rows])) if k.any() else np.nan,
                            "reached0": float(np.mean(z["stop"][k] == 0)) if k.any() else np.nan,
                            "stalled": float(np.mean(z["stop"][k] == 1)) if k.any() else np.nan,
                            "cap": float(np.mean(z["stop"][k] == 2)) if k.any() else np.nan,
                            "rounds": float(z["rounds"][k].mean()) if k.any() else np.nan}
                testable = p in TESTABLE and c["S1"]["n"] >= 5 and c["S2d"]["n"] >= 5
                hit = testable and c["S2d"]["auroc"] >= 0.95; hits += hit
                det.append(f"P{p}:{'hit' if hit else ('miss' if testable else ('n<5' if p in TESTABLE else 'untestable'))}")
                a, d = c["S1"], c["S2d"]
                P(f"   {p:<4}{a['n']:>6}{f3(a['auroc']):>9}{f3(a['ap']):>7}{d['n']:>7}{f3(d['auroc']):>10}{f3(d['tier8']):>8}{f3(d['ap']):>8}{f3(d['apb']):>8}"
                  f"{f3(d['reached0']):>10}{f3(d['stalled']):>9}{f3(d['cap']):>6}{f3(d['rounds']):>8}   "
                  f"{f3(c['S2o']['auroc'])} ({c['S2o']['n']}) / {f3(c['S2m']['auroc'])} ({c['S2m']['n']})")
                res[f"P{p}|{r}|{m}"] = c
            v = "HELD" if hits >= 9 else "FAILED"
            res[f"P-4|{r}|{m}"] = {"hits": int(hits), "of": 11, "verdict": v, "detail": det}
            P(f"   P-4 ({m}, {r}): S2d AUROC >= 0.95 in {hits} of 11 testable patterns -> {v}   [{' '.join(det)}]")
    P(); P("P-4 verdicts: " + "; ".join(f"{k.split('|')[2]} {k.split('|')[1]}: {v['hits']}/11 {v['verdict']}"
                                       for k, v in res.items() if k.startswith("P-4")))
    return res


def write(name, res):
    open(f"{T9}/{name}.txt", "w").write("\n".join(OUT) + "\n")
    json.dump(res, open(f"{T9}/{name}.json", "w"), indent=1, default=float)
    OUT.clear()


if __name__ == "__main__":
    what = sys.argv[1] if len(sys.argv) > 1 else "all"
    for name, fn in (("T1", t1), ("T2", t2), ("T3", t3)):
        if what in (name.lower(), "all"):
            write(name, fn())
