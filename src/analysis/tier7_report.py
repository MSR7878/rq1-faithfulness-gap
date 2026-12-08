"""
RQ1 Tier 7 reports (runs/rq1_tier7/PLAN.md).
    python -m src.analysis.tier7_report T1|T2      -> runs/rq1_tier7/<ITEM>.txt / .json
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np
import torch
from scipy.stats import kendalltau, spearmanr

from . import revision_analysis as RA
from . import tier2_common as C
from .tier2_report import fmt_ci
from .tier4_report import holm_counts
from .tier7 import N1_GROUPS, T2R, T6R, T7, group_of, n1_units, stored_partA

LOG = []
SH = {"gnnexplainer": "GNN", "pgexplainer": "PG", "sx_fixed": "SX fixed", "sal": "Saliency", "ig": "IG", "ixg": "IxG", "eig": "EiG",
      "gnnshap": "GNNShap", "gstarx": "GStarX", "same": "SAME", "randnode": "random-node"}
GL = {"bxaic_indole": "indole D-MPNN", "bxaic_indole_gin": "indole GIN", "bxaic_indole_gine": "indole GINE", "bxaic_indole_gcn": "indole GCN",
      "bxaic_PAINS": "PAINS D-MPNN", "bxaic_PAINS_gin": "PAINS GIN", "bxaic_PAINS_gine": "PAINS GINE", "bxaic_PAINS_gcn": "PAINS GCN",
      "mutagenicity_dmpnn": "Mutagenicity D-MPNN", "mutagenicity_gin": "Mutagenicity GIN", "mutagenicity_gine": "Mutagenicity GINE",
      "mutagenicity_gcn": "Mutagenicity GCN", "mutag_graphxai": "MUTAG-GT D-MPNN"}
FIX8 = ["gnnexplainer", "pgexplainer", "sx_fixed", "sal", "ig", "ixg", "eig", "gnnshap"]
RULES3 = ["R1", "R2", "R3"]
SPACES = ["prob", "logit"]


def P(s=""):
    print(s, flush=True); LOG.append(s)


def save(name, rep):
    open(f"{T7}/{name}.txt", "w").write("\n".join(LOG) + "\n")
    json.dump(rep, open(f"{T7}/{name}.json", "w"), indent=1, default=float)


# ------------------------------------------------------------------------------------------------ T1
def flags():
    m = json.load(open("runs/rq1_tier4/M1.json"))["models"]; out = {}
    for key, v in m.items():
        t, a = key.split("|")
        if a != "dmpnn" and v["miss_bar"]:
            out[f"bxaic_{t}_{a}"] = v["miss_bar"]
    return out


def unit_taus(u):
    """{variant|space|rule: tau} for the unit, and the methods used."""
    F = np.load(f"runs/rq1_tier5/N1/fid/{u}.npz"); X = np.load(f"{T7}/T1/fid_ixg/{u}.npz"); G = np.load(f"runs/rq1_tier5/N1/gea/{u}.npz")
    mols = [int(m) for m in F["mol_idx"]]
    if [int(m) for m in X["mol_idx"]] != mols:
        raise RuntimeError(f"{u}: IxG Fid molecules differ")
    meth = FIX8 + (["gstarx"] if "gstarx_R1_fidp_prob" in F.files else [])

    def fid(w, rule, sp, src=None):
        z = src if src is not None else (X if w == "ixg" else F); return np.asarray(z[f"{w}_{rule}_fidp_{sp}"], float)

    def gea(w, ms):
        pos = {int(m): i for i, m in enumerate(G[f"{w}__mols"])}; miss = [m for m in ms if m not in pos]
        if miss:
            raise RuntimeError(f"{u} {w}: {len(miss)} molecules without GEA")
        return np.array([G[f"{w}__gea"][pos[m]] for m in ms], float)
    out = {}
    for sp in SPACES:
        for rule in RULES3:
            for var, ws in (("primary", meth), ("fixed8", FIX8)):
                a = [np.nanmean(fid(w, rule, sp)) for w in ws]; b = [np.nanmean(gea(w, mols)) for w in ws]
                out[f"{var}|{sp}|{rule}"] = float(kendalltau(a, b).correlation)
            fs = f"runs/rq1_tier5/N1/fid/{u}__same.npz"
            if os.path.exists(fs):
                S = np.load(fs); sl = [int(m) for m in S["mol_idx"]]; ix = [mols.index(m) for m in sl]
                a = [np.nanmean(fid(w, rule, sp)[ix]) for w in meth] + [np.nanmean(fid("same", rule, sp, S))]
                b = [np.nanmean(gea(w, sl)) for w in meth] + [np.nanmean(gea("same", sl))]
                out[f"same_slice|{sp}|{rule}"] = float(kendalltau(a, b).correlation)
    return out, meth


def unit_gap(u):
    f = stored_partA(u) or f"{T7}/T1/partA/{u}.npz"; z = np.load(f)
    d = np.asarray(z["delta_gt_R2"], float) - np.asarray(z["null_conn_R2"], float); m = np.abs(np.asarray(z["m_full"], float)); ok = ~np.isnan(d)
    return {"primary": float(np.mean(d[ok]) / np.mean(m[ok])), "secondary": float(np.median(d[ok] / m[ok])), "n": int(ok.sum()),
            "source": "stored" if stored_partA(u) else "tier7"}


def rho_ci(x, y, reps=2000, perms=10000, seed=2026):
    x, y = np.asarray(x, float), np.asarray(y, float); r = float(spearmanr(x, y).correlation); rng = np.random.default_rng(seed); bs = []
    for _ in range(reps):
        i = rng.integers(0, len(x), len(x))
        if len(np.unique(x[i])) > 1 and len(np.unique(y[i])) > 1:
            bs.append(spearmanr(x[i], y[i]).correlation)
    pr = np.array([spearmanr(x, rng.permutation(y)).correlation for _ in range(perms)])
    return r, float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5)), float((np.sum(pr >= r) + 1) / (perms + 1))


def T1():
    units = n1_units(); fl = flags(); rep = {"units": {}, "groups": {}, "rho": {}}
    for u in units:
        t, meth = unit_taus(u); rep["units"][u] = {"tau": t, "gap": unit_gap(u), "methods": meth}
    P("T1 -- KENDALL TAU (Fid+ ranking vs GEA ranking of the methods) AGAINST THE RELIANCE GAP; 85 Tier 5 N1 units in 13 groups")
    P("  tau: methods ranked by mean Fid+ and by mean GEA (top-25%) on the unit's 100-molecule subset; Kendall tau-b.")
    P("    primary = GNN, PG (logit), SX fixed, Saliency, IG, IxG, EiG, GNNShap (+ GStarX in seeds 0-4); fixed8 = without GStarX;")
    P("    same_slice = primary + SAME on SAME's 25-molecule slice (seeds 0-4).")
    P("  gap: Part A, R2: mean(delta_gt - null_conn) / mean(|m_full|) over the unit's GT test molecules (primary); median of the per-molecule ratio (secondary).")
    src = [rep["units"][u]["gap"]["source"] for u in units]
    P(f"  gap source: {src.count('stored')} units stored (runs/rq1_reliance_fidelity, runs/rq1_followups), {src.count('tier7')} computed in Tier 7")
    P("  Part A identity check: not bitwise (GPU float noise); see T1/partA_check.json and the PLAN addendum.")
    P(f"\n  [groups] mean over seeds (tau in probability space, primary set)")
    P(f"  {'group':<22}{'seeds':>6}{'gap':>9}{'gap (median)':>14}{'tau R1':>9}{'tau R2':>9}{'tau R3':>9}{'fixed8 R2':>11}   flag")
    for g in N1_GROUPS:
        us = [u for u in units if group_of(u) == g]; R = [rep["units"][u] for u in us]
        o = {"seeds": len(us), "gap": float(np.mean([r["gap"]["primary"] for r in R])), "gap_sec": float(np.mean([r["gap"]["secondary"] for r in R]))}
        for k in R[0]["tau"]:
            v = [r["tau"].get(k, np.nan) for r in R]; o[f"tau|{k}"] = float(np.nanmean(v)) if not np.all(np.isnan(v)) else np.nan
        rep["groups"][g] = o; f = f"misses the accuracy bar in seeds {fl[g]}" if g in fl else ""
        P(f"  {GL[g]:<22}{o['seeds']:>6}{o['gap']:>9.3f}{o['gap_sec']:>14.3f}{o['tau|primary|prob|R1']:>9.3f}{o['tau|primary|prob|R2']:>9.3f}"
          f"{o['tau|primary|prob|R3']:>9.3f}{o['tau|fixed8|prob|R2']:>11.3f}   {f}")
    P("\n  [rho] Spearman rho between tau and the gap. unit = over units (seeds not independent; descriptive); group = over the 13 group means,")
    P("        with a 95% CI from resampling groups and a one-sided permutation p (rho_perm >= rho); 'no MUTAG' = 12 groups")
    P(f"  {'tau':<11}{'space':<7}{'rule':<6}{'gap':<10}{'unit rho':>9}{'units':>7}{'group rho [95% CI]':>28}{'perm p':>8}{'no MUTAG':>10}")
    for var in ("primary", "fixed8", "same_slice"):
        for sp in SPACES:
            for rule in RULES3:
                for gk, gname in (("primary", "primary"), ("secondary", "median")):
                    k = f"{var}|{sp}|{rule}"; us = [u for u in units if k in rep["units"][u]["tau"]]
                    ut = [rep["units"][u]["tau"][k] for u in us]; ug = [rep["units"][u]["gap"][gk] for u in us]
                    gs = [g for g in N1_GROUPS if any(group_of(u) == g for u in us)]
                    gt = [np.mean([rep["units"][u]["tau"][k] for u in us if group_of(u) == g]) for g in gs]
                    gg = [np.mean([rep["units"][u]["gap"][gk] for u in us if group_of(u) == g]) for g in gs]
                    ur = float(spearmanr(ut, ug).correlation); r, lo, hi, p = rho_ci(gt, gg)
                    keep = [i for i, g in enumerate(gs) if g != "mutag_graphxai"]; nm = float(spearmanr([gt[i] for i in keep], [gg[i] for i in keep]).correlation)
                    rep["rho"][f"{k}|{gk}"] = {"unit": ur, "n_units": len(us), "group": r, "ci": [lo, hi], "perm_p": p, "n_groups": len(gs), "no_mutag": nm}
                    P(f"  {var:<11}{sp:<7}{rule:<6}{gname:<10}{ur:>9.3f}{len(us):>7}{f'{r:+.3f} [{lo:+.3f}, {hi:+.3f}]':>28}{p:>8.4f}{nm:>10.3f}"
                      + ("" if len(gs) == 13 else f"   ({len(gs)} groups)"))
    cells = {rule: rep["rho"][f"primary|prob|{rule}|primary"]["group"] for rule in RULES3}
    held = all(v > 0.4 for v in cells.values())
    P("\n  P-T1 (group-level rho > 0.4 under each of R1, R2 and R3; primary tau, probability space, primary gap):")
    for rule, v in cells.items():
        P(f"    {rule}: rho = {v:+.3f} -> {'> 0.4' if v > 0.4 else 'not > 0.4'}")
    P(f"  P-T1 {'HELD' if held else 'FAILED'} ({sum(v > 0.4 for v in cells.values())} of 3)")
    rep["P-T1"] = {"held": held, "rho": cells}
    save("T1", rep)


# ------------------------------------------------------------------------------------------------ T2
T2G = ["mutagenicity_dmpnn", "bxaic_indole", "bxaic_PAINS", "bxaic_indole_gcn", "bxaic_PAINS_gcn", "mutagenicity_gcn"]
T2M = ["gnnexplainer", "pgexplainer", "sx_fixed", "sal", "ig", "ixg", "eig", "gnnshap", "gstarx", "same"]
RULES4 = ["R1", "R2", "R3", "F"]


def t2_arrays(u):
    """(method, rule, metric, space) -> (method values, random-node values) per molecule, on the same molecules."""
    M = np.load(f"{T7}/T2/fid/{u}.npz"); Fz = np.load(f"{T7}/T2/F/{u}.npz"); fs = f"{T7}/T2/fid/{u}__same.npz"
    S = np.load(fs) if os.path.exists(fs) else None; mols = [int(m) for m in M["mol_idx"]]
    if [int(m) for m in Fz["mol_idx"]] != mols:
        raise RuntimeError(f"{u}: F molecules differ")
    out = {}; meth = [w for w in T2M if f"{w}_R1_fidp_prob" in M.files or (w == "same" and S is not None)]
    for w in meth:
        for mt in ("fidp", "fidm"):
            for sp in SPACES:
                for rule in RULES3:
                    if w == "same":
                        ix = [mols.index(int(m)) for m in S["mol_idx"]]
                        out[(w, rule, mt, sp)] = (np.asarray(S[f"same_{rule}_{mt}_{sp}"], float), np.asarray(M[f"randnode_{rule}_{mt}_{sp}"], float)[ix])
                    else:
                        out[(w, rule, mt, sp)] = (np.asarray(M[f"{w}_{rule}_{mt}_{sp}"], float), np.asarray(M[f"randnode_{rule}_{mt}_{sp}"], float))
                a = np.asarray(Fz[f"{w}_F_{mt}_{sp}"], float); b = np.asarray(Fz[f"randnode_F_{mt}_{sp}"], float); ok = ~np.isnan(a)
                out[(w, "F", mt, sp)] = (a[ok], b[ok])
    return out, meth, Fz


def reset_info(u):
    from .tier7 import reset_ckpt
    ck = torch.load(reset_ckpt(u), map_location="cpu", weights_only=False); m = ck.get("metrics", {}) or {}
    return m.get("test_acc", np.nan), m.get("test_auroc", np.nan)


def T2():
    rep = {"cells": {}, "missing": []}
    P("T2 -- METRIC SANITY CHECK ON FULL-RESET MODELS: Fid+ and Fid- of the method's top-25% minus random-node (20 random rankings / k-sets, same molecules)")
    P("  R1 delete, R2 zero features, R3 mean fill (run_fid); F = Tier 3 bounded rule (cap floor(N/2), zero fill) applied to the reset model itself (no fine-tune).")
    P("  F's Fid- is not comparable with R2's. Hierarchical bootstrap over the 5 seeds; counts = method higher/lower/n.s. than random-node,")
    P("  Holm per seed and (unit, method, space) over 4 rules x 2 metrics = 8. 'not at random' = CI excludes 0.")
    P("  Molecules: the unit's 100-molecule subset; SAME on its 25-molecule slice (random-node restricted to the slice).")
    for g in T2G:
        us = [f"{g}_s{s}" for s in range(5)]; A = [t2_arrays(u) for u in us]; meth = A[0][1]
        for w in T2M:
            if w not in meth:
                rep["missing"].append(f"{GL[g]} | {SH[w]}")
        acc = [reset_info(u) for u in us]; pos = [float(np.mean(a[2]["pred"] == 1)) for a in A]
        P(f"\n  {GL[g]}: reset test accuracy {[round(float(x[0]), 3) for x in acc]}, AUROC {[round(float(x[1]), 3) for x in acc]}; "
          f"share predicted class 1 on the subset {[round(p, 2) for p in pos]}")
        for sp in SPACES:
            P(f"  [{sp}] {'method':<10}{'rule':<5}{'Fid+ null':>10}{'Fid+: method - random [95% CI]':>34}{'counts':>8}{'Fid- null':>11}{'Fid-: method - random [95% CI]':>34}{'counts':>8}")
            for w in meth:
                raw = []
                for si in range(5):
                    d = {}
                    for rule in RULES4:
                        for mt in ("fidp", "fidm"):
                            a, b = A[si][0][(w, rule, mt, sp)]; d[(rule, mt)] = C.wil(a, b)
                    raw.append(d)
                sig = holm_counts(raw)
                for rule in RULES4:
                    row = {}
                    for mt in ("fidp", "fidm"):
                        r_ = [A[si][0][(w, rule, mt, sp)][0] for si in range(5)]; n_ = [A[si][0][(w, rule, mt, sp)][1] for si in range(5)]
                        p_, lo, hi, _ = RA.hboot(r_, n_); s = sig[(rule, mt)]
                        row[mt] = {"diff": [float(p_), float(lo), float(hi)], "cat": C.ci_cat(lo, hi), "null": float(np.mean([np.mean(x) for x in n_])),
                                   "counts": f"{s.count('+')}/{s.count('-')}/{s.count('.')}"}
                        rep["cells"][f"{g}|{w}|{rule}|{mt}|{sp}"] = row[mt]
                    P(f"       {SH[w]:<10}{rule:<5}{row['fidp']['null']:>10.3f}{fmt_ci(*row['fidp']['diff']):>34}{row['fidp']['counts']:>8}"
                      f"{row['fidm']['null']:>11.3f}{fmt_ci(*row['fidm']['diff']):>34}{row['fidm']['counts']:>8}")
    P("\n  [summary] explainer x dataset cells per (metric, rule, space): CI above 0 / below 0 / includes 0")
    P(f"  {'metric':<7}{'rule':<5}" + "".join(f"{sp:>22}" for sp in SPACES))
    rep["summary"] = {}
    for mt in ("fidp", "fidm"):
        for rule in RULES4:
            line = f"  {'Fid+' if mt == 'fidp' else 'Fid-':<7}{rule:<5}"
            for sp in SPACES:
                cs = [v["cat"] for k, v in rep["cells"].items() if k.endswith(f"|{rule}|{mt}|{sp}")]
                a, b, c = cs.count("above"), cs.count("below"), cs.count("includes 0"); rep["summary"][f"{mt}|{rule}|{sp}"] = [a, b, c]
                line += f"{f'{a} / {b} / {c}':>22}"
            P(line)
    P(f"  cells per (metric, rule, space): {len([k for k in rep['cells'] if k.endswith('|R1|fidp|prob')])}")
    P("\n  [not at random] (metric, rule, space) pairs with at least one explainer-dataset cell whose CI excludes 0, and which cells:")
    for mt in ("fidp", "fidm"):
        for rule in RULES4:
            for sp in SPACES:
                ks = [k for k, v in rep["cells"].items() if k.endswith(f"|{rule}|{mt}|{sp}") and v["cat"] != "includes 0"]
                if ks:
                    P(f"  {'Fid+' if mt == 'fidp' else 'Fid-'} {rule} {sp}: " + "; ".join(f"{GL[k.split('|')[0]]} {SH[k.split('|')[1]]} {rep['cells'][k]['cat']}" for k in ks))
    P(f"\n  missing (no reset explanation exists; not run): {', '.join(rep['missing'])}")
    # integrity: Tier 3 X (same models, same tie streams) for GNNExplainer, PG, IG, Saliency, R1-R3
    P("\n  [check] vs Tier 3 X (runs/rq1_tier3/X/fid/R/<unit>_full.npz), GNN / PG / IG / Saliency, R1-R3, both spaces, same molecules:")
    mx = 0.0; nm = 0
    for u in T2R:
        a = np.load(f"{T7}/T2/fid/{u}.npz"); b = np.load(f"runs/rq1_tier3/X/fid/R/{u}_full.npz"); pb = {int(m): i for i, m in enumerate(b["mol_idx"])}
        ix = [pb[int(m)] for m in a["mol_idx"]]; nm += len(ix)
        for w in ("gnnexplainer", "pgexplainer", "ig", "sal"):
            for rule in RULES3:
                for k in ("fidp_prob", "fidm_prob", "fidp_logit", "fidm_logit"):
                    mx = max(mx, float(np.nanmax(np.abs(np.asarray(a[f"{w}_{rule}_{k}"], float) - np.asarray(b[f"{w}_{rule}_{k}"], float)[ix]))))
    P(f"  largest absolute difference {mx:.2e} over {nm} unit-molecules ({'matches up to float noise' if mx < 1e-4 else 'DIFFERS'})")
    rep["check_vs_X"] = mx
    save("T2", rep)


if __name__ == "__main__":
    {"T1": T1, "T2": T2}[sys.argv[1]]()
