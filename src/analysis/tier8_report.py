"""
RQ1 Tier 8 report (runs/rq1_tier8/PLAN.md): T1.txt, T2.txt, T3.txt, T4.txt (+ .json) from the stored outputs.

    python -m src.analysis.tier8_report T1|T2|T3|T4
"""
from __future__ import annotations

import glob
import json
import os
import sys

import numpy as np

from . import revision_analysis as RA
from . import tier8_T4 as T4m
from . import tier8_wombat as W

T8 = "runs/rq1_tier8"
LINES: list[str] = []
CSV_COL = {"ig": "Integrated Gradients", "sal": "Saliency", "gnnexplainer": "GNN Explainer"}
NAME = {"ig": "IG", "sal": "Saliency", "occ": "Occlusion", "eig": "EiG", "gnnshap": "GNNShap", "gnnexplainer": "GNNExplainer"}
# Table S7 (arXiv 2610.00713v1), read with the row shift described in the PLAN; Pattern 1..14
S7 = {
    ("ig", "r1"): [0.994, 0.997, 1.000, 0.982, 0.989, 0.942, 0.982, 0.973, 0.985, 0.870, 0.939, 0.980, 0.985, 0.980],
    ("ig", "r2"): [1.000, 1.000, 1.000, 0.992, 0.995, 1.000, 1.000, 1.000, 1.000, 1.000, 1.000, 1.000, 1.000, 1.000],
    ("sal", "r1"): [0.994, 0.997, 1.000, 0.986, 0.991, 0.942, 0.982, 0.973, 0.985, 0.870, 0.939, 0.980, 0.985, 0.980],
    ("sal", "r2"): [0.500] * 14,
    ("gnnexplainer", "r1"): [0.500] * 11 + [0.980, 0.500, 0.500],
    ("gnnexplainer", "r2"): [0.500] * 11 + [1.000, 0.500, 0.500],
}
MIN_N = 5


def P(s=""):
    LINES.append(s); print(s, flush=True)


def save(name, obj):
    open(f"{T8}/{name}.txt", "w").write("\n".join(LINES) + "\n")
    json.dump(obj, open(f"{T8}/{name}.json", "w"), indent=1, default=float)


def load_cell(item, p, r, m) -> dict:
    """Merge shards of one cell; arrays by CSV row."""
    fs = sorted(glob.glob(f"{T8}/{item}/P{p}_{r}_{m}.npz") + glob.glob(f"{T8}/{item}/P{p}_{r}_{m}_s*.npz"))
    if not fs:
        return None
    rows, out = [], {k: [] for k in ("auroc", "ap", "apb", "auroc_signed", "n_atoms")}
    for f in fs:
        z = np.load(f); rows.append(z["row"])
        for k in out:
            out[k].append(z[k])
    rows = np.concatenate(rows); o = np.argsort(rows)
    res = {"row": rows[o].astype(int), "files": len(fs)}
    for k, v in out.items():
        res[k] = np.concatenate(v)[o]
    return res


def mean_n(v):
    v = np.asarray(v, float); ok = ~np.isnan(v)
    return (float(np.mean(v[ok])) if ok.any() else np.nan), int(ok.sum())


def f3(x):
    return "  -  " if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x:.3f}"


# ------------------------------------------------------------------------------------------- T1
def T1():
    P("RQ1 Tier 8 -- T1. Reproduction check: IG and GNNExplainer mean node AUROC on Patterns 4, 10, 12, both readouts, all of")
    P("WOMBAT's positives, through WOMBAT's own tester code, against Table S7 (arXiv 2610.00713v1). Pass = all 12 cells within 0.01.")
    P()
    P("  Pattern Method        Readout  ours   (n)     Table S7  |diff|  pass   CSV mean (n)   per-molecule AUROC = CSV   AP baseline = CSV")
    res = {}; allpass = True
    for p in W.T1_PATTERNS:
        for m in ("ig", "gnnexplainer"):
            for r in ("r1", "r2"):
                c = load_cell("T1", p, r, m)
                if c is None:
                    P(f"  P{p:<6} {NAME[m]:<13} {r}       MISSING"); allpass = False; res[f"P{p}|{m}|{r}"] = None; continue
                mu, n = mean_n(c["auroc"]); tgt = S7[(m, r)][p - 1]; d = abs(mu - tgt); ok = d <= 0.01; allpass &= ok
                csv_a = W.csv_values(p, r, f"{CSV_COL[m]}_auroc")[c["row"]]; csv_b = W.csv_values(p, r, f"{CSV_COL[m]}_ap_baseline")[c["row"]]
                cm, cn = mean_n(csv_a)
                both = ~np.isnan(c["auroc"]) & ~np.isnan(csv_a)
                agree = float(np.mean(np.abs(c["auroc"][both] - csv_a[both]) <= 1e-6)) if both.any() else np.nan
                only = int(np.sum(np.isnan(c["auroc"]) != np.isnan(csv_a)))
                bb = ~np.isnan(c["apb"]) & ~np.isnan(csv_b)
                agree_b = float(np.mean(np.abs(c["apb"][bb] - csv_b[bb]) <= 1e-9)) if bb.any() else np.nan
                P(f"  P{p:<6} {NAME[m]:<13} {r}       {mu:.3f}  ({n:>5})  {tgt:.3f}     {d:.3f}   {'yes' if ok else 'NO ':<5}  {cm:.3f} ({cn:>5})   "
                  f"{agree:6.1%} (value in one only: {only})   {agree_b:6.1%}")
                res[f"P{p}|{m}|{r}"] = {"ours": mu, "n": n, "S7": tgt, "absdiff": d, "pass": ok, "csv_mean": cm, "csv_n": cn,
                                        "per_mol_agree": agree, "value_in_one_only": only, "apb_agree": agree_b}
    P()
    P(f"T1 CHECK: {'PASSED' if allpass else 'FAILED'} ({sum(1 for v in res.values() if v and v['pass'])} of 12 cells within 0.01).")
    P("Per-molecule columns: share of molecules (value in both) whose AUROC equals WOMBAT's shipped value within 1e-6; share whose AP")
    P("baseline (|GT| / atoms) equals the shipped one. GNNExplainer is random (seeded per molecule here, unseeded in WOMBAT), so its")
    P("per-molecule values need not match.")
    save("T1", {"pass": allpass, "cells": res})


# ------------------------------------------------------------------------------------------- T2
def t2_cells():
    out = {}
    for p in W.PATTERNS:
        for r in ("r1", "r2"):
            for m in W.METHODS_T2:
                out[(p, r, m)] = load_cell("T2", p, r, m)
    return out


def T2():
    cells = t2_cells(); res = {}
    P("RQ1 Tier 8 -- T2. Mean node AUROC (and AP) on WOMBAT positives: the first 1,000 CSV rows per pattern (all if fewer), GNNShap the")
    P("first 200. |score| summed over features, WOMBAT's tester. Exploratory.")
    for metric in ("auroc", "ap"):
        for r in ("r1", "r2"):
            P(); P(f"Mean {metric.upper()}, readout {r} (n = molecules with a value)")
            P("  Pattern " + "".join(f"{NAME[m]:>14}" for m in W.METHODS_T2) + "      n   n(GNNShap)" + ("   AP baseline" if metric == "ap" else ""))
            for p in W.PATTERNS:
                row, ns = "", {}
                for m in W.METHODS_T2:
                    c = cells[(p, r, m)]
                    mu, n = (np.nan, 0) if c is None else mean_n(c[metric]); ns[m] = n; row += f"{f3(mu):>14}"
                    res[f"P{p}|{r}|{m}|{metric}"] = {"mean": mu, "n": n}
                extra = ""
                if metric == "ap":
                    c = cells[(p, r, "occ")]; extra = f"   {f3(mean_n(c['apb'])[0]) if c else '-':>10}"
                P(f"  P{p:<7}" + row + f"  {ns['ig']:>5}  {ns['gnnshap']:>5}" + extra)
            vals = {m: [res[f'P{p}|{r}|{m}|{metric}']['mean'] for p in W.PATTERNS] for m in W.METHODS_T2}
            P("  mean    " + "".join(f"{f3(float(np.nanmean(vals[m]))):>14}" for m in W.METHODS_T2))
    P(); P("Next to WOMBAT (same rows): IG, Saliency and GNNExplainer from WOMBAT's shipped per-molecule CSV on the same rows, and Table S7")
    P("(all their positives).")
    P("  Pattern readout   " + "".join(f"{NAME[m]+' ours':>18}{'CSV same rows':>15}{'S7':>7}" for m in ("ig", "sal", "gnnexplainer")))
    for r in ("r1", "r2"):
        for p in W.PATTERNS:
            s = ""
            for m in ("ig", "sal", "gnnexplainer"):
                c = cells[(p, r, m)]
                if c is None:
                    s += f"{'-':>18}{'-':>15}{'-':>7}"; continue
                csv_a = W.csv_values(p, r, f"{CSV_COL[m]}_auroc")[c["row"]]
                s += f"{f3(mean_n(c['auroc'])[0]):>18}{f3(mean_n(csv_a)[0]):>15}{S7[(m, r)][p - 1]:>7.3f}"
            P(f"  P{p:<7} {r}      " + s)
    P(); P("Signed scores (secondary): mean AUROC with the signed node score instead of |score|.")
    P("  Pattern readout " + "".join(f"{NAME[m]:>12}" for m in ("occ", "eig", "gnnshap")))
    for r in ("r1", "r2"):
        for p in W.PATTERNS:
            s = "".join(f"{f3(mean_n(cells[(p, r, m)]['auroc_signed'])[0]) if cells[(p, r, m)] else '-':>12}" for m in ("occ", "eig", "gnnshap"))
            P(f"  P{p:<7} {r}    " + s)
            for m in ("occ", "eig", "gnnshap"):
                if cells[(p, r, m)]:
                    res[f"P{p}|{r}|{m}|auroc_signed"] = mean_n(cells[(p, r, m)]["auroc_signed"])[0]
    bc = json.load(open(f"{T8}/T2/batch_check.json"))
    P(); P(f"Batched-forward check: {'PASS' if bc['pass'] else 'FAIL'}; largest |batched - unbatched| over "
           f"{sum(v['graphs'] for v in bc['cells'].values())} graphs = {bc['worst']:.1e}.")
    save("T2", {"cells": res, "batch_check": bc})


# ------------------------------------------------------------------------------------------- T3
def copies_of(p):
    z = np.load(f"{T8}/T3/copies/P{p}.npz", allow_pickle=False)
    return {"n": z["n_copies"], "st": z["stratum"].astype(str), "sb": z["stratum_bare"].astype(str)}


STRATA = ["S1", "S2d", "S2o", "S2m"]


def strat_means(vals, rows, st):
    out = {}
    for s in STRATA:
        sel = st[rows] == s; v = vals[sel]; v = v[~np.isnan(v)]
        out[s] = (float(v.mean()) if len(v) else np.nan, int(len(v)))
    return out


def T3():
    cells = t2_cells(); cp = {p: copies_of(p) for p in W.PATTERNS}; res = {"strata": {}, "means": {}}
    P("RQ1 Tier 8 -- T3. AUROC by number of motif copies (post SMARTS; copy = match atoms + neighbours of D atoms).")
    P("S1 = 1 copy; S2d = 2+ copies, all pairwise disjoint; S2o = 2+ copies in one overlapping cluster; S2m = mixed.")
    P(f"A stratum needs >= {MIN_N} molecules with a value; a pattern below that in S1 or S2d does not meet a prediction.")
    P()
    P("Molecules per stratum (T2 rows with an IG value; GNNShap: its 200 rows)")
    P("  Pattern   rows  S0/NA     S1    S2d    S2o    S2m  | GNNShap: S1  S2d   | all CSV rows: S1   S2d   S2o   S2m")
    for p in W.PATTERNS:
        c = cells[(p, "r2", "ig")]; st = cp[p]["st"]; rows = c["row"][~np.isnan(c["auroc"])]
        g = cells[(p, "r2", "gnnshap")]; grows = g["row"][~np.isnan(g["auroc"])] if g else np.array([], int)
        cnt = {s: int(np.sum(st[rows] == s)) for s in STRATA}; gc = {s: int(np.sum(st[grows] == s)) for s in STRATA}
        allc = {s: int(np.sum(st == s)) for s in STRATA}
        P(f"  P{p:<6} {len(c['row']):>6} {len(c['row']) - len(rows):>6} " + "".join(f"{cnt[s]:>7}" for s in STRATA)
          + f"  |        {gc['S1']:>4} {gc['S2d']:>4}   |              " + "".join(f"{allc[s]:>6}" for s in STRATA))
        res["strata"][f"P{p}"] = {"t2": cnt, "gnnshap": gc, "all_csv": allc}
    for r in ("r2", "r1"):
        P(); P(f"Mean AUROC by stratum, readout {r}   (S1 / S2d / S2o / S2m; n in brackets for S1 and S2d)")
        P("  Pattern " + "".join(f"{NAME[m]:>30}" for m in W.METHODS_T2))
        for p in W.PATTERNS:
            s = ""
            for m in W.METHODS_T2:
                c = cells[(p, r, m)]
                if c is None:
                    s += f"{'-':>30}"; continue
                sm = strat_means(c["auroc"], c["row"], cp[p]["st"]); res["means"][f"P{p}|{r}|{m}"] = sm
                s += f"{f3(sm['S1'][0])}/{f3(sm['S2d'][0])}/{f3(sm['S2o'][0])}/{f3(sm['S2m'][0])}({sm['S1'][1]},{sm['S2d'][1]})".rjust(30)
            P(f"  P{p:<7}" + s)

    for r in ("r2", "r1"):
        P(); P(f"Mean AP by stratum, readout {r}   (S1 / S2d / S2o / S2m); AP baseline = share of GT atoms, same strata")
        P("  Pattern " + "".join(f"{NAME[m]:>26}" for m in W.METHODS_T2) + f"{'AP baseline':>26}")
        for p in W.PATTERNS:
            s = ""
            for m in W.METHODS_T2 + ["_apb"]:
                c = cells[(p, r, "occ" if m == "_apb" else m)]
                if c is None:
                    s += f"{'-':>26}"; continue
                sm = strat_means(c["apb" if m == "_apb" else "ap"], c["row"], cp[p]["st"]); res["means"][f"P{p}|{r}|{m}|ap"] = sm
                s += f"{f3(sm['S1'][0])}/{f3(sm['S2d'][0])}/{f3(sm['S2o'][0])}/{f3(sm['S2m'][0])}".rjust(26)
            P(f"  P{p:<7}" + s)

    def ok_n(sm):
        return sm["S1"][1] >= MIN_N and sm["S2d"][1] >= MIN_N
    P(); P("PREDICTIONS (readout r2; a pattern with fewer than 5 molecules in S1 or S2d counts as not met)")
    V = {}
    # P-1
    cnt1 = {}
    for m in ("occ", "eig"):
        hits, detail = 0, []
        for p in W.PATTERNS:
            sm = res["means"][f"P{p}|r2|{m}"]; testable = ok_n(sm)
            hit = testable and sm["S1"][0] >= 0.95 and sm["S2d"][0] <= 0.65; hits += hit
            detail.append(f"P{p}:{'hit' if hit else ('miss' if testable else 'n<5')}")
        cnt1[m] = hits; P(f"  P-1 {NAME[m]:<10} meets in {hits:>2} of 14   ({' '.join(detail)})")
    V["P-1"] = all(v >= 10 for v in cnt1.values()); P(f"  P-1 {'HELD' if V['P-1'] else 'FAILED'} (needs >= 10 of 14 for occlusion AND for EiG).")
    cnt2 = {}
    for m in ("gnnshap", "ig"):
        hits, detail = 0, []
        for p in W.PATTERNS:
            sm = res["means"][f"P{p}|r2|{m}"]; testable = ok_n(sm); drop = sm["S1"][0] - sm["S2d"][0] if testable else np.nan
            hit = testable and drop < 0.10; hits += hit
            detail.append(f"P{p}:{'%+.2f' % drop if testable else 'n<5'}")
        cnt2[m] = hits; P(f"  P-2 {NAME[m]:<10} drop < 0.10 in {hits:>2} of 14   ({' '.join(detail)})")
    V["P-2"] = all(v >= 10 for v in cnt2.values()); P(f"  P-2 {'HELD' if V['P-2'] else 'FAILED'} (needs >= 10 of 14 for GNNShap AND for IG).")
    hits, detail = 0, []
    for p in W.PATTERNS:
        sm = res["means"][f"P{p}|r2|gnnexplainer"]; testable = ok_n(sm)
        hit = testable and abs(sm["S1"][0] - 0.5) <= 0.05 and abs(sm["S2d"][0] - 0.5) <= 0.05; hits += hit
        detail.append(f"P{p}:{'hit' if hit else ('miss' if testable else 'n<5')}")
    V["P-3"] = hits >= 10
    P(f"  P-3 GNNExplainer near 0.5 in both strata in {hits:>2} of 14   ({' '.join(detail)})")
    P(f"  P-3 {'HELD' if V['P-3'] else 'FAILED'} (needs >= 10 of 14).")
    res["verdicts"] = V; res["counts"] = {"P-1": cnt1, "P-2": cnt2, "P-3": hits}
    # secondary: bare strata, r1 counts, WOMBAT's shipped GNNExplainer
    P(); P("Secondary (not part of the decisions)")
    for r in ("r1",):
        for m in ("occ", "eig"):
            h = sum(1 for p in W.PATTERNS if ok_n(res["means"][f"P{p}|{r}|{m}"]) and res["means"][f"P{p}|{r}|{m}"]["S1"][0] >= 0.95
                    and res["means"][f"P{p}|{r}|{m}"]["S2d"][0] <= 0.65)
            P(f"  P-1 rule under r1, {NAME[m]}: {h} of 14")
    for m in ("occ", "eig"):
        h = 0
        for p in W.PATTERNS:
            c = cells[(p, "r2", m)]; sm = strat_means(c["auroc"], c["row"], cp[p]["sb"])
            h += ok_n(sm) and sm["S1"][0] >= 0.95 and sm["S2d"][0] <= 0.65
        P(f"  P-1 rule with match-atom-only overlap, r2, {NAME[m]}: {h} of 14")
    P("  WOMBAT's shipped GNNExplainer AUROC (all their positives) by stratum, S1 / S2d (n):")
    for r in ("r2", "r1"):
        s = []
        for p in W.PATTERNS:
            v = W.csv_values(p, r, "GNN Explainer_auroc"); sm = strat_means(v, np.arange(len(v)), cp[p]["st"])
            s.append(f"P{p} {f3(sm['S1'][0])}/{f3(sm['S2d'][0])} ({sm['S1'][1]},{sm['S2d'][1]})")
        P(f"    {r}: " + "; ".join(s))
    save("T3", res)


# ------------------------------------------------------------------------------------------- T4
def boot_ratio(num, den, reps=RA.B_REPS, seed=RA.RNG_SEED):
    """(mean over seeds of per-seed mean num) / (same for den); hierarchical bootstrap (seeds, then molecules)."""
    rng = np.random.default_rng(seed); S = len(num)

    def stat(ss, mm):
        return float(np.mean([np.mean(num[s][m]) for s, m in zip(ss, mm)]) / np.mean([np.mean(den[s][m]) for s, m in zip(ss, mm)]))
    pt = stat(range(S), [np.arange(len(num[s])) for s in range(S)]); v = []
    for _ in range(reps):
        ss = rng.integers(0, S, S); v.append(stat(ss, [rng.integers(0, len(num[s]), len(num[s])) for s in ss]))
    return pt, float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))


def boot_diff(a, b, reps=RA.B_REPS, seed=RA.RNG_SEED):
    """mean over seeds of (mean a - mean b), a and b per seed independent molecule sets; seeds with both non-empty."""
    keep = [s for s in range(len(a)) if len(a[s]) and len(b[s])]; a = [a[s] for s in keep]; b = [b[s] for s in keep]
    if not keep:
        return np.nan, np.nan, np.nan
    rng = np.random.default_rng(seed); S = len(a)
    pt = float(np.mean([a[s].mean() - b[s].mean() for s in range(S)])); v = []
    for _ in range(reps):
        ss = rng.integers(0, S, S)
        v.append(np.mean([a[s][rng.integers(0, len(a[s]), len(a[s]))].mean() - b[s][rng.integers(0, len(b[s]), len(b[s]))].mean() for s in ss]))
    return pt, float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))


def ci(t):
    return "      -          " if np.isnan(t[0]) else f"{t[0]:+.3f} [{t[1]:+.3f},{t[2]:+.3f}]"


def T4():
    res = {"gea": {}, "hide": {}}
    P("RQ1 Tier 8 -- T4. Our trained models: GEA - random-node by number of GT groups (connected components of the GT mask).")
    P("Tier 5 N1 explanations (stored); hierarchical bootstrap over seeds, then molecules (2,000 reps, seed 2026). Exploratory.")
    P("Mutagenicity GEA = best match over the GraphXAI motif set (one of two groups can score full GEA); B-XAIC GEA = against the")
    P("merged GT mask (finding one of two copies is penalised). The datasets are shown apart.")
    for g in T4m.GROUPS:
        us = [u for u in T4m.units() if u.rsplit("_s", 1)[0] == g]; Z = [np.load(f"{T8}/T4/gea/{u}.npz") for u in us]
        n1 = sum(int(np.sum(z["ncomp"] == 1)) for z in Z); n2 = sum(int(np.sum(z["ncomp"] >= 2)) for z in Z)
        P(); P(f"{g} ({len(us)} seeds; molecule-seed pairs: 1 group {n1}, 2+ groups {n2})")
        P("  Method          1 group                     2+ groups                   1 minus 2+")
        for w in T4m.METHODS:
            A, B = [], []
            for z in Z:
                pos = {int(m): i for i, m in enumerate(z["union"])}; nc = np.array([z["ncomp"][pos[int(m)]] for m in z[f"{w}__mols"]])
                d = z[f"{w}__gea"] - z[f"{w}__rn"]; A.append(d[nc == 1]); B.append(d[nc >= 2])
            sa = [s for s in range(len(A)) if len(A[s])]; sb = [s for s in range(len(B)) if len(B[s])]
            ca = RA.hboot([A[s] for s in sa], [np.zeros_like(A[s]) for s in sa])[:3] if sa else (np.nan,) * 3
            cb = RA.hboot([B[s] for s in sb], [np.zeros_like(B[s]) for s in sb])[:3] if sb else (np.nan,) * 3
            cd = boot_diff(A, B)
            P(f"  {w:<14} {ci(ca)}   {ci(cb)}   {ci(cd)}")
            res["gea"][f"{g}|{w}"] = {"one": ca, "two_plus": cb, "diff": cd, "n1": int(sum(map(len, A))), "n2": int(sum(map(len, B)))}
        if g.startswith("mutagenicity"):
            P("  secondary, by number of GraphXAI motifs (1 vs 2+):")
            for w in T4m.METHODS:
                A, B = [], []
                for z in Z:
                    pos = {int(m): i for i, m in enumerate(z["union"])}; nm = np.array([z["nmotif"][pos[int(m)]] for m in z[f"{w}__mols"]])
                    d = z[f"{w}__gea"] - z[f"{w}__rn"]; A.append(d[nm == 1]); B.append(d[nm >= 2])
                sa = [s for s in range(len(A)) if len(A[s])]; sb = [s for s in range(len(B)) if len(B[s])]
                ca = RA.hboot([A[s] for s in sa], [np.zeros_like(A[s]) for s in sa])[:3] if sa else (np.nan,) * 3
                cb = RA.hboot([B[s] for s in sb], [np.zeros_like(B[s]) for s in sb])[:3] if sb else (np.nan,) * 3
                P(f"    {w:<12} {ci(ca)}   {ci(cb)}   (n {int(sum(map(len, A)))} / {int(sum(map(len, B)))})")
                res["gea"][f"{g}|{w}|motif"] = {"one": ca, "two_plus": cb}
    P(); P("Hiding test (R2 zero fill, logit margin of the full-graph class), GT test molecules with 2+ GT groups.")
    P("R = mean(Delta one group) / mean(Delta all groups), molecules with Delta_all >= 1 only. Reading rule (PLAN): R <= 0.2 'any copy';")
    P("exactly-2 molecules 0.35-0.65 'count-like'; R >= 0.8 'every copy needed'; else 'in between'.")
    P("  Group               mols 2+  Delta_all>=1   R all 2+ [CI]              R exactly 2 [CI]          reading (exactly 2)   "
      "flip one / all")
    for g in T4m.GROUPS:
        us = [u for u in T4m.units() if u.rsplit("_s", 1)[0] == g]; H = [np.load(f"{T8}/T4/hide/{u}.npz") for u in us]
        num, den, num2, den2, tot, kept, fo, fa = [], [], [], [], 0, 0, [], []
        for h in H:
            k = h["d_all"] >= 1.0; tot += len(k); kept += int(k.sum())
            if k.any():
                num.append(h["d_one_mean"][k]); den.append(h["d_all"][k])
            k2 = k & (h["n_comp"] == 2)
            if k2.any():
                num2.append(h["d_one_mean"][k2]); den2.append(h["d_all"][k2])
            fo += list(h["flip_one"]); fa += list(h["flip_all"])
        R = boot_ratio(num, den) if num else (np.nan,) * 3; R2 = boot_ratio(num2, den2) if num2 else (np.nan,) * 3
        x = R2[0]
        read = "-" if np.isnan(x) else "any copy" if x <= 0.2 else "every copy needed" if x >= 0.8 else "count-like" if 0.35 <= x <= 0.65 else "in between"
        P(f"  {g:<20} {tot:>7}  {kept:>6} ({kept / max(tot, 1):.0%})   {ci(R):<26} {ci(R2):<26} {read:<20}  "
          f"{np.mean(fo) if fo else np.nan:.2f} / {np.mean(fa) if fa else np.nan:.2f}")
        res["hide"][g] = {"n": tot, "kept": kept, "R": R, "R_exactly2": R2, "reading": read,
                          "flip_one": float(np.mean(fo)) if fo else None, "flip_all": float(np.mean(fa)) if fa else None}
    save("T4", res)


if __name__ == "__main__":
    {"T1": T1, "T2": T2, "T3": T3, "T4": T4}[sys.argv[1]]()
