"""
Reconcile Tier 3 and Tier 10 on indole reliance under R1 (hard removal). Reanalysis only: no training, no new
explainer runs, nothing overwritten.

  Tier 3 (`runs/rq1_tier3/FINAL_REPORT.md`, T1 repeat): the indole ground-truth mask beats a size-matched
  RANDOM-CONNECTED null on Fid+ under R1 in probability space, +0.369, 5/5 seeds.
  Tier 10 (`runs/rq1_tier10/S2.txt`): indole reliance under R1 is NEGATIVE, measured as the logit-margin drop
  minus a size-matched RANDOM-NODE null, in 22 of 25 units (p0 mean -1.068).

One implementation scores both families, so the four differences can be separated: the model, the molecule set,
the mask convention (merged mask vs its connected components) and the null, each in probability and in margin
space. Units: t10_p0_s{0..4} (Tier 10's p0 checkpoints, its B-set) and bxaic_indole_s{0..4} (the Tier 2/3
checkpoints, their test molecules with ground truth).

    python -m src.analysis.tier10_r1_reconcile unit --unit U       the mask and both nulls, both spaces
    python -m src.analysis.tier10_r1_reconcile frag --unit U       what hard removal leaves behind (no model)
    python -m src.analysis.tier10_r1_reconcile report              -> runs/rq1_tier10/R1_reconcile.{txt,json}
"""
from __future__ import annotations

import argparse
import json
import os

import numpy as np
import torch

from . import reliance_fidelity as rf
from . import tier2_common as C
from .connectivity_baseline import build_adj, random_connected_subset
from .tier10 import MAX_ATOMS, T10, ckpt_of, mols_of

OUT = f"{T10}/R1_reconcile"
DRAWS = 20
T10_UNITS = [f"t10_p0_s{s}" for s in range(5)]
T3_UNITS = [f"bxaic_indole_s{s}" for s in range(5)]
CONVS = ["merged", "comp"]              # merged = Tier 10's whole mask at once; comp = Tier 3's per-component mean
REFS = ["gt", "node", "conn"]
SPACES = ["prob", "mrg"]
COLS = [f"{c}_{r}_{s}" for c in CONVS for r in REFS for s in SPACES]


def load(unit: str, device):
    """(model, dataset, molecule list) for either family."""
    if unit.startswith("t10_"):
        model, _ = rf.load_model(ckpt_of(unit), device)
        dl, _ = C.load_data(C.dataset_of(unit))
        return model, dl, [int(m) for m in mols_of(unit, "B")]
    spec = rf.all_units()[unit]
    model, _, blob, _, dl, _ = rf.load_unit(unit, spec, device)
    mols = [int(m) for m in blob["key"]["test_idx"] if bool(dl[int(m)].node_gt_mask.any())]
    return model, dl, mols


def unit_run(unit: str, device):
    model, dl, mols = load(unit, device)
    rng_n, rng_c = rf.unit_rng(f"{unit}:recon", 0), rf.unit_rng(f"{unit}:recon", 1)
    R = {k: [] for k in ["mol_idx", "n_nodes", "n_comp", "gt_size", "pred"] + COLS}
    for mi in mols:
        d = dl[mi]; G = rf.to_cpu_data(d); n = G.num_nodes; adj = build_adj(G.edge_index.cpu(), n)
        comps = [sorted(int(v) for v in S) for S in rf.gt_masks(unit, d, mi, None)]
        merged = sorted({v for S in comps for v in S})
        graphs, plan = [G], {}
        for conv, sets in (("merged", [merged]), ("comp", comps)):
            plan[conv] = []
            for S in sets:
                if not S or len(S) >= n:
                    continue
                draws = {"gt": [S],
                         "node": [sorted(int(v) for v in rng_n.choice(n, size=len(S), replace=False)) for _ in range(DRAWS)],
                         "conn": [sorted(random_connected_subset(adj, n, len(S), rng_c)) for _ in range(DRAWS)]}
                where = {}
                for ref, sub in draws.items():
                    where[ref] = (len(graphs), len(sub))
                    graphs += [rf.keep_nodes(G, [v for v in range(n) if v not in set(X)]) for X in sub]
                plan[conv].append(where)
        lg = rf.logits_of(model, graphs, device); c = int(lg[0].argmax())
        p, m = rf.prob(lg, c), rf.margin(lg, c)
        R["mol_idx"].append(mi); R["n_nodes"].append(n); R["n_comp"].append(len(comps))
        R["gt_size"].append(len(merged)); R["pred"].append(c)
        for conv in CONVS:
            for ref in REFS:
                vp, vm = [], []
                for where in plan[conv]:
                    b, k = where[ref]
                    vp.append(float(np.mean(p[0] - p[b:b + k]))); vm.append(float(np.mean(m[0] - m[b:b + k])))
                R[f"{conv}_{ref}_prob"].append(float(np.mean(vp)) if vp else np.nan)
                R[f"{conv}_{ref}_mrg"].append(float(np.mean(vm)) if vm else np.nan)
    C.save_npz(f"{OUT}/{unit}.npz", unit=unit, **{k: np.array(v) for k, v in R.items()})
    g = np.array(R["merged_gt_mrg"]) - np.array(R["merged_node_mrg"])
    print(f"{unit}: {len(mols)} molecules; merged mask minus random-node, margin {np.nanmean(g):+.3f}", flush=True)


# ------------------------------------------------------------------- fragmentation (model-free)
def n_components(adj, alive) -> int:
    seen, k = set(), 0
    for v in alive:
        if v in seen:
            continue
        k += 1; seen.add(v); stack = [v]
        while stack:
            a = stack.pop()
            for b in adj[a]:
                if b in alive and b not in seen:
                    seen.add(b); stack.append(b)
    return k


def frag(unit: str):
    """What hard removal leaves behind: connected components of the remaining graph, for the mask and each null."""
    dl, mols = _frag_data(unit)
    rng_n, rng_c = rf.unit_rng(f"{unit}:frag", 0), rf.unit_rng(f"{unit}:frag", 1)
    R = {k: [] for k in ("mol_idx", "n_nodes", "gt_size", "gt_comp", "node_comp", "conn_comp")}
    for mi in mols:
        d = dl[mi]; G = rf.to_cpu_data(d); n = G.num_nodes; adj = build_adj(G.edge_index.cpu(), n)
        S = sorted({int(v) for Q in rf.gt_masks(unit, d, mi, None) for v in Q})
        if not S or len(S) >= n:
            continue
        left = lambda X: n_components(adj, set(range(n)) - set(X))
        R["mol_idx"].append(mi); R["n_nodes"].append(n); R["gt_size"].append(len(S))
        R["gt_comp"].append(left(S))
        R["node_comp"].append(float(np.mean([left(rng_n.choice(n, size=len(S), replace=False)) for _ in range(DRAWS)])))
        R["conn_comp"].append(float(np.mean([left(random_connected_subset(adj, n, len(S), rng_c)) for _ in range(DRAWS)])))
    C.save_npz(f"{OUT}/frag_{unit}.npz", unit=unit, **{k: np.array(v) for k, v in R.items()})
    print(f"{unit}: components left after removing the mask {np.mean(R['gt_comp']):.2f}, "
          f"a random-node set {np.mean(R['node_comp']):.2f}, a random-connected set {np.mean(R['conn_comp']):.2f}", flush=True)


def _frag_data(unit: str):
    """(dataset, molecules) without loading a model."""
    if unit.startswith("t10_"):
        dl, _ = C.load_data(C.dataset_of(unit))
        return dl, [int(m) for m in mols_of(unit, "B")]
    spec = rf.all_units()[unit]
    ck = torch.load(spec["ckpt"], weights_only=False, map_location="cpu")
    dl, _ = rf.LOADERS[ck["dataset"]]()
    blob = torch.load(spec["cache"], weights_only=False)
    return dl, [int(m) for m in blob["key"]["test_idx"] if bool(dl[int(m)].node_gt_mask.any())]


def frag_table(units):
    out = {}
    for key in ("gt_comp", "node_comp", "conn_comp"):
        per = [float(np.mean(np.load(f"{OUT}/frag_{u}.npz", allow_pickle=False)[key])) for u in units]
        out[key] = {"mean": float(np.mean(per)), "per_seed": per}
    return out


# ------------------------------------------------------------------------------------------------- report
def cell(units, conv, ref, space, cap=None):
    """Mean over units of the per-unit mean of (mask - null), and the per-unit values."""
    per = []
    for u in units:
        z = np.load(f"{OUT}/{u}.npz", allow_pickle=False)
        sel = np.ones(len(z["mol_idx"]), bool) if cap is None else (z["n_nodes"] <= cap)
        v = z[f"{conv}_gt_{space}"][sel] - (0 if ref == "gt" else z[f"{conv}_{ref}_{space}"][sel])
        per.append(float(np.nanmean(v)))
    return float(np.mean(per)), per


def level(units, conv, ref, space, cap=None):
    per = []
    for u in units:
        z = np.load(f"{OUT}/{u}.npz", allow_pickle=False)
        sel = np.ones(len(z["mol_idx"]), bool) if cap is None else (z["n_nodes"] <= cap)
        per.append(float(np.nanmean(z[f"{conv}_{ref}_{space}"][sel])))
    return float(np.mean(per)), per


def report():
    L, res = [], {}

    def P(s=""):
        L.append(s); print(s)

    def sign(v):
        return "positive" if v > 0 else ("negative" if v < 0 else "zero")

    P("Tier 3 vs Tier 10: indole reliance under R1 (hard removal). Reanalysis of stored checkpoints and data; no")
    P("training, no new explanations. One implementation scores both families (src/analysis/tier10_r1_reconcile.py).")
    P("Value = the ground-truth mask's Fid+ minus a size-matched null's, averaged over molecules, then over the")
    P(f"5 seeds. prob = drop in the predicted class probability; mrg = drop in the logit margin. {DRAWS} null draws.")
    P()
    P("1. The factorial. Rows = where the numbers come from; columns = null x space.")
    P(f"{'family / molecules':<44}{'node prob':>11}{'conn prob':>11}{'node mrg':>11}{'conn mrg':>11}")
    rows = [("Tier 10 p0 ckpt, B-set (150, <=40 atoms)", T10_UNITS, "merged", None),
            ("Tier 10 p0 ckpt, B-set, per-component mask", T10_UNITS, "comp", None),
            ("Tier 3 ckpt, all GT test molecules", T3_UNITS, "merged", None),
            ("Tier 3 ckpt, all GT test molecules, per-comp.", T3_UNITS, "comp", None),
            (f"Tier 3 ckpt, GT test molecules <={MAX_ATOMS} atoms", T3_UNITS, "merged", MAX_ATOMS)]
    for name, units, conv, cap in rows:
        line = f"{name:<44}"
        for space, ref in (("prob", "node"), ("prob", "conn"), ("mrg", "node"), ("mrg", "conn")):
            v, per = cell(units, conv, ref, space, cap)
            res[f"{name}|{ref}|{space}"] = {"mean": v, "per_seed": per}
            line += f"{v:>+11.3f}"
        P(line)
    P()
    P("2. Which difference flips the sign. Each step changes one thing and keeps the rest.")
    base = cell(T10_UNITS, "merged", "node", "mrg")[0]                       # Tier 10 as published
    steps = [("Tier 10 as published (B-set, random-node, margin)", base),
             ("  change the null to random-connected", cell(T10_UNITS, "merged", "conn", "mrg")[0]),
             ("  change the space to probability", cell(T10_UNITS, "merged", "node", "prob")[0]),
             ("  change the mask to per-component", cell(T10_UNITS, "comp", "node", "mrg")[0]),
             ("  change the model to Tier 3's (its own molecules)", cell(T3_UNITS, "merged", "node", "mrg")[0]),
             ("  then the molecules too (Tier 3 ckpt, <=40 atoms)", cell(T3_UNITS, "merged", "node", "mrg", MAX_ATOMS)[0]),
             ("Tier 3 as published (its molecules, random-connected, probability)", cell(T3_UNITS, "comp", "conn", "prob")[0])]
    for name, v in steps:
        P(f"{name:<62}{v:>+9.3f}  {sign(v)}")
    res["steps"] = {k.strip(): v for k, v in steps}
    P()
    P("3. Why: the absolute levels. Mean Fid+ of the mask and of each null (not a difference).")
    P(f"{'family':<30}{'mask prob':>11}{'node prob':>11}{'conn prob':>11}{'mask mrg':>11}{'node mrg':>11}{'conn mrg':>11}")
    for name, units in (("Tier 10 p0 B-set", T10_UNITS), ("Tier 3 GT test molecules", T3_UNITS)):
        line = f"{name:<30}"
        for space in ("prob", "mrg"):
            for ref in REFS:
                v, per = level(units, "merged", ref, space)
                res[f"level|{name}|{ref}|{space}"] = {"mean": v, "per_seed": per}
                line += f"{v:>+11.3f}"
        P(line)
    P()
    P("3b. What hard removal leaves behind: mean number of connected components of the remaining graph")
    P("    (model-free, same molecules, fresh draws).")
    P(f"{'family':<30}{'mask':>10}{'random-node':>14}{'random-conn.':>14}")
    for name, units in (("Tier 10 p0 B-set", T10_UNITS), ("Tier 3 GT test molecules", T3_UNITS)):
        t = frag_table(units); res[f"frag|{name}"] = t
        P(f"{name:<30}{t['gt_comp']['mean']:>10.2f}{t['node_comp']['mean']:>14.2f}{t['conn_comp']['mean']:>14.2f}")
    P()
    P("4. Check against Tier 3's stored numbers (runs/rq1_revision/pass/G, the source of the T1 repeat table).")
    st = {}
    for key, ref in (("conn", "conn"), ("node", "node")):
        for space, sfx in (("prob", "fidp_prob"), ("mrg", "fidp_logit")):
            per = []
            for u in T3_UNITS:
                z = np.load(f"runs/rq1_revision/pass/G/{u}.npz", allow_pickle=False)
                per.append(float(np.nanmean(z[f"gt_R1_{sfx}"] - z[f"{ref}_R1_{sfx}"])))
            st[f"{ref}|{space}"] = {"mean": float(np.mean(per)), "per_seed": per}
            mine = cell(T3_UNITS, "comp", ref, space)[0]
            P(f"  stored gt - {ref}, {space:<4} {np.mean(per):+.3f}   recomputed here {mine:+.3f}   difference {mine - np.mean(per):+.4f}")
    res["stored_partG"] = st
    P("  (Tier 3's published +0.369 is the random-connected, probability cell; the nulls are redrawn here, so the")
    P("   two agree only up to the draw noise.)")
    os.makedirs(T10, exist_ok=True)
    open(f"{T10}/R1_reconcile.txt", "w", encoding="utf-8").write("\n".join(L) + "\n")
    json.dump(res, open(f"{T10}/R1_reconcile.json", "w"), indent=1, default=float)


if __name__ == "__main__":
    a = argparse.ArgumentParser(); a.add_argument("cmd", choices=["unit", "frag", "report"]); a.add_argument("--unit")
    a = a.parse_args()
    if a.cmd == "unit":
        unit_run(a.unit, torch.device("cuda" if torch.cuda.is_available() else "cpu"))
    elif a.cmd == "frag":
        frag(a.unit)
    else:
        report()
