"""
RQ1 Tier 9 (runs/rq1_tier9/PLAN.md), T1 and T2 on our datasets. No explainer runs.

  t1 --unit U        per-molecule merged / per-copy / min-copy AUROC of EiG, GNNShap, IG, SX fixed, GNNExplainer from the stored
                     Tier 5 N1 atom scores; GT groups = connected components of node_gt_mask   -> runs/rq1_tier9/T1/<unit>.npz
  t2 --dataset D     number of GT components (and, for Mutagenicity, GraphXAI motifs) of every molecule with a non-empty
                     node_gt_mask in the whole dataset                                          -> runs/rq1_tier9/T2/<D>.npz
  jobs               job list

    python -m src.analysis.tier9 t1 --unit U | t2 --dataset D | jobs
"""
from __future__ import annotations

import argparse
import os

import numpy as np
from sklearn.metrics import roc_auc_score

from . import reliance_fidelity as rf
from . import tier2_common as C
from . import tier5_common as T5
from . import tier5_N1 as N1
from . import tier8_T4 as T4m

T9 = os.environ.get("T9_DIR", "runs/rq1_tier9")       # T9_DIR only for the smoke test
METHODS = ["eig", "gnnshap", "ig", "sx_fixed", "gnnexplainer"]
T2_DATASETS = ["mutag_graphxai", "mutagenicity_graphxai"] + [f"bxaic_{t}" for t in ("B", "P", "X", "indole", "PAINS", "rings-count", "rings-max")]


def auroc(scores, pos, neg) -> float:
    """roc_auc_score of `scores` with atoms `pos` as positives and `neg` as negatives (ties count half); nan if either is empty."""
    if len(pos) == 0 or len(neg) == 0:
        return np.nan
    idx = np.r_[pos, neg]; y = np.r_[np.ones(len(pos)), np.zeros(len(neg))]
    return float(roc_auc_score(y, np.asarray(scores, dtype=np.float64)[idx]))


def t1(unit):
    dkey = C.dataset_of(unit); dl, _ = C.load_data(dkey)
    z = np.load(f"{T5.T5}/N1/gea/{unit}.npz"); union = [int(m) for m in z["union"]]
    new = N1.new_scores(unit); old = T5.old_scores(unit)
    S = {"eig": new["eig"], "gnnshap": new["gnnshap"], "ig": old["ig"], "sx_fixed": old["sx_fixed"], "gnnexplainer": old["gnnexplainer"]}
    for w in METHODS:
        miss = [m for m in union if m not in S[w]]
        if miss:
            raise RuntimeError(f"{unit} {w}: {len(miss)} molecules without scores")
    A = {"mol_idx": [], "n_atoms": [], "n_comp": [], "n_gt": [], "comp_sizes": []}
    for w in METHODS:
        A[f"{w}__merged"] = []; A[f"{w}__mincopy"] = []; A[f"{w}__percopy"] = []
    for mi in union:
        d = dl[mi]; n = d.num_nodes; gt = d.node_gt_mask.detach().cpu().bool().numpy()
        comps = T4m.components(d, mi); pos = np.flatnonzero(gt); neg = np.flatnonzero(~gt)
        A["mol_idx"].append(mi); A["n_atoms"].append(n); A["n_comp"].append(len(comps)); A["n_gt"].append(len(pos))
        A["comp_sizes"].append(",".join(str(len(c)) for c in comps))
        for w in METHODS:
            s = np.asarray(S[w][mi], dtype=np.float64).reshape(-1)
            if len(s) != n:
                raise RuntimeError(f"{unit} {w} mol {mi}: {len(s)} scores for {n} atoms")
            pc = [auroc(s, np.asarray(c), neg) for c in comps]
            A[f"{w}__merged"].append(auroc(s, pos, neg)); A[f"{w}__percopy"].append(",".join(f"{v:.6f}" for v in pc))
            A[f"{w}__mincopy"].append(float(np.min(pc)) if pc and not np.any(np.isnan(pc)) else np.nan)
    C.save_npz(f"{T9}/T1/{unit}.npz", unit=unit, **{k: np.array(v) for k, v in A.items()})
    nc = np.array(A["n_comp"])
    print(f"{unit}: {len(union)} molecules, {int(np.sum(nc >= 2))} with 2+ GT groups, "
          f"{int(np.sum(np.isnan(A['eig__merged'])))} without non-GT atoms", flush=True)


def t2(dkey):
    dl, meta = C.load_data(dkey)
    motifs = meta.extras["motifs"] if dkey == "mutagenicity_graphxai" else None
    A = {"mol_idx": [], "n_comp": [], "n_motif": [], "n_gt": [], "n_atoms": []}
    n_all = len(dl)
    for mi in range(n_all):
        d = dl[mi]
        if not bool(d.node_gt_mask.any()):
            continue
        A["mol_idx"].append(mi); A["n_comp"].append(len(T4m.components(d, mi)))
        A["n_motif"].append(len(motifs[mi]) if motifs is not None else -1)
        A["n_gt"].append(int(d.node_gt_mask.sum())); A["n_atoms"].append(d.num_nodes)
    C.save_npz(f"{T9}/T2/{dkey}.npz", dataset=dkey, n_all=n_all, **{k: np.array(v) for k, v in A.items()})
    print(f"{dkey}: {n_all} molecules, {len(A['mol_idx'])} with a non-empty GT mask", flush=True)


def ties():
    """Exploratory check (FINAL_REPORT): share of molecules whose stored EiG / GNNShap atom scores are all equal (|max - min| <= 1e-12),
    by stratum, for the 6 T1 groups                                                      -> runs/rq1_tier9/T1_ties.json"""
    import json
    out = {}
    for g in T4m.GROUPS:
        c = {f"{w}|{s}": [0, 0] for w in ("eig", "gnnshap") for s in ("1", "2+")}
        for u in [x for x in T4m.units() if x.rsplit("_s", 1)[0] == g]:
            z = np.load(f"{T9}/T1/{u}.npz"); new = N1.new_scores(u)
            for mi, nc in zip(z["mol_idx"], z["n_comp"]):
                st = "2+" if nc >= 2 else "1"
                for w in ("eig", "gnnshap"):
                    v = np.asarray(new[w][int(mi)], dtype=np.float64); c[f"{w}|{st}"][1] += 1
                    c[f"{w}|{st}"][0] += int(np.ptp(v) <= 1e-12)
        out[g] = {k: {"all_equal": a, "n": n, "share": a / n if n else None} for k, (a, n) in c.items()}
        print(g, {k: f"{a}/{n}" for k, (a, n) in c.items()}, flush=True)
    json.dump(out, open(f"{T9}/T1_ties.json", "w"), indent=1)


def jobs():
    L = [f"t1 --unit {u}" for u in T4m.units()] + [f"t2 --dataset {d}" for d in T2_DATASETS]
    print("\n".join(L))


if __name__ == "__main__":
    a = argparse.ArgumentParser(); a.add_argument("cmd", choices=["t1", "t2", "ties", "jobs"]); a.add_argument("--unit"); a.add_argument("--dataset")
    a = a.parse_args()
    if a.cmd == "t1":
        t1(a.unit)
    elif a.cmd == "t2":
        t2(a.dataset)
    elif a.cmd == "ties":
        ties()
    else:
        jobs()
