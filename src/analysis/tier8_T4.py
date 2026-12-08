"""
RQ1 Tier 8, T4 (runs/rq1_tier8/PLAN.md): our trained models, split by the number of GT groups. No explainer runs.

  gea  --unit U    Tier 5 N1 per-molecule GEA of EiG, GNNShap, IG, SX fixed, GNNExplainer and the random-node null of the same
                   molecules, with the number of GT groups (connected components of node_gt_mask) and, for Mutagenicity, the
                   number of GraphXAI motifs                                         -> runs/rq1_tier8/T4/gea/<unit>.npz
  hide --unit U    R2 hiding (zero features, bonds kept) of one GT group at a time and of all groups, on the unit's GT test
                   molecules with 2 or more groups; logit margin of the full-graph class -> runs/rq1_tier8/T4/hide/<unit>.npz
  jobs             job list

    python -m src.analysis.tier8_T4 gea|hide --unit U
"""
from __future__ import annotations

import argparse
import os

import numpy as np
import torch

from . import reliance_fidelity as rf
from . import tier2_common as C
from . import tier5_common as T5

T8 = "runs/rq1_tier8"
DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")
GROUPS = {"mutagenicity_dmpnn": 10, "mutagenicity_gin": 5, "mutagenicity_gine": 5, "mutagenicity_gcn": 5,
          "bxaic_indole": 10, "bxaic_PAINS": 10}
METHODS = ["eig", "gnnshap", "ig", "sx_fixed", "gnnexplainer"]


def units():
    return [f"{g}_s{s}" for g, n in GROUPS.items() for s in range(n)]


def components(d, mi):
    """Connected components of node_gt_mask on the molecule graph (rf.gt_masks' merged-mask branch, for every dataset)."""
    return rf.gt_masks("components", d, mi, None)


def gea(unit):
    dkey = C.dataset_of(unit); dl, meta = C.load_data(dkey)
    motifs = meta.extras["motifs"] if dkey == "mutagenicity_graphxai" else None
    z = np.load(f"{T5.T5}/N1/gea/{unit}.npz"); union = [int(m) for m in z["union"]]; pos = {m: i for i, m in enumerate(union)}
    A = {"unit": unit, "union": np.array(union),
         "ncomp": np.array([len(components(dl[m], m)) for m in union]),
         "nmotif": np.array([len(motifs[m]) if motifs is not None else -1 for m in union])}
    for w in METHODS:
        mols = [int(m) for m in z[f"{w}__mols"]]
        A[f"{w}__mols"] = np.array(mols); A[f"{w}__gea"] = z[f"{w}__gea"]; A[f"{w}__rn"] = z["rn"][[pos[m] for m in mols]]
    C.save_npz(f"{T8}/T4/gea/{unit}.npz", **A)
    print(f"{unit}: {len(union)} molecules, {int(np.sum(A['ncomp'] >= 2))} with 2+ GT groups", flush=True)


def hide(unit):
    dkey = C.dataset_of(unit); dl, _ = C.load_data(dkey); model, _ = rf.load_model(T5.spec(unit)["ckpt"], DEV)
    R = {k: [] for k in ("mol_idx", "n_nodes", "n_comp", "comp_sizes", "pred", "m_full", "d_one_mean", "d_one_min", "d_one_max",
                         "d_all", "flip_one", "flip_all", "n_gt_mols")}
    gt = T5.gt_mols(unit)
    for mi in gt:
        d = dl[mi]; comps = components(d, mi)
        if len(comps) < 2:
            continue
        G = rf.to_cpu_data(d); allc = sorted(set().union(*map(set, comps)))
        graphs = [G] + [rf.zero_nodes(G, c) for c in comps] + [rf.zero_nodes(G, allc)]
        lg = rf.logits_of(model, graphs, DEV); c = int(lg[0].argmax()); m = rf.margin(lg, c); pr = lg.argmax(1).numpy()
        one = m[0] - m[1:1 + len(comps)]
        R["mol_idx"].append(mi); R["n_nodes"].append(G.num_nodes); R["n_comp"].append(len(comps))
        R["comp_sizes"].append(",".join(str(len(x)) for x in comps)); R["pred"].append(c); R["m_full"].append(float(m[0]))
        R["d_one_mean"].append(float(one.mean())); R["d_one_min"].append(float(one.min())); R["d_one_max"].append(float(one.max()))
        R["d_all"].append(float(m[0] - m[-1])); R["flip_one"].append(float(np.mean(pr[1:1 + len(comps)] != c)))
        R["flip_all"].append(float(pr[-1] != c))
    R["n_gt_mols"] = [len(gt)]
    C.save_npz(f"{T8}/T4/hide/{unit}.npz", unit=unit, **{k: np.array(v) for k, v in R.items()})
    print(f"{unit}: {len(R['mol_idx'])} of {len(gt)} GT test molecules have 2+ GT groups", flush=True)


if __name__ == "__main__":
    a = argparse.ArgumentParser(); a.add_argument("cmd", choices=["gea", "hide", "jobs"]); a.add_argument("--unit"); a = a.parse_args()
    if a.cmd == "jobs":
        print("\n".join(f"{c} {u}" for c in ("gea", "hide") for u in units()))
    else:
        {"gea": gea, "hide": hide}[a.cmd](a.unit)
