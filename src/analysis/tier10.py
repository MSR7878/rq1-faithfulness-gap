"""
RQ1 Tier 10 (runs/rq1_tier10/PLAN.md): planted-shortcut test of the agreement diagnostic.

  sets --seed S              the per-seed molecule lists (A-set 20, B-set 150) from the trained checkpoints' test split,
                             checked to be the same split in all five variants          -> runs/rq1_tier10/sets/s<S>.json
  fills --unit U             the R3 fill (the checkpoint's training-set feature means), in the shape run_fid reads
                                                                                        -> runs/rq1_tier10/S1/out_<U>.json
  expl --unit U --method M [--shard i/n]
                             one explainer on the unit's A-set (eig / gnnshap on the B-set, which contains it)
                             M in gnnexplainer, sx, grad (saliency + IG + IxG), eig, gnnshap
                                                                 -> runs/rq1_tier10/S3/expl/<M>/<U>/ (grad: one npz)
  gea --unit U               random-node null and GEA against the indole mask for the 7 methods, A-set
                                                                 -> runs/rq1_tier10/S3/gea/<U>.npz (+ nulls/<U>.npz)
  fid --unit U               Fid+/Fid- under R1, R2, R3 for the 7 methods, A-set         -> runs/rq1_tier10/S3/fid/<U>.npz
  reliance --unit U          indole group and planted halogen, R1 and R2, against 20 size-matched random-node sets, B-set
                                                                                        -> runs/rq1_tier10/S2/<U>.npz
  s4 --unit U                EiG all-tied share and EiG / GNNShap node AUROC against the indole mask, B-set, split by
                             whether the molecule carries a planted halogen              -> runs/rq1_tier10/S4/<U>.npz
  jobs                       job lists for scripts/tier10_run.sh

    python -m src.analysis.tier10 <cmd> [--unit U] [--method M] [--seed S] [--shard i/n]
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import time
import zlib

import numpy as np
import torch
from sklearn.metrics import roc_auc_score

from ..data.bxaic_shortcut import FRACTIONS
from ..explain.run_phase3 import load_model
from . import reliance_fidelity as rf
from . import tier2_common as C

T10 = os.environ.get("T10_DIR", "runs/rq1_tier10")     # T10_DIR only for the smoke test
SEEDS = list(range(5))
N_A, N_B, N_C, MAX_ATOMS = 20, 150, 60, 40             # C-set: GNNShap's share of the B-set (PLAN addendum, cost)
N_DRAWS = 20
METHODS = ["gnnexplainer", "sx_fixed", "sal", "ig", "ixg", "eig", "gnnshap"]
MNAME = {"gnnexplainer": "GNNExplainer", "sx_fixed": "SX fixed", "sal": "Saliency", "ig": "IG", "ixg": "IxG",
         "eig": "EiG", "gnnshap": "GNNShap"}
JOB_METHODS = ["gnnexplainer", "sx", "grad", "eig", "gnnshap"]
SX_SHARDS = 4


def units() -> list[str]:
    return [f"t10_p{q}_s{s}" for q in FRACTIONS for s in SEEDS]


def frac_of(unit: str) -> int:
    return int(unit.split("_")[1][1:])


def seed_of(unit: str) -> int:
    return int(unit.rsplit("_s", 1)[1])


def ckpt_of(unit: str) -> str:
    return f"{T10}/S1/ckpt_{unit}.pt"


def out_json_of(unit: str) -> str:
    return f"{T10}/S1/out_{unit}.json"


def dev():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ------------------------------------------------------------------------------------------- molecule sets
def sets(seed: int):
    """The ordered indole-positive test molecules (at most MAX_ATOMS atoms on the base graph) of this seed; A-set, B-set."""
    base, _ = C.load_data("bxaic_t10_p0")
    split = None
    for q in FRACTIONS:
        ck = torch.load(ckpt_of(f"t10_p{q}_s{seed}"), weights_only=False, map_location="cpu")
        te = [int(i) for i in ck["split"]["test"]]
        if split is None:
            split = te
        elif te != split:
            raise RuntimeError(f"seed {seed}: p{q} has a different test split from p{FRACTIONS[0]}")
    gt = [i for i in split if bool(base[i].node_gt_mask.any()) and base[i].num_nodes <= MAX_ATOMS]
    r = np.random.default_rng([10000, zlib.crc32(f"t10|subset|s{seed}".encode())])
    order = [int(gt[i]) for i in r.permutation(len(gt))]
    A = {"seed": seed, "n_test": len(split), "n_eligible": len(gt), "order": order[:N_B],
         "A": order[:N_A], "B": order[:N_B], "C": order[:N_C]}
    os.makedirs(f"{T10}/sets", exist_ok=True)
    json.dump(A, open(f"{T10}/sets/s{seed}.json", "w"))
    print(f"seed {seed}: test {len(split)}, eligible {len(gt)}, A-set {len(A['A'])}, B-set {len(A['B'])}", flush=True)
    return A


def mols_of(unit: str, which: str) -> list[int]:
    return json.load(open(f"{T10}/sets/s{seed_of(unit)}.json"))[which]


# ------------------------------------------------------------------------------------------- R3 fill
def fills(unit: str):
    ck = torch.load(ckpt_of(unit), weights_only=False, map_location="cpu")
    fm = ck["feature_means"]
    json.dump({"fills": {"R3": {"mean": [float(v) for v in fm]}, "R2": {"zero": None}, "R1": {"hard": None}},
               "unit": unit, "metrics": {k: float(v) for k, v in ck["metrics"].items()}},
              open(out_json_of(unit), "w"), indent=1)
    print(f"{unit}: fill written, test acc {ck['metrics']['test_acc']:.4f}, AUROC {ck['metrics']['test_auroc']:.4f}", flush=True)


# ------------------------------------------------------------------------------------------- explainers
def seed_all(s: int):
    import random
    random.seed(s); np.random.seed(s % (2 ** 32)); torch.manual_seed(s)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(s)


def mol_seed(unit, method, mi) -> int:
    return zlib.crc32(f"t10|{unit}|{method}|{mi}".encode())


def expl(unit: str, method: str, shard: str = "0/1"):
    which = {"eig": "B", "gnnshap": "C"}.get(method, "A")
    mols = mols_of(unit, which)
    i, n = (int(v) for v in shard.split("/"))
    mine = [m for j, m in enumerate(mols) if j % n == i]
    dkey = C.dataset_of(unit); dl, _ = C.load_data(dkey)
    if method == "grad":
        from .tier2_explain import run_grad
        out = f"{T10}/S3/expl/grad/{unit}.npz"
        if os.path.exists(out):
            print(f"{unit}: grad already done", flush=True); return
        os.makedirs(os.path.dirname(out), exist_ok=True)
        run_grad(unit, ckpt_of(unit), mols, out, dev()); return
    if method == "sx":
        from .tier2_explain import run_sx
        d = f"{T10}/S3/expl/sx/{unit}"; os.makedirs(d, exist_ok=True)
        # run_sx composes the per-molecule seed string as "<tag>|<unit>|<mol>", so this gives "t10|sx|<unit>|<mol>"
        # (the PLAN's fields in a different order; see the addendum).
        run_sx(unit, ckpt_of(unit), mols, d, shard, 20, 30, "score", "t10|sx", dev()); return

    d = f"{T10}/S3/expl/{method}/{unit}"; os.makedirs(d, exist_ok=True)
    f = f"{d}/shard_{i}_of_{n}.pt"
    rows = torch.load(f, weights_only=False) if os.path.exists(f) else []
    done = {r["mol_idx"] for r in rows}
    if all(m in done for m in mine):
        print(f"{unit} {method}: already done", flush=True); return
    model, _ = load_model(ckpt_of(unit), dev())
    if method == "gnnexplainer":
        from ..explain.pyg_explainers import GNNExplainerWrapper
        ex = GNNExplainerWrapper(model, dev())
        run_one = lambda data: np.asarray(ex.explain(data).node_importance, dtype=np.float64)   # noqa: E731
    elif method in ("eig", "gnnshap"):
        from ..explain import t5_explainers as X
        ex = X.EiG(model, dev()) if method == "eig" else X.GNNShapExplainer(model, dev())
        run_one = lambda data: np.asarray(ex.explain(data)["node"], dtype=np.float64)           # noqa: E731
    else:
        raise ValueError(method)
    for mi in mine:
        if mi in done:
            continue
        data = dl[mi]; seed_all(mol_seed(unit, method, mi)); t0 = time.time()
        node = run_one(data)
        rows.append({"mol_idx": int(mi), "n": int(data.num_nodes), "seconds": time.time() - t0, "node": node.tolist()})
        torch.save(rows, f + ".tmp"); os.replace(f + ".tmp", f)
    print(f"{unit} {method}: {len(mine)} molecules", flush=True)


def shard_scores(d) -> dict:
    rows = [r for f in sorted(glob.glob(f"{d}/shard_*_of_*.pt")) for r in torch.load(f, weights_only=False)]
    return {int(r["mol_idx"]): np.asarray(r["node"], dtype=np.float64) for r in rows}


def all_scores(unit: str, mols) -> dict:
    """method -> {mi: atom scores}; every method must cover `mols`."""
    g = f"{T10}/S3/expl/grad/{unit}.npz"
    S = {"gnnexplainer": shard_scores(f"{T10}/S3/expl/gnnexplainer/{unit}"),
         "sx_fixed": C.sx_shard_scores(f"{T10}/S3/expl/sx/{unit}"),
         "sal": C.npz_scores(g, "sal"), "ig": C.npz_scores(g, "ig"), "ixg": C.npz_scores(g, "ixg"),
         "eig": shard_scores(f"{T10}/S3/expl/eig/{unit}"), "gnnshap": shard_scores(f"{T10}/S3/expl/gnnshap/{unit}")}
    for w, s in S.items():
        miss = [m for m in mols if m not in s]
        if miss:
            raise RuntimeError(f"{unit} {w}: {len(miss)} of {len(mols)} molecules without scores")
    return S


# ------------------------------------------------------------------------------------------- GEA and the null
def nulls(unit: str, mols):
    """Random-node null GEA (20 uniform k-sets per molecule), drawn once per unit and shared by every method."""
    f = f"{T10}/S3/nulls/{unit}.npz"
    if os.path.exists(f):
        z = np.load(f)
        if [int(m) for m in z["mol_idx"]] == list(mols):
            return z["rn"]
        raise RuntimeError(f"{f} holds a different molecule list")
    dkey = C.dataset_of(unit); dl, _ = C.load_data(dkey)
    r = np.random.default_rng([10000, zlib.crc32(unit.encode()), 1])
    rn = []
    for mi in mols:
        d = dl[int(mi)]; n = d.num_nodes; k = C.kbudget(n); sc = C.scorer_for(dkey, d, int(mi)); a = 0.0
        for _ in range(N_DRAWS):
            m = np.zeros(n, bool); m[r.choice(n, size=k, replace=False)] = True; a += sc(m)
        rn.append(a / N_DRAWS)
    rn = np.array(rn)
    C.save_npz(f, unit=unit, mol_idx=np.array(list(mols)), rn=rn)
    return rn


def gea(unit: str):
    mols = mols_of(unit, "A"); dkey = C.dataset_of(unit); S = all_scores(unit, mols)
    A = {"unit": unit, "mol_idx": np.array(mols), "rn": nulls(unit, mols)}
    for w in METHODS:
        A[f"{w}__gea"] = C.gea_array(unit, w, lambda x, s=S[w]: s[x], mols, dkey)
    C.save_npz(f"{T10}/S3/gea/{unit}.npz", **A)
    print(f"{unit}: GEA on {len(mols)} molecules; " + ", ".join(f"{w} {A[f'{w}__gea'].mean():.3f}" for w in METHODS)
          + f"; null {A['rn'].mean():.3f}", flush=True)


def fid(unit: str):
    from .tier2_fid import run_fid
    mols = mols_of(unit, "A"); S = all_scores(unit, mols)
    out = f"{T10}/S3/fid/{unit}.npz"
    if os.path.exists(out):
        print(f"{unit}: fid already done", flush=True); return
    os.makedirs(os.path.dirname(out), exist_ok=True)
    run_fid(unit, ckpt_of(unit), out_json_of(unit), C.dataset_of(unit), {w: S[w] for w in METHODS}, mols, out)
    print(f"{unit}: fid on {len(mols)} molecules", flush=True)


# ------------------------------------------------------------------------------------------- S2 reliance
def reliance(unit: str):
    mols = mols_of(unit, "B"); dkey = C.dataset_of(unit); dl, _ = C.load_data(dkey)
    model, _ = load_model(ckpt_of(unit), dev())
    rng = rf.unit_rng(f"{unit}:t10rel", 0)
    R = {k: [] for k in ("mol_idx", "n_nodes", "pred", "m_full", "gt_size", "has_sc",
                         "gt_R1", "gt_R2", "gt_null_R1", "gt_null_R2", "sc_R1", "sc_R2", "sc_null_R1", "sc_null_R2")}
    for mi in mols:
        d = dl[int(mi)]; G = rf.to_cpu_data(d); n = G.num_nodes
        gtm = sorted(int(v) for v in np.flatnonzero(d.node_gt_mask.cpu().numpy()))
        scm = sorted(int(v) for v in np.flatnonzero(d.sc_mask.cpu().numpy()))
        graphs = [G]; plan = {}
        for tag, S in (("gt", gtm), ("sc", scm)):
            if not S or len(S) >= n:
                plan[tag] = None
                continue
            base = len(graphs); rest = [v for v in range(n) if v not in set(S)]
            graphs += [rf.keep_nodes(G, rest), rf.zero_nodes(G, S)]
            for _ in range(N_DRAWS):
                q = set(int(v) for v in rng.choice(n, size=len(S), replace=False))
                graphs += [rf.keep_nodes(G, [v for v in range(n) if v not in q]), rf.zero_nodes(G, q)]
            plan[tag] = base
        lg = rf.logits_of(model, graphs, dev()); c = int(lg[0].argmax()); m = rf.margin(lg, c)
        R["mol_idx"].append(int(mi)); R["n_nodes"].append(n); R["pred"].append(c); R["m_full"].append(float(m[0]))
        R["gt_size"].append(len(gtm)); R["has_sc"].append(int(bool(scm)))
        for tag in ("gt", "sc"):
            b = plan[tag]
            if b is None:
                for k in (f"{tag}_R1", f"{tag}_R2", f"{tag}_null_R1", f"{tag}_null_R2"):
                    R[k].append(np.nan)
                continue
            R[f"{tag}_R1"].append(float(m[0] - m[b])); R[f"{tag}_R2"].append(float(m[0] - m[b + 1]))
            nd = m[b + 2: b + 2 + 2 * N_DRAWS].reshape(N_DRAWS, 2)
            R[f"{tag}_null_R1"].append(float(m[0] - nd[:, 0].mean())); R[f"{tag}_null_R2"].append(float(m[0] - nd[:, 1].mean()))
    C.save_npz(f"{T10}/S2/{unit}.npz", unit=unit, **{k: np.array(v) for k, v in R.items()})
    g2 = np.array(R["gt_R2"]) - np.array(R["gt_null_R2"]); s2 = np.array(R["sc_R2"]) - np.array(R["sc_null_R2"])
    print(f"{unit}: reliance on {len(mols)} molecules, {int(np.sum(R['has_sc']))} with a planted halogen; "
          f"indole R2 {np.nanmean(g2):+.3f}, halogen R2 {np.nanmean(s2):+.3f}", flush=True)


# ------------------------------------------------------------------------------------------- S4 redundancy
def node_auroc(s, gt) -> float:
    pos = np.flatnonzero(gt); neg = np.flatnonzero(~gt)
    if len(pos) == 0 or len(neg) == 0:
        return np.nan
    idx = np.r_[pos, neg]; y = np.r_[np.ones(len(pos)), np.zeros(len(neg))]
    return float(roc_auc_score(y, np.asarray(s, dtype=np.float64)[idx]))


def s4(unit: str):
    mols = mols_of(unit, "B"); cset = set(mols_of(unit, "C")); dkey = C.dataset_of(unit); dl, _ = C.load_data(dkey)
    E = shard_scores(f"{T10}/S3/expl/eig/{unit}"); G = shard_scores(f"{T10}/S3/expl/gnnshap/{unit}")
    miss = [m for m in mols if m not in E]
    if miss:
        raise RuntimeError(f"{unit} eig: {len(miss)} of {len(mols)} molecules without scores")
    miss = [m for m in cset if m not in G]
    if miss:
        raise RuntimeError(f"{unit} gnnshap: {len(miss)} of {len(cset)} C-set molecules without scores")
    A = {k: [] for k in ("mol_idx", "n_nodes", "has_sc", "nat_hal", "in_c", "eig_tied", "gnnshap_tied",
                         "eig_auroc", "gnnshap_auroc")}
    voc = C.atom_vocab(dkey); hal = {voc.index(s) for s in ("F", "Cl", "Br", "I") if s in voc}
    for mi in mols:
        d = dl[int(mi)]; gt = d.node_gt_mask.cpu().numpy().astype(bool); sc = d.sc_mask.cpu().numpy().astype(bool)
        lab = d.x.cpu().numpy().argmax(1)
        nat = bool(np.any([l in hal for l in lab[~sc]]))
        A["mol_idx"].append(int(mi)); A["n_nodes"].append(int(d.num_nodes)); A["has_sc"].append(int(sc.any()))
        A["nat_hal"].append(int(nat)); A["in_c"].append(int(mi in cset))
        A["eig_tied"].append(int(np.ptp(E[mi]) <= 1e-12)); A["eig_auroc"].append(node_auroc(E[mi], gt))
        A["gnnshap_tied"].append(int(np.ptp(G[mi]) <= 1e-12) if mi in cset else -1)
        A["gnnshap_auroc"].append(node_auroc(G[mi], gt) if mi in cset else np.nan)
    C.save_npz(f"{T10}/S4/{unit}.npz", unit=unit, **{k: np.array(v) for k, v in A.items()})
    h = np.array(A["has_sc"]) == 1; t = np.array(A["eig_tied"])
    print(f"{unit}: S4 on {len(mols)} molecules; EiG all-tied share {t[h].mean() if h.any() else float('nan'):.3f} "
          f"(halogen, n={int(h.sum())}) vs {t[~h].mean() if (~h).any() else float('nan'):.3f} (no halogen, n={int((~h).sum())})",
          flush=True)


# ------------------------------------------------------------------------------------------- jobs
def jobs():
    os.makedirs(T10, exist_ok=True)
    gpu = [f"expl --unit {u} --method {m}" for u in units() for m in ("eig", "gnnshap")]
    gpu += [f"expl --unit {u} --method sx --shard {i}/{SX_SHARDS}" for u in units() for i in range(SX_SHARDS)]
    gpu += [f"expl --unit {u} --method grad" for u in units()]
    gpu += [f"reliance --unit {u}" for u in units()]
    cpu = [f"expl --unit {u} --method gnnexplainer" for u in units()]
    post = [f"gea --unit {u}" for u in units()] + [f"s4 --unit {u}" for u in units()]
    fidj = [f"fid --unit {u}" for u in units()]
    for name, L in (("jobs_gpu.txt", gpu), ("jobs_cpu.txt", cpu), ("jobs_post.txt", post), ("jobs_fid.txt", fidj)):
        open(f"{T10}/{name}", "w").write("\n".join(L) + "\n")
    print(f"{len(gpu)} GPU jobs, {len(cpu)} CPU jobs, {len(fidj)} Fid jobs, {len(post)} scoring jobs")


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("cmd", choices=["sets", "fills", "expl", "gea", "fid", "reliance", "s4", "jobs"])
    a.add_argument("--unit"); a.add_argument("--method"); a.add_argument("--seed", type=int); a.add_argument("--shard", default="0/1")
    a = a.parse_args()
    if a.cmd == "sets":
        sets(a.seed)
    elif a.cmd == "jobs":
        jobs()
    elif a.cmd == "expl":
        expl(a.unit, a.method, a.shard)
    else:
        {"fills": fills, "gea": gea, "fid": fid, "reliance": reliance, "s4": s4}[a.cmd](a.unit)
