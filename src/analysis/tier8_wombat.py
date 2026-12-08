"""
RQ1 Tier 8 (runs/rq1_tier8/PLAN.md): WOMBAT whiteboxes (gmum/wombat, commit 3e60694, in third_party/wombat; files not edited).

  check                          batched forward (per-graph r1 / r2 readout) = unbatched forward, 50 molecules per pattern and
                                 readout, with their one-bond-removed and one-atom-zeroed copies   -> T2/batch_check.json
  copies --pattern P             SMARTS copies and strata for every row of the pattern's CSV       -> T3/copies/P<p>.npz
  run --item T1|T2 --pattern P --readout r1|r2 --method M [--shard i --nshard n]
                                 per-molecule AUROC / AP through WOMBAT's own tester code           -> <item>/P<p>_<r>_<M>[_s<i>].npz
  jobs                           job list for scripts/tier8_run.sh

Methods: ig, sal (WOMBAT's IG / Saliency), gnnexplainer (WOMBAT's, seeded per molecule), occ (occlusion), eig (our Tier 5 EiG
port with payoff f), gnnshap (our Tier 5 GNNShap wrapper with payoff f; GPU).
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import sys
import zlib

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
WB = os.path.join(ROOT, "third_party", "wombat")
sys.path[:0] = [WB, os.path.join(ROOT, "src", "explain", "t8_shims")]

from rdkit import Chem, RDLogger  # noqa: E402
from sklearn.metrics import roc_auc_score  # noqa: E402

from wombat.ground_truth.highlight_smarts import find_atoms_with_d_property, highlight_atoms_in_mol  # noqa: E402
from wombat.krfp_models import krfp_models  # noqa: E402
from wombat.mpnn.mpnn_arch import AllNonZeroMaxReadout, AllNonZeroReadout  # noqa: E402
from wombat.mpnn import mol_to_torch  # noqa: E402
from wombat.xai_methods import (AttributionMethod, GNNExplainerAttributionMethod, IGAttributionMethod,  # noqa: E402
                                SaliencyAttributionMethod)
from wombat.xai_testers.explainability_method_tester import PositiveExplainabilityMethodTester  # noqa: E402

from ..explain.t5_explainers import bonds_of  # noqa: E402

RDLogger.DisableLog("rdApp.*")
T8 = os.environ.get("T8_DIR", "runs/rq1_tier8")          # T8_DIR only for the smoke test (runs/rq1_tier8/smoke)
PATTERNS = list(range(1, 15))
N_T2, N_SHAP = 1000, 200
T1_PATTERNS = (4, 10, 12)
METHODS_T2 = ["ig", "sal", "occ", "eig", "gnnshap", "gnnexplainer"]
CHUNK = 1024


def model_of(p: int):
    return krfp_models[p - 1][0]


def post_smarts(p: int) -> str:
    return krfp_models[p - 1][2]


def csv_rows(p: int) -> list[str]:
    """WOMBAT's positive SMILES for pattern p, in file order (R2 file; the R1 file must list the same SMILES)."""
    name = model_of(p).__class__.__name__
    out = {}
    for r in ("R1", "R2"):
        f = f"{WB}/artifacts/explainability_method_tester/{r}/{name}/positive_explainability_results.csv"
        with open(f, newline="") as h:
            out[r] = [row["SMILES"] for row in csv.DictReader(h)]
    if out["R1"] != out["R2"]:
        raise RuntimeError(f"Pattern {p}: R1 and R2 CSVs list different SMILES")
    return out["R2"]


def csv_values(p: int, readout: str, method_col: str) -> np.ndarray:
    """WOMBAT's shipped per-molecule value (nan where empty), e.g. method_col 'Integrated Gradients_auroc'."""
    name = model_of(p).__class__.__name__
    f = f"{WB}/artifacts/explainability_method_tester/{readout.upper()}/{name}/positive_explainability_results.csv"
    with open(f, newline="") as h:
        return np.array([float(r[method_col]) if r[method_col] not in ("", None) else np.nan for r in csv.DictReader(h)])


def set_readout(model, readout: str):
    model.readout = AllNonZeroMaxReadout() if readout == "r1" else AllNonZeroReadout()
    model.pyg_mode = True
    return model


# ------------------------------------------------------------------------------------------- batched whitebox forward
class _NodeOut(torch.nn.Module):
    def forward(self, x):
        return x


class WBForward:
    """f for a list of graphs (x, e, edge_index). The MPNN layers run on one disjoint batch; the readout (r1: max over the
    graph's atoms of prod_j relu(x_ij); r2: relu(1 - prod over the graph's atoms of relu(1 - prod_j relu(x_ij)))) is applied
    per graph. A graph with no atoms gets 0."""

    def __init__(self, model, readout: str, device="cpu"):
        self.model = model.to(device); self.readout = readout; self.dev = torch.device(device)

    @torch.no_grad()
    def __call__(self, graphs) -> torch.Tensor:
        out = []
        for i in range(0, len(graphs), CHUNK):
            out.append(self._chunk(graphs[i:i + CHUNK]))
        return torch.cat(out) if out else torch.zeros(0)

    def _chunk(self, graphs):
        G = len(graphs); xs, es, eis, bs, off = [], [], [], [], 0
        for gi, (x, e, ei) in enumerate(graphs):
            xs.append(x); es.append(e.reshape(-1, 4)); eis.append(ei.reshape(2, -1) + off)
            bs.append(torch.full((x.shape[0],), gi, dtype=torch.long)); off += x.shape[0]
        if off == 0:
            return torch.zeros(G)
        X = torch.cat(xs).to(self.dev); E = torch.cat(es).to(self.dev); EI = torch.cat(eis, 1).long().to(self.dev)
        Bv = torch.cat(bs).to(self.dev)
        saved = self.model.readout; self.model.readout = _NodeOut()
        try:
            h = self.model(X, E, EI)
        finally:
            self.model.readout = saved
        a = torch.prod(torch.relu(h), dim=-1)
        if self.readout == "r1":
            o = torch.zeros(G, device=self.dev, dtype=a.dtype).scatter_reduce(0, Bv, a, reduce="amax", include_self=True)
        else:
            z = torch.relu(1 - a)
            o = torch.relu(1 - torch.ones(G, device=self.dev, dtype=a.dtype).scatter_reduce(0, Bv, z, reduce="prod", include_self=True))
        return o.float().cpu()


def drop_bonds(x, e, ei, keep):
    keep = torch.as_tensor(keep, dtype=torch.bool)
    return x, e[keep], ei[:, keep]


def zero_atom(x, e, ei, i):
    x2 = x.clone(); x2[i] = 0.0
    return x2, e, ei


def subgraph(x, e, ei, nodes, edge_keep):
    """Atoms `nodes` and the directed edges edge_keep (bool) among them, atoms re-indexed (as EiG._prob_of_nodes)."""
    nodes = np.asarray(sorted(nodes), dtype=np.int64)
    if len(nodes) == 0:
        return x[:0], e[:0], ei[:, :0]
    remap = -np.ones(x.shape[0], dtype=np.int64); remap[nodes] = np.arange(len(nodes))
    k = torch.as_tensor(edge_keep, dtype=torch.bool)
    return x[torch.as_tensor(nodes)], e[k], torch.as_tensor(remap)[ei[:, k]]


# ------------------------------------------------------------------------------------------- the three ported methods
class OcclusionWB(AttributionMethod):
    """Score of atom i = f(G) - f(G with row i of x set to 0; bonds kept)."""

    def __init__(self, *a, readout="r2", device="cpu", **k):
        super().__init__(*a, **k); self.F = WBForward(self.model, readout, device)

    def explain(self, example_x, example_e, edge_index):
        g = (example_x, example_e, edge_index)
        f = self.F([g] + [zero_atom(*g, i) for i in range(example_x.shape[0])])
        return (f[0] - f[1:])[:, None], None


class EiGWB(AttributionMethod):
    """src/explain/t5_explainers.EiG with the payoff log p(class) replaced by the whitebox output f (PLAN); empty graph -> 0."""

    def __init__(self, *a, readout="r2", device="cpu", sparsity=0.7, **k):
        super().__init__(*a, **k); self.F = WBForward(self.model, readout, device); self.sparsity = sparsity; self.meta = None

    def explain(self, example_x, example_e, edge_index):
        x, e, ei = example_x, example_e, edge_index.long(); n = x.shape[0]
        f0 = float(self.F([(x, e, ei)])[0])
        pairs, bid = bonds_of(ei); B = len(pairs)
        if B == 0:
            self.meta = {"bonds": 0}
            return torch.zeros(n, 1), None
        fb = self.F([drop_bonds(x, e, ei, bid != b) for b in range(B)]).numpy()
        score = f0 - fb
        order = np.argsort(-score, kind="stable")
        M = max(1, int(math.floor((1.0 - self.sparsity) * B)))
        sizes = list(range(2, M + 1)) if M >= 2 else [M]
        ein = ei.numpy(); gs = []
        for m in sizes:
            sel = np.isin(bid, order[:m].tolist())
            nodes_S = set(ein[0, sel].tolist()) | set(ein[1, sel].tolist())
            left = ~sel; nodes_left = set(ein[0, left].tolist()) | set(ein[1, left].tolist())
            gs += [subgraph(x, e, ei, nodes_S, sel), subgraph(x, e, ei, nodes_left, left)]
        fs = self.F(gs).numpy().reshape(-1, 2)
        diffs = [(f0 - pp) - (f0 - pm) for pm, pp in fs]
        best_m = sizes[int(np.argmax(diffs))]          # first maximum, as the '>' loop in the port
        node = np.zeros(n)
        for b in range(B):
            u, v = pairs[b]; node[u] += score[b]; node[v] += score[b]
        self.meta = {"bonds": B, "chosen_bonds": int(best_m), "max_bonds": M}
        return torch.as_tensor(node, dtype=torch.float32)[:, None], None


class GNNShapWB(AttributionMethod):
    """src/explain/t5_explainers.GNNShapExplainer (authors' GNNShapSampler + WLSSolver) with payoff f; players = bonds."""

    def __init__(self, *a, readout="r2", device="cuda", num_samples=10000, batch_size=1024, **k):
        super().__init__(*a, **k)
        from ..explain.t5_explainers import GNNShapExplainer
        g = GNNShapExplainer(torch.nn.Identity(), device)
        self.Sampler, self.Solver = g.Sampler, g.Solver
        self.dev = torch.device(device); self.F = WBForward(self.model, readout, device); self.ns = num_samples; self.bs = batch_size

    def explain(self, example_x, example_e, edge_index):
        x, e, ei = example_x, example_e, edge_index.long(); n = x.shape[0]
        pairs, bid = bonds_of(ei); B = len(pairs)
        if B < 2:
            return torch.zeros(n, 1), None
        sampler = self.Sampler(nplayers=B, nsamples=self.ns)
        mask, kw = sampler.sample(); mask = mask.to(self.dev); kw = kw.to(self.dev)
        bid_t = torch.as_tensor(bid, device=mask.device)
        yhat = []
        for i in range(0, mask.shape[0], self.bs):
            m = mask[i:i + self.bs][:, bid_t].bool().cpu()
            yhat.append(self.F([drop_bonds(x, e, ei, r) for r in m]))
        yhat = torch.cat(yhat).double().to(self.dev)
        f2 = self.F([drop_bonds(x, e, ei, np.zeros(len(bid), bool)), (x, e, ei)])
        phi = self.Solver(mask, kw, yhat, float(f2[0]), float(f2[1]), device=self.dev,
                          fraction_evaluated=sampler.nsamples / sampler.max_samples, l1_reg=False).solve()
        phi = np.asarray(phi, dtype=np.float64).reshape(-1)
        node = np.zeros(n)
        for b in range(B):
            u, v = pairs[b]; node[u] += phi[b]; node[v] += phi[b]
        return torch.as_tensor(node, dtype=torch.float32)[:, None], None


def make_method(name, model, p, readout):
    kw = dict(model=model, model_smarts=post_smarts(p), positive_smiles=[], negative_smiles=[])
    if name == "ig":
        return IGAttributionMethod(**kw)
    if name == "sal":
        return SaliencyAttributionMethod(**kw)
    if name == "gnnexplainer":
        return GNNExplainerAttributionMethod(**kw)
    if name == "occ":
        return OcclusionWB(**kw, readout=readout)
    if name == "eig":
        return EiGWB(**kw, readout=readout)
    if name == "gnnshap":
        return GNNShapWB(**kw, readout=readout, device="cuda" if torch.cuda.is_available() else "cpu")
    raise ValueError(name)


def seed_all(s: int):
    import random
    random.seed(s); np.random.seed(s % (2 ** 32)); torch.manual_seed(s)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(s)


# ------------------------------------------------------------------------------------------- run one cell
def rows_for(item, p, method):
    n = len(csv_rows(p))
    if item == "T1":
        return list(range(n))
    return list(range(min(n, N_SHAP if method == "gnnshap" else N_T2)))


def run(item, p, readout, method, shard=0, nshard=1):
    smiles = csv_rows(p); rows = rows_for(item, p, method)[shard::nshard]
    model = set_readout(model_of(p), readout)
    meth = make_method(method, model, p, readout)
    tester = PositiveExplainabilityMethodTester(model, [smiles[r] for r in rows], post_smarts(p))
    A = {k: [] for k in ("row", "auroc", "ap", "apb", "auroc_signed", "n_atoms", "eig_chosen", "parse_fail")}
    scores, signed = [], []
    for r in rows:
        mol = Chem.MolFromSmiles(smiles[r])           # None if RDKit 2024.03 cannot parse it (PLAN addendum): no value
        try:
            mol = None if mol is None else Chem.RemoveAllHs(mol)
        except Chem.KekulizeException:
            mol = None
        A["parse_fail"].append(float(Chem.MolFromSmiles(smiles[r]) is None))
        res = None
        if mol is not None:
            seed_all(zlib.crc32(f"{item}|{p}|{readout}|{r}".encode()))       # PLAN: crc32("<item>|<pattern>|<readout>|<row>")
            res = tester.get_stats_for_molecule(mol, meth, add_hydrogen_ohe=True)
        A["row"].append(r); A["n_atoms"].append(np.nan if mol is None else mol.GetNumAtoms())
        A["eig_chosen"].append(meth.meta.get("chosen_bonds", np.nan) if (method == "eig" and res is not None and meth.meta) else np.nan)
        if res is None:
            for k in ("auroc", "ap", "apb", "auroc_signed"):
                A[k].append(np.nan)
            scores.append(np.zeros(0)); signed.append(np.zeros(0))
            continue
        auroc, ap, apb, raw, _ = res
        raw = raw.detach().cpu().double()
        s_abs = torch.sum(torch.abs(raw), dim=1).numpy(); s_sig = torch.sum(raw, dim=1).numpy()
        gt = np.zeros(mol.GetNumAtoms(), int); gt[list(highlight_atoms_in_mol(mol, post_smarts(p)))] = 1
        A["auroc"].append(auroc); A["ap"].append(ap); A["apb"].append(apb)
        A["auroc_signed"].append(float(roc_auc_score(gt, s_sig)))
        scores.append(s_abs); signed.append(s_sig)
    off = np.cumsum([0] + [len(s) for s in scores])
    tag = f"P{p}_{readout}_{method}" + (f"_s{shard}" if nshard > 1 else "")
    os.makedirs(f"{T8}/{item}", exist_ok=True)
    out = f"{T8}/{item}/{tag}.npz"; tmp = out + ".tmp.npz"
    np.savez(tmp, **{k: np.asarray(v, dtype=float) for k, v in A.items()}, score_abs=np.concatenate(scores) if scores else np.zeros(0),
             score_signed=np.concatenate(signed) if signed else np.zeros(0), offsets=off, pattern=p, readout=readout, method=method,
             item=item, shard=shard, nshard=nshard)
    os.replace(tmp, out)
    v = np.asarray(A["auroc"], float)
    print(f"{tag}: {len(rows)} rows, {int(np.sum(~np.isnan(v)))} with a value", flush=True)


# ------------------------------------------------------------------------------------------- copies (T3)
def copy_info(mol, smarts):
    """(n_copies, stratum, stratum_matchonly). Copy atom set = match atoms + neighbours of D-property atoms (WOMBAT's GT rule)."""
    q = Chem.MolFromSmarts(smarts); d_idx = find_atoms_with_d_property(smarts)
    matches = mol.GetSubstructMatches(q)
    full, bare = [], []
    for m in matches:
        s = set(m)
        for i, a in enumerate(m):
            if i in d_idx:
                s |= {nb.GetIdx() for nb in mol.GetAtomWithIdx(a).GetNeighbors()}
        full.append(s); bare.append(set(m))
    return len(matches), stratum(full), stratum(bare)


def stratum(sets) -> str:
    k = len(sets)
    if k == 0:
        return "S0"
    if k == 1:
        return "S1"
    parent = list(range(k))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]; i = parent[i]
        return i
    any_overlap = False
    for i in range(k):
        for j in range(i + 1, k):
            if sets[i] & sets[j]:
                any_overlap = True; parent[find(i)] = find(j)
    clusters = len({find(i) for i in range(k)})
    if not any_overlap:
        return "S2d"
    return "S2o" if clusters == 1 else "S2m"


def copies(p):
    smiles = csv_rows(p); A = {"row": [], "n_copies": [], "stratum": [], "stratum_bare": []}
    for r, s in enumerate(smiles):
        mol = Chem.MolFromSmiles(s)
        try:
            mol = None if mol is None else Chem.RemoveAllHs(mol)
        except Chem.KekulizeException:
            mol = None
        n, st, sb = (0, "NA", "NA") if mol is None else copy_info(mol, post_smarts(p))
        A["row"].append(r); A["n_copies"].append(n); A["stratum"].append(st); A["stratum_bare"].append(sb)
    os.makedirs(f"{T8}/T3/copies", exist_ok=True)
    np.savez(f"{T8}/T3/copies/P{p}.npz", row=np.array(A["row"]), n_copies=np.array(A["n_copies"]),
             stratum=np.array(A["stratum"]), stratum_bare=np.array(A["stratum_bare"]))
    print(f"P{p}: {len(smiles)} rows", flush=True)


# ------------------------------------------------------------------------------------------- check
def check():
    res = {}; worst = 0.0
    for p in PATTERNS:
        smiles = csv_rows(p)
        for readout in ("r1", "r2"):
            model = set_readout(model_of(p), readout); F = WBForward(model, readout, "cpu"); d = 0.0; ng = 0
            for s in smiles[:50]:
                mol = Chem.RemoveAllHs(Chem.MolFromSmiles(s)); x, ei, e = mol_to_torch(mol, add_hydrogen_ohe=True)
                pairs, bid = bonds_of(ei)
                gs = [(x, e, ei)] + [drop_bonds(x, e, ei, bid != b) for b in range(len(pairs))] + [zero_atom(x, e, ei, i) for i in range(x.shape[0])]
                fb = F(gs)
                with torch.no_grad():
                    fu = torch.stack([model(g[0], g[1], g[2]).reshape(()).float() for g in gs])
                d = max(d, float((fb - fu).abs().max())); ng += len(gs)
            res[f"P{p}_{readout}"] = {"graphs": ng, "max_abs_diff": d}; worst = max(worst, d)
    ok = worst <= 1e-6
    os.makedirs(f"{T8}/T2", exist_ok=True)
    json.dump({"pass": ok, "worst": worst, "cells": res}, open(f"{T8}/T2/batch_check.json", "w"), indent=1)
    print(f"batch check: {'PASS' if ok else 'FAIL'}; largest |batched - unbatched| = {worst:.2e}", flush=True)
    sys.exit(0 if ok else 3)


def jobs():
    L = []
    for p in PATTERNS:
        L.append(f"copies {p} - - 0 1")
    for p in T1_PATTERNS:
        n = len(csv_rows(p))
        for r in ("r1", "r2"):
            ns = max(1, n // 1000)
            L += [f"T1 {p} {r} {m} {i} {ns}" for m in ("ig", "gnnexplainer") for i in range(ns)]
    for p in PATTERNS:
        for r in ("r1", "r2"):
            for m in METHODS_T2:
                if m == "gnnshap":
                    continue
                L.append(f"T2 {p} {r} {m} 0 1")
    gpu = [f"T2 {p} {r} gnnshap 0 1" for p in PATTERNS for r in ("r1", "r2")]
    open(f"{T8}/jobs_cpu.txt", "w").write("\n".join(L) + "\n")
    open(f"{T8}/jobs_gpu.txt", "w").write("\n".join(gpu) + "\n")
    print(f"{len(L)} CPU jobs, {len(gpu)} GPU jobs")


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("cmd", choices=["check", "copies", "run", "jobs"])
    a.add_argument("--item"); a.add_argument("--pattern", type=int); a.add_argument("--readout"); a.add_argument("--method")
    a.add_argument("--shard", type=int, default=0); a.add_argument("--nshard", type=int, default=1)
    a = a.parse_args()
    torch.set_num_threads(1)
    if a.cmd == "check":
        check()
    elif a.cmd == "copies":
        copies(a.pattern)
    elif a.cmd == "jobs":
        jobs()
    else:
        run(a.item, a.pattern, a.readout, a.method, a.shard, a.nshard)
