"""
RQ1 Tier 9 (runs/rq1_tier9/PLAN.md), WOMBAT parts. Uses src/analysis/tier8_wombat.py unchanged.

  prev --pattern P                       T2: number of connected components of WOMBAT's GT atom mask on the RDKit molecule
                                         graph, for every row of the pattern's CSV          -> runs/rq1_tier9/T2/wombat_P<p>.npz
  peel --pattern P --readout R --method occ|eig
                                         T3: "peel and repeat" on the Tier 8 T2 rows (first 1,000 positives), AUROC / AP
                                         through WOMBAT's own tester                         -> runs/rq1_tier9/T3/P<p>_<r>_<m>.npz
  jobs                                   job list

Peel loop (PLAN): zero the hidden atoms' feature rows (bonds kept); stop when f <= 1e-6, when no unhidden atom has a positive
score ("stalled"), or after 5 rounds; hide the connected component, among unhidden atoms with a positive score, that holds the
argmax (lowest index on ties). Merged scores: lex_scores(6 - round, or 0 if never hidden; that round's score, or the last
computed score if never hidden).
"""
from __future__ import annotations

import argparse
import os
import zlib

import numpy as np
import torch
from rdkit import Chem

from . import tier8_wombat as W
from .tier2_common import lex_scores

T9 = os.environ.get("T9_DIR", "runs/rq1_tier9")       # T9_DIR only for the smoke test
MAX_ROUNDS, TOL = 5, 1e-6
STOP = {"reached0": 0, "stalled": 1, "cap": 2}


def mol_of(smiles):
    """As Tier 8: RDKit mol with Hs removed; None if it does not parse or kekulize."""
    mol = Chem.MolFromSmiles(smiles)
    try:
        return None if mol is None else Chem.RemoveAllHs(mol)
    except Chem.KekulizeException:
        return None


def components_of(atoms, adj):
    atoms = set(int(a) for a in atoms); seen, out = set(), []
    for v in sorted(atoms):
        if v in seen:
            continue
        stack, comp = [v], []
        seen.add(v)
        while stack:
            a = stack.pop(); comp.append(a)
            for b in adj[a]:
                if b in atoms and b not in seen:
                    seen.add(b); stack.append(b)
        out.append(sorted(comp))
    return out


# ------------------------------------------------------------------------------------------- T2 prevalence (WOMBAT)
def prev(p):
    smiles = W.csv_rows(p); smarts = W.post_smarts(p)
    cp = np.load(f"{W.T8}/T3/copies/P{p}.npz")
    A = {"row": [], "n_comp": [], "n_gt": [], "n_atoms": [], "has_value": []}
    for r, s in enumerate(smiles):
        mol = mol_of(s)
        gt = sorted(W.highlight_atoms_in_mol(mol, smarts)) if mol is not None else []
        ok = mol is not None and len(gt) > 0
        nc = -1
        if ok:
            adj = [[nb.GetIdx() for nb in mol.GetAtomWithIdx(i).GetNeighbors()] for i in range(mol.GetNumAtoms())]
            nc = len(components_of(gt, adj))
        A["row"].append(r); A["n_comp"].append(nc); A["n_gt"].append(len(gt))
        A["n_atoms"].append(mol.GetNumAtoms() if mol is not None else -1); A["has_value"].append(int(ok))
    os.makedirs(f"{T9}/T2", exist_ok=True)
    np.savez(f"{T9}/T2/wombat_P{p}.npz", **{k: np.array(v) for k, v in A.items()}, stratum=cp["stratum"], pattern=p)
    print(f"P{p}: {len(smiles)} rows, {int(np.sum(A['has_value']))} with a value", flush=True)


# ------------------------------------------------------------------------------------------- T3 peel and repeat
class PeelWB(W.AttributionMethod):
    """Peel and repeat around an inner Tier 8 method (OcclusionWB or EiGWB), used unchanged."""

    def __init__(self, inner, **k):
        super().__init__(**k); self.inner = inner; self.F = inner.F; self.meta = None

    def explain(self, example_x, example_e, edge_index):
        x, e, ei = example_x, example_e, edge_index.long(); n = x.shape[0]
        adj = [[] for _ in range(n)]
        for a, b in ei.t().tolist():
            if b not in adj[a]:
                adj[a].append(b)
            if a not in adj[b]:
                adj[b].append(a)
        hidden = np.zeros(n, bool); rnd = np.zeros(n); sec = np.zeros(n); last = np.zeros(n)
        reason, rounds, f_seq = "cap", 0, []
        for k in range(1, MAX_ROUNDS + 1):
            xk = x.clone(); xk[torch.as_tensor(np.flatnonzero(hidden), dtype=torch.long)] = 0.0
            f = float(self.F([(xk, e, ei)])[0]); f_seq.append(f)
            if f <= TOL:
                reason = "reached0"; break
            s, _ = self.inner.explain(xk, e, ei)
            s = s.detach().double().reshape(-1).numpy(); last = s.copy(); rounds = k
            P = np.flatnonzero((~hidden) & (s > 0))
            if len(P) == 0:
                reason = "stalled"; break
            a = int(P[np.argmax(s[P])])                 # np.argmax: first maximum = lowest index among P on ties
            comp = next(c for c in components_of(P, adj) if a in c)
            rnd[comp] = MAX_ROUNDS + 1 - k; sec[comp] = s[comp]; hidden[comp] = True
        else:
            xk = x.clone(); xk[torch.as_tensor(np.flatnonzero(hidden), dtype=torch.long)] = 0.0
            f_seq.append(float(self.F([(xk, e, ei)])[0]))
            if f_seq[-1] <= TOL:
                reason = "reached0"
        sec = np.where(hidden, sec, last)
        merged = lex_scores(rnd, sec)
        self.meta = {"reason": reason, "rounds": rounds, "n_hidden": int(hidden.sum()), "f_end": f_seq[-1], "f0": f_seq[0]}
        return torch.as_tensor(merged, dtype=torch.float32)[:, None], None


def peel(p, readout, method):
    smiles = W.csv_rows(p); rows = W.rows_for("T2", p, method)
    model = W.set_readout(W.model_of(p), readout)
    inner = W.make_method(method, model, p, readout)
    meth = PeelWB(inner, model=model, model_smarts=W.post_smarts(p), positive_smiles=[], negative_smiles=[])
    tester = W.PositiveExplainabilityMethodTester(model, [smiles[r] for r in rows], W.post_smarts(p))
    st = np.load(f"{W.T8}/T3/copies/P{p}.npz")["stratum"]
    A = {k: [] for k in ("row", "auroc", "ap", "apb", "rounds", "stop", "n_hidden", "f0", "f_end", "n_atoms")}
    for r in rows:
        mol = mol_of(smiles[r]); res = None
        if mol is not None:
            W.seed_all(zlib.crc32(f"T9T3|{p}|{readout}|{r}".encode()))
            res = tester.get_stats_for_molecule(mol, meth, add_hydrogen_ohe=True)
        A["row"].append(r); A["n_atoms"].append(np.nan if mol is None else mol.GetNumAtoms())
        if res is None:
            for k in ("auroc", "ap", "apb", "rounds", "stop", "n_hidden", "f0", "f_end"):
                A[k].append(np.nan)
            continue
        auroc, ap, apb, _, _ = res; m = meth.meta
        A["auroc"].append(auroc); A["ap"].append(ap); A["apb"].append(apb); A["rounds"].append(m["rounds"])
        A["stop"].append(STOP[m["reason"]]); A["n_hidden"].append(m["n_hidden"]); A["f0"].append(m["f0"]); A["f_end"].append(m["f_end"])
    os.makedirs(f"{T9}/T3", exist_ok=True)
    out = f"{T9}/T3/P{p}_{readout}_{method}.npz"; tmp = out + ".tmp.npz"
    np.savez(tmp, **{k: np.asarray(v, dtype=float) for k, v in A.items()}, stratum=st[np.asarray(rows)], pattern=p,
             readout=readout, method=method)
    os.replace(tmp, out)
    v = np.asarray(A["auroc"], float)
    print(f"P{p}_{readout}_{method}: {len(rows)} rows, {int(np.sum(~np.isnan(v)))} with a value", flush=True)


def jobs():
    L = [f"prev --pattern {p}" for p in W.PATTERNS]
    L += [f"peel --pattern {p} --readout {r} --method {m}" for p in W.PATTERNS for r in ("r1", "r2") for m in ("occ", "eig")]
    print("\n".join(L))


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("cmd", choices=["prev", "peel", "jobs"]); a.add_argument("--pattern", type=int)
    a.add_argument("--readout"); a.add_argument("--method")
    a = a.parse_args()
    torch.set_num_threads(1)
    {"prev": lambda: prev(a.pattern), "peel": lambda: peel(a.pattern, a.readout, a.method), "jobs": jobs}[a.cmd]()
