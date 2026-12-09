"""
RQ1 Tier 10 (runs/rq1_tier10/PLAN.md): B-XAIC indole with a planted halogen shortcut.

One chlorine atom is added to a fraction p of the indole-positive molecules, single-bonded, on a heavy atom outside the indole
match where that sanitises. Labels, molecules, molecule order, negatives and the indole mask are unchanged; the planted atom is
never part of the ground-truth mask. The planting sets are nested in p (p25 subset of p50 subset of p75 subset of p100).

  python -m src.data.bxaic_shortcut build        -> data/bxaic/t10/planted.pt (+ stats.json)

The loaders bxaic_t10_p0 ... bxaic_t10_p100 (src/data/__init__.py) read that file and the base B-XAIC indole list; each Data
also carries `sc_mask`, true on the planted atom.
"""
from __future__ import annotations

import json
import os
import zlib

import numpy as np
import torch
from rdkit import Chem, RDLogger
from torch_geometric.data import Data

from . import DatasetMeta
from .bxaic import BXAIC_TASKS, SYMBOLS, _mol_to_graph, _parse_node_mask, _default_root, load_bxaic

RDLogger.DisableLog("rdApp.*")

FRACTIONS = [0, 25, 50, 75, 100]
HALOGENS = {"F", "Cl", "Br", "I"}
PLANTED_SYMBOL = "Cl"
SEED = 10000


def t10_dir() -> str:
    return os.path.join(_default_root(), "t10")


def _rng(stream: str, *extra):
    return np.random.default_rng([SEED, zlib.crc32(stream.encode()), *extra])


def _sanitised(mol):
    """A sanitised copy of the record, or None if it does not sanitise."""
    m = Chem.Mol(mol)
    try:
        Chem.SanitizeMol(m)
    except Exception:
        return None
    return m


def _try_plant(mol, a: int):
    """Add one PLANTED_SYMBOL atom bonded to atom a; return (sanitised mol, new atom index) or None."""
    rw = Chem.RWMol(mol)
    idx = rw.AddAtom(Chem.Atom(PLANTED_SYMBOL))
    rw.AddBond(int(a), idx, Chem.BondType.SINGLE)
    m2 = rw.GetMol()
    try:
        Chem.SanitizeMol(m2)
    except Exception:
        return None
    return m2, idx


def plant_one(mol, gt_mask: np.ndarray, mol_idx: int):
    """(mol, new atom index, where) with where in {'outside', 'inside'}; (None, None, 'failed') if nothing sanitises."""
    r = _rng("t10|plant", int(mol_idx))
    n = mol.GetNumAtoms()
    heavy_h = [i for i in range(n) if mol.GetAtomWithIdx(i).GetTotalNumHs() >= 1]
    outside = [i for i in heavy_h if not gt_mask[i]]
    inside = [i for i in heavy_h if gt_mask[i]]
    for where, cand in (("outside", outside), ("inside", inside)):
        cand = [int(i) for i in r.permutation(cand)] if cand else []
        for a in cand:
            got = _try_plant(mol, a)
            if got is not None:
                return got[0], got[1], where
    return None, None, "failed"


def build():
    """One pass over the B-XAIC SDF: the planted graph of every indole-positive molecule, plus the plant order and stats."""
    root = _default_root()
    csv_path, sdf_path = os.path.join(root, "data.csv"), os.path.join(root, "explanations.sdf")
    import pandas as pd
    df = pd.read_csv(csv_path)
    labels = [int(v) for v in df["indole"].tolist()]
    prop = BXAIC_TASKS["indole"]

    pos = [i for i, y in enumerate(labels) if y == 1]
    order = [int(i) for i in _rng("t10|plant-order").permutation(pos)]

    planted, where_of, nat_hal = {}, {}, np.zeros(len(labels), dtype=bool)
    base_bad = []
    suppl = Chem.SDMolSupplier(sdf_path, sanitize=False)
    for i, mol in enumerate(suppl):
        if mol is None:
            raise RuntimeError(f"B-XAIC SDF record {i} could not be read")
        nat_hal[i] = any(a.GetSymbol() in HALOGENS for a in mol.GetAtoms())
        if labels[i] != 1:
            continue
        ms = _sanitised(mol)
        if ms is None:
            base_bad.append(i); where_of[i] = "base_not_sanitised"; continue
        gt = _parse_node_mask(mol.GetProp(prop), mol.GetNumAtoms()).numpy()
        m2, a2, where = plant_one(ms, gt, i)
        where_of[i] = where
        if m2 is None:
            continue
        x, ei, ea = _mol_to_graph(m2)
        if x.shape[0] != mol.GetNumAtoms() + 1:
            raise RuntimeError(f"molecule {i}: planted graph has {x.shape[0]} atoms, expected {mol.GetNumAtoms() + 1}")
        planted[i] = {"x": x, "edge_index": ei, "edge_attr": ea, "sc_atom": int(a2), "where": where}
        if a2 != mol.GetNumAtoms():
            raise RuntimeError(f"molecule {i}: planted atom index {a2}, expected {mol.GetNumAtoms()}")

    stats = {"n_molecules": len(labels), "n_positive": len(pos),
             "planted_ok": len(planted),
             "planted_outside": sum(1 for v in where_of.values() if v == "outside"),
             "planted_inside": sum(1 for v in where_of.values() if v == "inside"),
             "planting_failed": sum(1 for v in where_of.values() if v == "failed"),
             "base_not_sanitised": len(base_bad),
             "natural_halogen_negatives": int(nat_hal[[i for i, y in enumerate(labels) if y == 0]].sum()),
             "n_negative": int(sum(1 for y in labels if y == 0)),
             "natural_halogen_positives": int(nat_hal[pos].sum()),
             "variants": {}}
    for q in FRACTIONS:
        k = int(round(q / 100 * len(pos)))
        sel = [i for i in order[:k]]
        ok = [i for i in sel if i in planted]
        stats["variants"][f"p{q}"] = {"selected": len(sel), "with_halogen": len(ok),
                                      "share_of_positives": len(ok) / len(pos),
                                      "inside_match": sum(1 for i in ok if planted[i]["where"] == "inside")}
    os.makedirs(t10_dir(), exist_ok=True)
    out = os.path.join(t10_dir(), "planted.pt")
    torch.save({"planted": planted, "order": order, "labels": labels,
                "natural_halogen": torch.as_tensor(nat_hal), "stats": stats}, out + ".tmp")
    os.replace(out + ".tmp", out)
    json.dump(stats, open(os.path.join(t10_dir(), "stats.json"), "w"), indent=1)
    print(f"planted {len(planted)} of {len(pos)} positives "
          f"(outside {stats['planted_outside']}, inside {stats['planted_inside']}, failed {stats['planting_failed']}, "
          f"base not sanitised {stats['base_not_sanitised']}) -> {out}", flush=True)
    return stats


_P = {}


def _planted_file():
    f = os.path.join(t10_dir(), "planted.pt")
    if f not in _P:
        if not os.path.exists(f):
            raise FileNotFoundError(f"missing {f!r}; run `python -m src.data.bxaic_shortcut build` first")
        _P[f] = torch.load(f, weights_only=False)
    return _P[f]


def load_shortcut(q: int, **kw) -> tuple[list, DatasetMeta]:
    """B-XAIC indole with the planted halogen in the first q% of the plant order (q in FRACTIONS)."""
    if q not in FRACTIONS:
        raise ValueError(f"unknown shortcut fraction {q}; choose from {FRACTIONS}")
    base, _ = load_bxaic(task="indole")
    blob = _planted_file(); planted = blob["planted"]; order = blob["order"]
    k = int(round(q / 100 * len(order)))
    sel = {i for i in order[:k] if i in planted}
    out = []
    for i, d in enumerate(base):
        if i in sel:
            p = planted[i]; n = p["x"].shape[0]
            sc = torch.zeros(n, dtype=torch.bool); sc[p["sc_atom"]] = True
            gt = torch.zeros(n, dtype=torch.bool); gt[:n - 1] = d.node_gt_mask.bool()
            out.append(Data(x=p["x"], edge_index=p["edge_index"], edge_attr=p["edge_attr"], y=d.y,
                            node_gt_mask=gt, sc_mask=sc, split=d.split))
        else:
            out.append(Data(x=d.x, edge_index=d.edge_index, edge_attr=d.edge_attr, y=d.y,
                            node_gt_mask=d.node_gt_mask.bool(), sc_mask=torch.zeros(d.num_nodes, dtype=torch.bool),
                            split=d.split))
    npos = int(sum(int(d.y.item()) for d in out))
    meta = DatasetMeta(name=f"bxaic:indole+shortcut_p{q}", num_graphs=len(out), num_node_features=len(SYMBOLS),
                       num_edge_features=1, num_classes=2, task_type="binary-classification",
                       has_node_gt=True, has_edge_gt=False,
                       notes=f"Tier 10 planted-halogen variant p={q / 100}; {len(sel)} molecules carry a planted "
                             f"{PLANTED_SYMBOL}; neg/pos = {len(out) - npos}/{npos}.")
    return out, meta


if __name__ == "__main__":
    import argparse
    a = argparse.ArgumentParser(); a.add_argument("cmd", choices=["build"]); a = a.parse_args()
    build()
