"""
Dataset loaders for RQ1 (Phase 2).

Every loader returns ``(data_list, meta)`` where

* ``data_list`` is a ``list[torch_geometric.data.Data]`` with, at minimum,
  ``x``, ``edge_index``, ``edge_attr`` (may be ``None``), and ``y``.
  Graph-classification label ``y`` has shape ``[1, 1]`` (float for binary
  MoleculeNet tasks, long for MUTAG) so a single tensor stacks cleanly.
* ``meta`` is a :class:`DatasetMeta` describing feature widths, the task,
  and whether node/edge ground-truth masks are attached
  (``data.node_gt_mask`` / ``data.edge_gt_mask``).

The five RQ1 datasets (see ``configs/rq1_metric_spec.md``):

    mutag            MUTAG, standard TUDataset            no ground truth
    mutag_graphxai   MUTAG + GraphXAI substructure GT     node + edge GT
    bbbp             BBBP, MoleculeNet                    no ground truth
    tox21_srp53      Tox21 SR-p53 task only, MoleculeNet  no ground truth
    bxaic            B-XAIC (mproszewska/B-XAIC)          node (+ edge) GT
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class DatasetMeta:
    name: str
    num_graphs: int
    num_node_features: int
    num_edge_features: int
    num_classes: int
    task_type: str  # "binary-classification" for all Phase-1 datasets
    has_node_gt: bool = False
    has_edge_gt: bool = False
    notes: str = ""


from functools import partial  # noqa: E402

from .standard import (  # noqa: E402
    load_mutag, load_bbbp, load_tox21, load_tox21_srp53, TOX21_TASKS,
)
from .graphxai_mutag import load_mutag_graphxai  # noqa: E402
from .bxaic import load_bxaic, BXAIC_TASKS  # noqa: E402
from .graphxai_mutagenicity import load_mutagenicity_graphxai  # noqa: E402

LOADERS = {
    "mutag": load_mutag,
    "mutag_graphxai": load_mutag_graphxai,
    "mutagenicity_graphxai": load_mutagenicity_graphxai,   # GraphXAI Mutagenicity (1,768 graphs, set-valued GT)
    "bbbp": load_bbbp,
    "tox21_srp53": load_tox21_srp53,   # legacy name (Phase-2/3 ckpt + results)
    "bxaic": load_bxaic,               # legacy name == bxaic:indole
}
# one entry per Tox21 endpoint: tox21_NR-AR ... tox21_SR-p53 (12-endpoint scale-out)
LOADERS.update({f"tox21_{ep}": partial(load_tox21, ep) for ep in TOX21_TASKS})
# one entry per B-XAIC task: bxaic_indole / bxaic_PAINS / bxaic_X / ... -- distinct
# ckpt / cache / result files per task (bare "bxaic" would collide on --bxaic-task).
LOADERS.update({f"bxaic_{t}": partial(load_bxaic, task=t) for t in BXAIC_TASKS})
# RQ1 Tier 10 (runs/rq1_tier10/PLAN.md): B-XAIC indole with a planted halogen in p% of the positives. Separate keys, so
# bxaic_indole and every earlier unit are untouched.
from .bxaic_shortcut import FRACTIONS as _T10_FRACTIONS, load_shortcut  # noqa: E402

LOADERS.update({f"bxaic_t10_p{q}": partial(load_shortcut, q) for q in _T10_FRACTIONS})

__all__ = [
    "DatasetMeta",
    "LOADERS",
    "BXAIC_TASKS",
    "TOX21_TASKS",
    "load_mutag",
    "load_mutag_graphxai",
    "load_bbbp",
    "load_tox21",
    "load_tox21_srp53",
    "load_bxaic",
]
