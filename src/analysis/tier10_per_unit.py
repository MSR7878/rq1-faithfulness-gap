"""
RQ1 Tier 10, S2 per unit: the reliance means the request asks for "per variant and seed". S2.txt reports the
per-variant means with a CI over seeds and a per-unit significance sign; this writes the per-unit numbers behind
those signs. Reads runs/rq1_tier10/S2/*.npz only; it recomputes nothing and overwrites nothing.

    python -m src.analysis.tier10_per_unit            -> runs/rq1_tier10/S2_per_unit.txt
"""
from __future__ import annotations

import numpy as np

from .tier10 import T10, units


def main():
    out = [
        "RQ1 Tier 10, S2 per unit: reliance on the indole group and on the planted halogen, one row per variant and",
        "seed (B-set, 150 molecules). Value = mean over molecules of the group's margin drop minus the mean drop over",
        "20 size-matched random-node sets. R1 = the group removed, R2 = its features set to 0. The halogen columns",
        "average only the molecules that carry a planted halogen (n hal); at p = 0 there are none.",
        "Same npz files as S2.txt, which has the per-variant means, their CI over the 5 seeds and the Wilcoxon signs.",
        "",
        f"{'unit':<14}{'n hal':>7}{'indole R1':>12}{'indole R2':>12}{'halogen R1':>13}{'halogen R2':>13}",
    ]
    for u in units():
        z = np.load(f"{T10}/S2/{u}.npz", allow_pickle=False)
        hal = z["has_sc"].astype(bool)
        row = f"{u:<14}{int(hal.sum()):>7}"
        for key, sel in (("gt", slice(None)), ("sc", hal)):
            for rule in ("R1", "R2"):
                d = z[f"{key}_{rule}"][sel] - z[f"{key}_null_{rule}"][sel]
                w = 12 if key == "gt" else 13
                row += f"{'  not defined' if d.size == 0 else f'{d.mean():+.3f}':>{w}}"
        out.append(row)
    open(f"{T10}/S2_per_unit.txt", "w", encoding="utf-8").write("\n".join(out) + "\n")
    print("\n".join(out))


if __name__ == "__main__":
    main()
