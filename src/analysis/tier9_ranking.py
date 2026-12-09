"""
RQ1 Tier 9, descriptive follow-up: rank the 5 methods by mean per-molecule AUROC (merged and min-copy) on 1-group and on 2+ group
molecules separately, for each of the 6 T1 groups, from runs/rq1_tier9/T1 (no new runs).

Molecules: as T1 (tier9_report.load_group: molecules without an AUROC for any method left out). Means pooled over seeds.
CIs: hierarchical bootstrap (seeds with replacement, then molecules within seed and stratum), 2,000 reps, seed 2026, 95% percentile;
all methods share the same resampled molecules, so pairwise differences are paired.
                                                       -> runs/rq1_tier9/ranking_by_stratum.md (+ .json)
    python -m src.analysis.tier9_ranking
"""
from __future__ import annotations

import itertools
import json

import numpy as np

from .tier9_report import GNAME, GROUPS, METHODS, MNAME, REPS, SEED, T9, load_group

STRATA = {"1": "1 group", "2+": "2+ groups"}
METRICS = {"merged": "merged", "mincopy": "min-copy"}


def boot(seeds, stratum, metric):
    """Point means per method, bootstrap means (REPS x methods) for one group / stratum / metric."""
    sel = [(~d["two"]) if stratum == "1" else d["two"] for d in seeds]
    X = [np.stack([d[f"{m}__{metric}"][s] for m in METHODS], 1) for d, s in zip(seeds, sel)]   # per seed: molecules x methods
    point = np.concatenate(X).mean(0)
    rng = np.random.default_rng(SEED); S = len(X); B = np.empty((REPS, len(METHODS)))
    for r in range(REPS):
        parts = [X[s][rng.integers(0, len(X[s]), len(X[s]))] for s in rng.integers(0, S, S) if len(X[s])]
        B[r] = np.concatenate(parts).mean(0)
    return point, B, int(sum(len(x) for x in X))


def cell(seeds, stratum, metric):
    point, B, n = boot(seeds, stratum, metric)
    order = list(np.argsort(-point, kind="stable"))
    top_share = np.bincount(B.argmax(1), minlength=len(METHODS)) / REPS
    pairs = {}
    for i, j in itertools.combinations(range(len(METHODS)), 2):
        d = B[:, i] - B[:, j]
        pairs[f"{METHODS[i]}-{METHODS[j]}"] = [float(point[i] - point[j]), float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))]
    a, b = order[0], order[1]; d = B[:, a] - B[:, b]
    lo = float(np.percentile(d, 2.5))
    return {"n": n, "mean": {m: float(point[k]) for k, m in enumerate(METHODS)},
            "ci": {m: [float(np.percentile(B[:, k], 2.5)), float(np.percentile(B[:, k], 97.5))] for k, m in enumerate(METHODS)},
            "rank": [METHODS[k] for k in order], "top_share": {m: float(top_share[k]) for k, m in enumerate(METHODS)},
            "top_vs_second": [float(point[a] - point[b]), lo, float(np.percentile(d, 97.5))], "top_separated": lo > 0,
            "pairs": pairs}


def fmt_ci(t):
    return f"{t[0]:+.3f} [{t[1]:+.3f}, {t[2]:+.3f}]"


def main():
    R = {}; L = []
    L += ["# RQ1 Tier 9: method ranking by number of GT groups", "",
          "Descriptive only, with no prediction and no new runs. Source: the Tier 9 T1 per-molecule AUROCs (`runs/rq1_tier9/T1/`),",
          "computed by `src/analysis/tier9_ranking.py`. Numbers: `ranking_by_stratum.json`.", "",
          "- **Molecules:** as in T1. The 5 PAINS molecules without an AUROC are left out. Means are pooled over seeds.",
          "- **Merged AUROC:** all GT atoms against the non-GT atoms. **Min-copy AUROC:** the worst single GT group against the non-GT atoms.",
          "  On 1-group molecules the two are equal, so min-copy is shown for 2+ group molecules only.",
          f"- **CIs:** hierarchical bootstrap (seeds, then molecules within seed and stratum), {REPS} reps, seed {SEED}, 95% percentile.",
          "  All methods share the resampled molecules, so the differences are paired.",
          "- **Top separated:** the CI of (top − second) is above 0. **Top share:** the share of bootstrap replicates in which a method ranks first.",
          "- **GNNExplainer** is the method the Tier 9 request called \"GNN\".", ""]
    flags = []
    for g in GROUPS:
        S = load_group(g); R[g] = {}
        for st, met in (("1", "merged"), ("2+", "merged"), ("2+", "mincopy")):
            R[g][f"{st}|{met}"] = cell(S, st, met)
        c1, c2, c3 = R[g]["1|merged"], R[g]["2+|merged"], R[g]["2+|mincopy"]
        ch_m = c1["rank"][0] != c2["rank"][0]; ch_c = c1["rank"][0] != c3["rank"][0]
        R[g]["top_changes"] = {"merged_1_vs_2plus": ch_m, "1_merged_vs_2plus_mincopy": ch_c}
        flags.append((g, c1, c2, c3, ch_m, ch_c))

    # summary
    L += ["## Summary: top method by stratum", "",
          "| Group | 1 group (merged) | 2+ groups (merged) | 2+ groups (min-copy) | Top changes? |", "|---|---|---|---|---|"]
    for g, c1, c2, c3, ch_m, ch_c in flags:
        def top(c):
            t = c["rank"][0]
            return f"{MNAME[t]} {c['mean'][t]:.3f} ({'separated' if c['top_separated'] else 'not separated'}; top share {c['top_share'][t]:.2f})"
        chg = []
        if ch_m:
            chg.append("**yes** (merged)")
        if ch_c:
            chg.append("**yes** (min-copy)")
        L.append(f"| {GNAME[g]} | {top(c1)} | {top(c2)} | {top(c3)} | {', '.join(chg) if chg else 'no'} |")
    L.append("")

    # per group
    for g, c1, c2, c3, ch_m, ch_c in flags:
        L += [f"## {GNAME[g]}", "", f"Molecules: {c1['n']} with 1 group, {c2['n']} with 2+ groups.", "",
              "| Method | 1 group, merged | 2+ groups, merged | 2+ groups, min-copy | Rank (1 / 2+ / 2+ min-copy) |", "|---|---|---|---|---|"]
        for m in METHODS:
            rk = "/".join(str(c["rank"].index(m) + 1) for c in (c1, c2, c3))
            L.append(f"| {MNAME[m]} | " + " | ".join(f"{c['mean'][m]:.3f} [{c['ci'][m][0]:.3f}, {c['ci'][m][1]:.3f}]" for c in (c1, c2, c3))
                     + f" | {rk} |")
        L += ["", "Top minus second:", ""]
        for lab, c in (("1 group, merged", c1), ("2+ groups, merged", c2), ("2+ groups, min-copy", c3)):
            L.append(f"- {lab}: {MNAME[c['rank'][0]]} − {MNAME[c['rank'][1]]} = {fmt_ci(c['top_vs_second'])}"
                     f" ({'separated' if c['top_separated'] else 'not separated'})")
        L += ["", "Pairwise differences (row method − column method), mean AUROC with 95% CI:", ""]
        for lab, c in (("1 group, merged", c1), ("2+ groups, merged", c2), ("2+ groups, min-copy", c3)):
            L += [f"*{lab}*", "", "| | " + " | ".join(MNAME[m] for m in METHODS[1:]) + " |", "|---" * len(METHODS) + "|"]
            for i, a in enumerate(METHODS[:-1]):
                row = []
                for j, b in enumerate(METHODS[1:], start=1):
                    row.append(fmt_ci(c["pairs"][f"{a}-{b}"]) if j > i else "")
                L.append(f"| {MNAME[a]} | " + " | ".join(row) + " |")
            L.append("")
    open(f"{T9}/ranking_by_stratum.md", "w", encoding="utf-8").write("\n".join(L) + "\n")
    json.dump(R, open(f"{T9}/ranking_by_stratum.json", "w"), indent=1)
    print("\n".join(L[:40]))


if __name__ == "__main__":
    main()
