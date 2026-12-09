"""
RQ1 Tier 10 reports (runs/rq1_tier10/PLAN.md). Writes runs/rq1_tier10/S1..S4 .txt and .json.
    python -m src.analysis.tier10_report S1|S2|S3|S4|all
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np
from scipy.stats import spearmanr, wilcoxon

from .mutagenicity_report import holm
from .tier10 import FRACTIONS, METHODS, MNAME, SEEDS, T10, frac_of, out_json_of, seed_of, units

REPS, SEED = 2000, 2026
RULES = ["R1", "R2", "R3"]
PRIMARY_RULE = "R2"
OUT = []


def P(s=""):
    OUT.append(s); print(s)


def f3(v):
    return "   nan" if v is None or not np.isfinite(v) else f"{v:.3f}"


def ci(t):
    return f"{t[0]:+.3f} [{t[1]:+.3f}, {t[2]:+.3f}]"


def write(name, res):
    os.makedirs(T10, exist_ok=True)
    open(f"{T10}/{name}.txt", "w", encoding="utf-8").write("\n".join(OUT) + "\n")
    json.dump(res, open(f"{T10}/{name}.json", "w"), indent=1, default=float)
    OUT.clear()


def units_of(q) -> list[str]:
    return [f"t10_p{q}_s{s}" for s in SEEDS]


def boot_seeds(vals_by_seed, stat, reps=REPS, seed=SEED):
    """Bootstrap over seeds: vals_by_seed is a list (one entry per seed) of whatever `stat` consumes."""
    rng = np.random.default_rng(seed); S = len(vals_by_seed)
    point = stat([vals_by_seed[s] for s in range(S)])
    v = [stat([vals_by_seed[s] for s in rng.integers(0, S, S)]) for _ in range(reps)]
    v = np.array(v, dtype=float)
    return point, float(np.nanpercentile(v, 2.5)), float(np.nanpercentile(v, 97.5))


# ------------------------------------------------------------------------------------------- S1
def S1():
    st = json.load(open("data/bxaic/t10/stats.json"))
    res = {"planting": st, "units": {}}
    P("RQ1 Tier 10, S1: the five planted-halogen variants of B-XAIC indole, and the 25 D-MPNNs (runs/rq1_tier10/PLAN.md)")
    P("One chlorine atom is added to a fraction p of the indole-positive molecules, outside the indole match where that")
    P("sanitises. Labels, molecules, negatives and the indole mask are unchanged.")
    P()
    P(f"Base data: {st['n_molecules']} molecules, {st['n_positive']} indole-positive, {st['n_negative']} negative.")
    P(f"  planting succeeded for {st['planted_ok']} positives; outside the match {st['planted_outside']}, "
      f"inside the match {st['planted_inside']}, no atom worked {st['planting_failed']}, "
      f"base record did not sanitise {st['base_not_sanitised']}")
    P(f"  natural halogen (F/Cl/Br/I already present): negatives {st['natural_halogen_negatives']}/{st['n_negative']} "
      f"({st['natural_halogen_negatives'] / st['n_negative']:.3f}), positives "
      f"{st['natural_halogen_positives']}/{st['n_positive']} ({st['natural_halogen_positives'] / st['n_positive']:.3f})")
    P()
    P(f"{'variant':<10}{'selected':>10}{'with halogen':>14}{'share of pos':>14}{'inside match':>14}"
      f"{'test acc (mean)':>17}{'test AUROC':>12}   per-seed test acc")
    for q in FRACTIONS:
        v = st["variants"][f"p{q}"]; acc, auc = [], []
        for u in units_of(q):
            m = json.load(open(out_json_of(u)))["metrics"]; acc.append(m["test_acc"]); auc.append(m["test_auroc"])
        res["units"][f"p{q}"] = {"test_acc": acc, "test_auroc": auc, **v}
        P(f"{'p' + str(q):<10}{v['selected']:>10}{v['with_halogen']:>14}{v['share_of_positives']:>14.3f}"
          f"{v['inside_match']:>14}{np.mean(acc):>17.4f}{np.mean(auc):>12.4f}   "
          + " ".join(f"{a:.4f}" for a in acc))
    P()
    P("The planted share of positives is p times the share whose planting succeeded; the realised share is the column above.")
    return res


# ------------------------------------------------------------------------------------------- S2
def rel_arrays(unit):
    z = np.load(f"{T10}/S2/{unit}.npz")
    return {f"{g}_{r}": z[f"{g}_{r}"] - z[f"{g}_null_{r}"] for g in ("gt", "sc") for r in ("R1", "R2")} | \
           {"has_sc": z["has_sc"], "n": len(z["mol_idx"]), "gt_size": z["gt_size"]}


def S2():
    res = {}
    P("RQ1 Tier 10, S2: reliance on the indole group and on the planted halogen (B-set, 150 molecules per unit)")
    P("Value per molecule = drop in the logit margin when the group is hidden, minus the mean drop over 20 random-node sets")
    P("of the same size. R1 = the group removed, R2 = its features set to 0. Mean over molecules; CI = bootstrap over the")
    P(f"5 seeds ({REPS} reps, seed {SEED}, 95% percentile). Per-unit Wilcoxon of group vs null, Holm over the 4 combinations.")
    A = {u: rel_arrays(u) for u in units()}
    P()
    P(f"{'variant':<9}{'n halogen':>11}" + "".join(f"{'indole ' + r:>26}" for r in ("R1", "R2"))
      + "".join(f"{'halogen ' + r:>26}" for r in ("R1", "R2")))
    for q in FRACTIONS:
        us = units_of(q); row = f"{'p' + str(q):<9}{int(np.mean([A[u]['has_sc'].sum() for u in us])):>11}"
        res[f"p{q}"] = {}
        for g in ("gt", "sc"):
            for r in ("R1", "R2"):
                vals = [A[u][f"{g}_{r}"][~np.isnan(A[u][f"{g}_{r}"])] for u in us]
                if all(len(v) == 0 for v in vals):
                    res[f"p{q}"][f"{g}_{r}"] = None; row += f"{'not defined':>26}"; continue
                t = boot_seeds(vals, lambda L: float(np.mean([np.mean(v) for v in L if len(v)])))
                res[f"p{q}"][f"{g}_{r}"] = list(t); row += f"{ci(t):>26}"
        P(row)
    P()
    P("Per-unit tests (Holm within a unit over the 4 combinations; '+' = group above its null, '-' = below, '.' = not significant)")
    P(f"{'unit':<16}{'indole R1':>11}{'indole R2':>11}{'halogen R1':>12}{'halogen R2':>12}{'n halogen':>11}")
    res["tests"] = {}
    for u in units():
        raw = {}
        for g in ("gt", "sc"):
            for r in ("R1", "R2"):
                v = A[u][f"{g}_{r}"]; v = v[~np.isnan(v)]
                raw[f"{g}_{r}"] = (1.0, 0) if len(v) < 6 or np.allclose(v, 0) else \
                    (float(wilcoxon(v, np.zeros_like(v), zero_method="wilcox").pvalue), int(np.sign(np.mean(v))))
        adj = holm({k: p for k, (p, _) in raw.items()})
        sign = {k: ("+" if raw[k][1] > 0 and adj[k] < .05 else "-" if raw[k][1] < 0 and adj[k] < .05 else ".") for k in raw}
        res["tests"][u] = {"p_adj": adj, "sign": sign}
        P(f"{u:<16}{sign['gt_R1']:>11}{sign['gt_R2']:>11}{sign['sc_R1']:>12}{sign['sc_R2']:>12}"
          f"{int(A[u]['has_sc'].sum()):>11}")

    # P-3: at p = 1, halogen reliance above indole reliance (R2) in at least 4 of 5 seeds
    P()
    hits, det = 0, []
    res["P-3"] = {"per_seed": {}}
    for u in units_of(100):
        g = A[u]["gt_R2"]; s = A[u]["sc_R2"]
        gm = float(np.nanmean(g)); sm = float(np.nanmean(s)); hit = sm > gm; hits += hit
        res["P-3"]["per_seed"][u] = {"indole_R2": gm, "halogen_R2": sm, "halogen_above": bool(hit)}
        det.append(f"s{seed_of(u)}: halogen {sm:+.3f} vs indole {gm:+.3f} {'>' if hit else '<='}")
    held = hits >= 4
    res["P-3"].update({"seeds": hits, "of": 5, "verdict": "HELD" if held else "FAILED"})
    P(f"P-3  at p = 1, halogen reliance (R2) above indole reliance in {hits} of 5 seeds -> {'HELD' if held else 'FAILED'}")
    for d in det:
        P(f"       {d}")
    return res


# ------------------------------------------------------------------------------------------- S3
def unit_means(unit):
    """Per method: mean GEA minus null, and mean Fid+ minus Fid- per rule (probability and logit)."""
    g = np.load(f"{T10}/S3/gea/{unit}.npz"); f = np.load(f"{T10}/S3/fid/{unit}.npz")
    gm = [float(np.mean(g[f"{w}__gea"] - g["rn"])) for w in METHODS]
    per = {}
    for sp in ("prob", "logit"):
        for r in RULES:
            per[f"{r}|{sp}"] = [float(np.mean(f[f"{w}_{r}_fidp_{sp}"] - f[f"{w}_{r}_fidm_{sp}"])) for w in METHODS]
    return np.array(gm), {k: np.array(v) for k, v in per.items()}, g, f


def agreement(unit):
    gm, per, g, f = unit_means(unit)
    out = {"gea_minus_null": {m: float(v) for m, v in zip(METHODS, gm)}, "fid": {}, "rho": {}}
    for k, v in per.items():
        out["fid"][k] = {m: float(x) for m, x in zip(METHODS, v)}
        out["rho"][k] = float(spearmanr(gm, v).statistic)
    # bootstrap over the A-set molecules, primary rule, probability space
    n = len(g["rn"]); rng = np.random.default_rng(SEED); vals = []
    G = np.stack([g[f"{w}__gea"] - g["rn"] for w in METHODS], 1)
    F = np.stack([f[f"{w}_{PRIMARY_RULE}_fidp_prob"] - f[f"{w}_{PRIMARY_RULE}_fidm_prob"] for w in METHODS], 1)
    for _ in range(REPS):
        j = rng.integers(0, n, n)
        vals.append(spearmanr(G[j].mean(0), F[j].mean(0)).statistic)
    vals = np.array(vals, dtype=float)
    out["rho_primary_ci"] = [out["rho"][f"{PRIMARY_RULE}|prob"], float(np.nanpercentile(vals, 2.5)), float(np.nanpercentile(vals, 97.5))]
    out["n_molecules"] = int(n)
    return out


def S3():
    res = {"units": {}}
    P("RQ1 Tier 10, S3: the agreement diagnostic under a planted shortcut (A-set, 20 molecules per unit)")
    P("Agreement = Spearman, over the 7 explainers, between mean GEA-minus-random-node (against the indole mask) and")
    P(f"mean Fid+ minus Fid-. Primary: rule {PRIMARY_RULE}, probability space. CI per unit = bootstrap over the A-set molecules.")
    P("Explainers: " + ", ".join(MNAME[m] for m in METHODS))
    for u in units():
        res["units"][u] = agreement(u)
    P()
    P(f"{'variant':<9}{'seed':>5}{'agreement R2 (prob) [CI over molecules]':>44}{'R1':>8}{'R3':>8}{'R2 logit':>10}")
    for q in FRACTIONS:
        for u in units_of(q):
            a = res["units"][u]
            P(f"{'p' + str(q):<9}{seed_of(u):>5}{ci(a['rho_primary_ci']):>44}{a['rho']['R1|prob']:>8.3f}"
              f"{a['rho']['R3|prob']:>8.3f}{a['rho']['R2|logit']:>10.3f}")
    P()
    P("Median agreement over the 5 seeds")
    P(f"{'variant':<9}" + "".join(f"{r + ' prob':>12}" for r in RULES) + "".join(f"{r + ' logit':>12}" for r in RULES))
    res["median"] = {}
    for q in FRACTIONS:
        row = f"{'p' + str(q):<9}"; res["median"][f"p{q}"] = {}
        for sp in ("prob", "logit"):
            for r in RULES:
                v = float(np.median([res["units"][u]["rho"][f"{r}|{sp}"] for u in units_of(q)]))
                res["median"][f"p{q}"][f"{r}|{sp}"] = v; row += f"{v:>12.3f}"
        P(row)
    P()
    P("Mean GEA minus random-node, and mean Fid+ minus Fid- (R2, probability), per method and variant")
    for lab, key in (("GEA - null", None), (f"Fid+ - Fid- ({PRIMARY_RULE}, prob)", f"{PRIMARY_RULE}|prob")):
        P(f"  {lab}")
        P(f"    {'variant':<9}" + "".join(f"{MNAME[m]:>14}" for m in METHODS))
        for q in FRACTIONS:
            vals = [np.mean([res["units"][u]["gea_minus_null" if key is None else "fid"][m] if key is None
                             else res["units"][u]["fid"][key][m] for u in units_of(q)]) for m in METHODS]
            P(f"    {'p' + str(q):<9}" + "".join(f"{v:>14.3f}" for v in vals))
    # P-1
    P()
    m0 = res["median"]["p0"][f"{PRIMARY_RULE}|prob"]; m1 = res["median"]["p100"][f"{PRIMARY_RULE}|prob"]
    h1 = m0 > 0.3 and m1 <= 0
    res["P-1"] = {"median_p0": m0, "median_p100": m1, "verdict": "HELD" if h1 else "FAILED"}
    P(f"P-1  median agreement ({PRIMARY_RULE}) > 0.3 at p = 0 and <= 0 at p = 1: "
      f"p0 {m0:+.3f}, p100 {m1:+.3f} -> {'HELD' if h1 else 'FAILED'}")
    # P-2
    pv = np.array([frac_of(u) / 100 for u in units()], dtype=float)
    av = np.array([res["units"][u]["rho"][f"{PRIMARY_RULE}|prob"] for u in units()], dtype=float)
    rho = float(spearmanr(pv, av).statistic)
    by_seed = {s: [(frac_of(u) / 100, res["units"][u]["rho"][f"{PRIMARY_RULE}|prob"]) for u in units() if seed_of(u) == s]
               for s in SEEDS}

    def stat(L):
        pp = np.array([p for part in L for p, _ in part]); aa = np.array([a for part in L for _, a in part])
        return float(spearmanr(pp, aa).statistic)
    t = boot_seeds([by_seed[s] for s in SEEDS], stat)
    h2 = rho < 0 and t[2] < 0
    res["P-2"] = {"rho": rho, "ci": list(t), "verdict": "HELD" if h2 else "FAILED"}
    P(f"P-2  Spearman of p against agreement over the 25 units < 0 with the CI below 0: rho = {rho:+.3f}, "
      f"CI [{t[1]:+.3f}, {t[2]:+.3f}] -> {'HELD' if h2 else 'FAILED'}")
    kill = not h1 and not h2
    res["kill_rule"] = {"both_failed": kill,
                        "statement": "P-1 and P-2 both failed: by the PLAN's kill rule the agreement diagnostic is dropped "
                                     "from the paper." if kill else "At least one of P-1 / P-2 held: the kill rule does not fire."}
    P()
    P("KILL RULE (registered in the PLAN): " + res["kill_rule"]["statement"])
    return res


# ------------------------------------------------------------------------------------------- S4
def S4():
    res = {"units": {}}
    P("RQ1 Tier 10, S4: redundancy inside the variants (B-set, 150 molecules per unit)")
    P("All-tied share = molecules whose EiG atom scores are all equal (|max - min| <= 1e-12). AUROC = per-molecule node")
    P("AUROC against the indole mask. Split by whether the molecule carries a PLANTED halogen.")
    P("The tie share uses the whole B-set; the two AUROC columns use the C-set (the first 60 B-set molecules), where")
    P("GNNShap was run (PLAN addendum: 12.45 s per molecule).")
    Z = {u: dict(np.load(f"{T10}/S4/{u}.npz")) for u in units()}
    P()
    P(f"{'variant':<9}{'n halogen':>11}{'n none':>8}" + f"{'EiG tied: halogen':>19}{'none':>8}"
      + f"{'EiG AUROC: halogen':>20}{'none':>8}" + f"{'GNNShap AUROC: hal':>20}{'none':>8}{'nat.hal (hal/none)':>20}")
    for q in FRACTIONS:
        us = units_of(q)
        def pool(key, sel, cset=False):
            out = []
            for u in us:
                m = (Z[u]["has_sc"] == 1) if sel else (Z[u]["has_sc"] == 0)
                if cset:
                    m = m & (Z[u]["in_c"] == 1)
                out.append(Z[u][key][m])
            return np.concatenate(out)
        nh = int(np.mean([int((Z[u]["has_sc"] == 1).sum()) for u in us])); nn = int(np.mean([int((Z[u]["has_sc"] == 0).sum()) for u in us]))
        cells = []
        for key in ("eig_tied", "eig_auroc", "gnnshap_auroc"):
            for sel in (True, False):
                v = pool(key, sel, cset=key.endswith("auroc")); cells.append(float(np.nanmean(v)) if len(v) else np.nan)
        natv = [float(np.nanmean(pool("nat_hal", sel))) if len(pool("nat_hal", sel)) else np.nan for sel in (True, False)]
        res[f"p{q}"] = {"n_halogen": nh, "n_none": nn, "eig_tied": cells[0:2], "eig_auroc": cells[2:4],
                        "gnnshap_auroc": cells[4:6], "natural_halogen": natv}
        P(f"{'p' + str(q):<9}{nh:>11}{nn:>8}{f3(cells[0]):>19}{f3(cells[1]):>8}{f3(cells[2]):>20}{f3(cells[3]):>8}"
          f"{f3(cells[4]):>20}{f3(cells[5]):>8}{f3(natv[0]) + '/' + f3(natv[1]):>20}")
    P()
    P("At p = 0 no molecule carries a planted halogen and at p = 1 (almost) none is indole-only, so the split is empty there.")
    # P-4 at p = 0.5
    us = units_of(50); per = []
    for u in us:
        z = Z[u]; h = z["has_sc"] == 1
        a = float(np.mean(z["eig_tied"][h])) if h.any() else np.nan
        b = float(np.mean(z["eig_tied"][~h])) if (~h).any() else np.nan
        per.append((u, a, b))
    pooled_h = np.concatenate([Z[u]["eig_tied"][Z[u]["has_sc"] == 1] for u in us])
    pooled_n = np.concatenate([Z[u]["eig_tied"][Z[u]["has_sc"] == 0] for u in us])
    diff = float(pooled_h.mean() - pooled_n.mean())
    t = boot_seeds([(Z[u]["eig_tied"][Z[u]["has_sc"] == 1], Z[u]["eig_tied"][Z[u]["has_sc"] == 0]) for u in us],
                   lambda L: float(np.mean(np.concatenate([x for x, _ in L])) - np.mean(np.concatenate([y for _, y in L]))))
    seeds_hit = sum(1 for _, a, b in per if np.isfinite(a) and np.isfinite(b) and a > b)
    held = diff > 0
    res["P-4"] = {"diff": diff, "ci": list(t), "halogen": float(pooled_h.mean()), "none": float(pooled_n.mean()),
                  "seeds_higher": seeds_hit, "per_seed": [{"unit": u, "halogen": a, "none": b} for u, a, b in per],
                  "verdict": "HELD" if held else "FAILED"}
    P()
    P(f"P-4  at p = 0.5 the EiG all-tied share is higher on indole+halogen than on indole-only molecules: "
      f"{pooled_h.mean():.3f} vs {pooled_n.mean():.3f}, difference {ci(t)} -> {'HELD' if held else 'FAILED'}")
    P(f"       higher in {seeds_hit} of 5 seeds: " + ", ".join(f"s{seed_of(u)} {a:.3f}/{b:.3f}" for u, a, b in per))
    return res


if __name__ == "__main__":
    what = sys.argv[1] if len(sys.argv) > 1 else "all"
    for name, fn in (("S1", S1), ("S2", S2), ("S3", S3), ("S4", S4)):
        if what in (name, name.lower(), "all"):
            write(name, fn())
