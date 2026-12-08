"""
RQ1 Tier 7 (runs/rq1_tier7/PLAN.md). Forward passes only; no explainer runs.

  partA --unit U       Part A (reliance gap arrays) for an N1 unit without a stored file, through the unchanged
                       reliance_fidelity.run_part_a with a loader on the Tier 5 unit spec   -> runs/rq1_tier7/T1/partA/<unit>.npz
  check                recompute bxaic_indole_s0 and mutag_graphxai_s0 with that loader and compare with the stored files
                                                                                            -> runs/rq1_tier7/T1/partA_check.json
  ixg --unit U         IxG Fid on the unit's 100-molecule subset (same run_fid call as N1)  -> runs/rq1_tier7/T1/fid_ixg/<unit>.npz
  t2 --unit U          full-reset model: Fid R1-R3 (run_fid, + random-node) for every method with a reset explanation on the
                       100-molecule subset (SAME on its slice), and the bounded rule F       -> runs/rq1_tier7/T2/{fid,F}/<unit>...

    python -m src.analysis.tier7 partA|check|ixg|t2 [--unit U]
    python -m src.analysis.tier7 jobs     (job list for scripts/tier7_run.sh)
"""
from __future__ import annotations

import argparse
import json
import os
import zlib

import numpy as np
import torch

from . import reliance_fidelity as rf
from . import tier2_common as C
from . import tier5_common as T5
from .revision_pass import KEYS
from .tier2_fid import run_fid
from .tier3_F import Pool, collect, idx_of, pair_F
from .tier5_N1 import fill_json, new_rows
from .ties_random import boundary_tie, tie_order, topk_mask

T7 = "runs/rq1_tier7"
DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")
N1_GROUPS = ["bxaic_indole", "bxaic_indole_gin", "bxaic_indole_gine", "bxaic_indole_gcn", "bxaic_PAINS", "bxaic_PAINS_gin", "bxaic_PAINS_gine",
             "bxaic_PAINS_gcn", "mutagenicity_dmpnn", "mutagenicity_gin", "mutagenicity_gine", "mutagenicity_gcn", "mutag_graphxai"]
TEN = ("bxaic_indole", "bxaic_PAINS", "mutagenicity_dmpnn", "mutag_graphxai")


def n1_units():
    return [f"{g}_s{s}" for g in N1_GROUPS for s in range(10 if g in TEN else 5)]


def group_of(unit):
    return unit.rsplit("_s", 1)[0]


def stored_partA(unit):
    for d in ("runs/rq1_reliance_fidelity/partA", "runs/rq1_followups/phase1/partA"):
        if os.path.exists(f"{d}/{unit}.npz"):
            return f"{d}/{unit}.npz"
    return None


# ------------------------------------------------------------------------------------------------ Part A
def _load_unit_t5(name, spec, device):
    model, ck = rf.load_model(spec["ckpt"], device); blob = C.torch_load(spec["cache"]); dl, meta = C.load_data(C.dataset_of(name))
    return model, ck, blob, None, dl, meta


def part_a(unit, out):
    rf.load_unit = _load_unit_t5                     # same run_part_a code and rng streams; only the loader reads the Tier 5 spec
    R, _ = rf.run_part_a(unit, T5.spec(unit), DEV)
    C.save_npz(out, unit=unit, **R); print(f"{unit}: Part A on {int(np.sum(~np.isnan(R['delta_gt_R2'])))} molecules", flush=True)


def check():
    res, rel = {}, {}
    for u in ("bxaic_indole_s0", "mutag_graphxai_s0"):
        out = f"{T7}/T1/partA_check/{u}.npz"; part_a(u, out); a, b = np.load(out), np.load(stored_partA(u)); r = {}
        data = [k for k in b.files if k in a.files and k != "unit"]
        for k in data:
            x, y = np.asarray(a[k], float), np.asarray(b[k], float)
            r[k] = bool(x.shape == y.shape and np.array_equal(x, y, equal_nan=True))
            ok_ = ~np.isnan(y)
            rel.setdefault(u, {})[k] = float(np.max(np.abs(x[ok_] - y[ok_]) / np.maximum(1e-9, np.abs(y[ok_])))) if x.shape == y.shape and ok_.any() else None
        res[u] = {"identical": all(r.values()) and len(data) > 5, "keys": r, "only_stored": [k for k in b.files if k not in a.files],
                  "only_new": [k for k in a.files if k not in b.files], "stored_ckpt": str(b["ckpt"]) if "ckpt" in b.files else None,
                  "spec_ckpt": T5.spec(u)["ckpt"], "max_rel_diff": rel.get(u, {})}
    json.dump(res, open(f"{T7}/T1/partA_check.json", "w"), indent=1)
    ok = all(v["identical"] for v in res.values())       # bitwise; reported, not a stop (PLAN addendum 2026-12-08)
    worst = max(x for v in res.values() for x in v["max_rel_diff"].values() if x is not None)
    print(f"Part A check: {'IDENTICAL' if ok else 'NOT BITWISE IDENTICAL'}; largest relative difference {worst:.2e}", flush=True)


# ------------------------------------------------------------------------------------------------ IxG Fid (T1)
def ixg(unit):
    dkey = C.dataset_of(unit); base = T5.level_mols(unit, "L1"); old = T5.old_scores(unit)
    ref = np.load(f"{T5.T5}/N1/fid/{unit}.npz")["mol_idx"]
    if [int(m) for m in ref] != [int(m) for m in base]:
        raise RuntimeError(f"{unit}: molecule order differs from the N1 Fid file")
    run_fid(unit, T5.spec(unit)["ckpt"], fill_json(unit), dkey, {"ixg": old["ixg"]}, base, f"{T7}/T1/fid_ixg/{unit}.npz")


# ------------------------------------------------------------------------------------------------ T2 (reset models)
T2R = [f"{g}_s{s}" for g in ("mutagenicity_dmpnn", "bxaic_indole") for s in range(5)]
T6R = [f"{g}_s{s}" for g in ("bxaic_PAINS", "bxaic_indole_gcn", "bxaic_PAINS_gcn", "mutagenicity_gcn") for s in range(5)]


def reset_ckpt(unit):
    return f"{C.T2}/R/ckpt/{unit}_full.pt" if unit in T2R else f"runs/rq1_tier6/T3/ckpt/{unit}_full.pt"


def reset_scores(unit):
    """method -> {mol: atom scores} on the full-reset model, from the existing runs."""
    if unit in T2R:
        from .tier2_R import rand_scores
        rs = rand_scores(unit, "full")
        S = {"gnnexplainer": rs["gnnexplainer"], "pgexplainer": rs["pgexplainer"], "sx_fixed": rs["subgraphx"], "sal": rs["sal"], "ig": rs["ig"],
             "ixg": C.npz_scores(f"{C.T2}/R/grad/full/{unit}.npz", "ixg")}
        for w in ("eig", "gnnshap", "gstarx", "same"):
            d = f"{T5.T5}/N2/expl/{w}/full/{unit}"
            if os.path.isdir(d):
                S[w] = {m: np.asarray(v["node"], float) for m, v in new_rows(unit, w, d).items()}
        return S
    from .tier6_score import rows_in
    g = f"runs/rq1_tier6/T3/grad/{unit}.npz"
    S = {w: C.npz_scores(g, w) for w in ("sal", "ig", "ixg")}
    for w in ("eig", "gnnshap"):
        S[w] = {m: np.asarray(v["node"], float) for m, v in rows_in(f"runs/rq1_tier6/T3/expl/{w}/{unit}").items()}
    return S


def t2(unit):
    dkey = C.dataset_of(unit); ck = reset_ckpt(unit); fj = fill_json(unit); S = reset_scores(unit)
    sub = [int(m) for m in T5.level_mols(unit, "L1")]; sl = [int(m) for m in T5.level_mols(unit, "L4")]
    info = {"unit": unit, "ckpt": ck, "fill_json": fj, "methods": sorted(S), "n_subset": len(sub), "n_slice": len(sl)}
    if unit in T2R:                                                     # R3 fill check against the Tier 2 R reset out.json
        a = json.load(open(fj))["fills"]["R3"]["mean"]; b = json.load(open(f"{C.T2}/R/gp/full/{unit}_out.json"))["fills"]["R3"]["mean"]
        info["fill_equal_tier2R"] = bool(np.allclose(a, b, rtol=0, atol=0))
        if not info["fill_equal_tier2R"]:
            raise RuntimeError(f"{unit}: R3 fill differs from the Tier 2 R reset out.json")
    main = {w: s for w, s in S.items() if w != "same"}
    for w, s in main.items():
        miss = [m for m in sub if m not in s]
        if miss:
            raise RuntimeError(f"{unit} {w}: {len(miss)} subset molecules missing")
    run_fid(f"{unit}|full", ck, fj, dkey, main, sub, f"{T7}/T2/fid/{unit}.npz", with_randnode=True)
    if "same" in S:
        miss = [m for m in sl if m not in S["same"]]
        if miss:
            raise RuntimeError(f"{unit} same: {len(miss)} slice molecules missing")
        run_fid(f"{unit}|full|same", ck, fj, dkey, {"same": S["same"]}, sl, f"{T7}/T2/fid/{unit}__same.npz")
    f_rule(unit, ck, dkey, S, sub, sl)
    json.dump(info, open(f"{T7}/T2/info/{unit}.json", "w"), indent=1); print(f"{unit}: T2 done ({sorted(S)})", flush=True)


def f_rule(unit, ck, dkey, S, sub, sl):
    """Bounded rule F (Tier 3 pair_F) on the reset model itself; method top-k sets and 20 random-node k-sets."""
    model, _ = rf.load_model(ck, DEV); dl, _ = C.load_data(dkey); A = {"mol_idx": [], "n": [], "pred": [], "cut_fidp": [], "cut_fidm": []}
    for mi in sub:
        G = rf.to_cpu_data(dl[mi]); n = G.num_nodes; k = C.kbudget(n); cap = max(1, n // 2)
        rng = np.random.default_rng([87000, zlib.crc32(unit.encode()), mi]); P = Pool(G); plan = {}
        for w in S:
            if w == "same" and mi not in sl:
                continue
            imp = np.asarray(S[w][mi], dtype=np.float64)
            sets = [idx_of(topk_mask(tie_order(imp, rng), k)) for _ in range(C.N_DRAWS)] if boundary_tie(imp, k) else [idx_of(topk_mask(imp, k))]
            plan[w] = [pair_F(P, sets[i % len(sets)], n, rng) for i in range(C.N_DRAWS)]
        plan["randnode"] = [pair_F(P, rng.choice(n, size=k, replace=False).tolist(), n, rng) for _ in range(C.N_DRAWS)]
        lg = rf.logits_of(model, P.graphs, DEV); c = int(lg[0].argmax())
        A["mol_idx"].append(mi); A["n"].append(n); A["pred"].append(c); A["cut_fidp"].append(int(k > cap)); A["cut_fidm"].append(int(n - k > cap))
        for w in list(S) + ["randnode"]:
            if w in plan:
                collect(A, f"{w}_F", lg, c, plan[w])
            else:
                for kk in KEYS:
                    A.setdefault(f"{w}_F_{kk}", []).append(np.nan)
    C.save_npz(f"{T7}/T2/F/{unit}.npz", unit=unit, **{k: np.array(v) for k, v in A.items()})


if __name__ == "__main__":
    a = argparse.ArgumentParser(); a.add_argument("cmd", choices=["partA", "check", "ixg", "t2", "jobs"]); a.add_argument("--unit"); a = a.parse_args()
    for d in ("T1/partA", "T1/partA_check", "T1/fid_ixg", "T2/fid", "T2/F", "T2/info"):
        os.makedirs(f"{T7}/{d}", exist_ok=True)
    if a.cmd == "jobs":                               # one line per job: "<cmd> <unit>"
        print("\n".join([f"partA {u}" for u in n1_units() if stored_partA(u) is None] + [f"ixg {u}" for u in n1_units()] + [f"t2 {u}" for u in T2R + T6R]))
    elif a.cmd == "partA":
        part_a(a.unit, f"{T7}/T1/partA/{a.unit}.npz")
    elif a.cmd == "check":
        check()
    elif a.cmd == "ixg":
        ixg(a.unit)
    else:
        t2(a.unit)
