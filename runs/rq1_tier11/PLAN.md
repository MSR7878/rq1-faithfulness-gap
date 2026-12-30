# RQ1 Tier 11: the copy split on a threshold task, the connected null everywhere, fragmentation — plan

Written 2026-12-30, before any Tier 11 number was computed. Predictions P-1 to P-9 and the two kill rules below are
registered here and will not be changed. Any later change goes in a dated addendum at the end.

Rules: no paper .tex edits, and `paper_results_draft.tex` is not touched at all; no earlier result is overwritten
(everything new goes to `runs/rq1_tier11/`); code is committed before it runs; ada GPU 1 only (GPU 0 stays free); every
stage is resumable, sharded per unit, and written atomically (`.tmp` then `os.replace`, as `tier2_common.save_npz` does).

Prior numbers quoted below are from Tier 3, Tier 8, Tier 9 and Tier 10 and are already in the repo. **No Tier 11
quantity** (accuracy, node AUROC, tie share, R, null difference, fragment slope) had been computed when this was written.

---

## 0. What was measured before this plan

Dataset facts and costs only. Two of them decide the direction of a registered prediction, so they are written out.

**0.1 The `rings-count` label is a threshold, not an OR.** `src/data/bxaic.py` takes the label straight from the
`rings-count` column of B-XAIC's `data.csv` (line 127, `labels = df[task].tolist()`), so the binarisation is the
dataset's. Checked against RDKit on the first 4,000 SDF records, with the loader's own `SanitizeMol(catchErrors=True)`
path: the label is **1 if and only if the molecule has at least 5 rings** (`RingInfo.NumRings()`), with perfect
separation — all 2,384 records with ≤ 4 rings are labelled 0, all 1,616 with ≥ 5 are labelled 1. For reference
`rings-max` is "largest ring size ≥ 7" on the same records. Whole dataset: 15,062 of 50,000 positive.

*What follows for J1 (the reason this check comes first).* A count threshold is not an OR over copies. Hiding one ring
system of a 5-ring molecule takes the count to 4 and crosses the threshold, so each annotated group genuinely moves the
output; the WOMBAT mechanism (hide one copy, the output does not move, so no perturbation method can credit it) does not
apply. **The registered direction is therefore the non-failure**: occlusion and EiG should *not* collapse on 2+ group
molecules here. That is the discriminating test against "multi-group molecules are just harder", which GNNShap as a
control only partly rules out.

**0.2 `rings-count` test-split structure** (native `split_0`, 5,000 test molecules; the trained units below use
`train.py`'s own 70/15/15 split, so per-seed counts will differ and are reported in J1): 1,503 positives, **all** with a
non-empty mask; median 37 atoms (mean 49.9, p90 69, max 499); the mask covers a median **74%** of the atoms (median 27
atoms); mask components mean 2.74, with **18.2% one group, 81.8% two or more**, 46.8% three or more. Of the 960
positives with ≤ 40 atoms, 223 have one group and 737 have 2+. (Tier 9 T2 reported 73.5% multi-group over all
positives; the test positives are 81.8%.)

**0.3 What B-XAIC `X` carries.** `X` is in `BXAIC_TASKS` but not in `_EDGE_GT_TASKS`: it has a node mask and **no bond
annotation**. Its masks are single atoms — mean 1.00 mask atoms in the stored Part G arrays, median 1 atom in the test
positives (5% of the molecule), 1.78 components per molecule, 42.6% with 2+ components. So "2+ groups" on `X` means
several separate **one-atom** annotations, which is a different object from indole's 9-atom motif copies. `X` is
therefore an optional extension (§1.7), not part of the registered J1 claims.

**0.4 Mask sizes of the J2 families** (from the stored Part G arrays, `runs/rq1_revision/pass/G`, computed in Tier 3):
mean mask atoms and masks per molecule — B-XAIC indole 9.32 / 1.04, B-XAIC PAINS 9.35 / 1.04, MUTAG-GT 2.91 / 1.55,
Mutagenicity (all four architectures) 2.03 / 1.79, B-XAIC X 1.00 / 1.80, B-XAIC P 1.00 / 1.26. This matters for J2:
for a **one-atom** mask a size-matched connected null *is* the random-node null, so the Tier 10 rule is vacuous on X
and P and nearly so on a 2-atom mask.

**0.5 Costs carried over, not re-measured.** GNNShap **12.45 s per molecule** on B-XAIC at ≤ 40 atoms (Tier 10
addendum 2 — the figure this tier sizes from, not Tier 5's 1.57 s). SubgraphX on GPU **90–220 s per molecule** at 20–47
atoms, 767 s at 73 atoms (Tier 2's timing log). EiG about 6 minutes per 150-molecule unit under 8-way GPU contention
(Tier 10). Occlusion and IG are forward/backward passes of the order of the atom count and are not a cost factor.

**0.6 Where the comparators live.** `followups_phase2b.fid_units()` is the registry that covers all 50 Part G units
(including MUTAG-GT seeds 5–9 under `runs/rq1_followups/phase1/`); `runs/rq1_revision/pass/G/<unit>.npz` holds, per
molecule, `gt/node/conn × R1 × {fidp_prob, fidp_logit}` on the original models. J2 reproduces those cells with its own
draws as an implementation check, exactly as Tier 10 did for indole.

---

## 1. J1: the copy split on B-XAIC `rings-count` (GPU, the long job)

**Why.** The ranking flip rests on 6 groups, 4 of which explain the same Mutagenicity molecules, and indole and PAINS
have only ~150 multi-group molecules each (Tier 8: 142 and 150). `rings-count` is 81.8% multi-group on the test
positives and already carries node and bond annotations.

### 1.1 Models

D-MPNN, 5 seeds, units `t11_rc_s{0..4}`:

    python -m src.train.train --dataset bxaic_rings-count --save runs/rq1_tier11/J1/ckpt_t11_rc_s<S>.pt \
        --seed <S> --device cuda --depth 3 --epochs 25 --batch-size 512 --hidden 256

the same arguments as every other B-XAIC unit (`scripts/priority_sweep.sh`, `build_p1`) and the same `--save` path, so
the split is `train_test_split(..., random_state=seed, stratify=y)` 70/15/15 — 7,500 test molecules per seed. Reported
per seed: test accuracy and test AUROC.

**Model-quality rule (registered).** The B-XAIC bar used in Tier 4 M1 is 0.95 accuracy / 0.98 AUROC. Models below it
are **kept and flagged**, as Tier 4 did. If the mean test accuracy over the 5 seeds is **below 0.90**, every J1 verdict
is still reported but is marked "on models that miss the B-XAIC bar", because explanation quality on a model that has
not learned the task carries no information about explainers.

### 1.2 Molecule sets (per seed, fixed before any explainer runs)

Eligible: test-split molecules with label 1, a non-empty mask, and **at most 40 atoms** — the same cap as Tier 10, which
keeps SubgraphX and GNNShap affordable and keeps the comparison with the indole and PAINS numbers on like-sized
molecules. Eligible molecules are split into the two strata by the number of mask components (**1** vs **2+**) and each
stratum is shuffled on its own by `default_rng([11000, crc32("t11|subset|s<seed>|<stratum>")])`, `<stratum>` in
`one`, `multi`. Sets are the first so many of each shuffled stratum, so they are nested within a stratum:

| set | per seed | methods |
|---|---|---|
| **B-set** | 100 one-group + 100 multi-group | occlusion, EiG, IG |
| **C-set** | the first 50 of each (⊂ B-set) | GNNShap, and the three above are reported on it too |
| **A-set** | the first 10 of each (⊂ C-set) | SubgraphX, last and optional |

Balanced strata are deliberate: one-group molecules are only 18% of eligible, and the claim is a per-stratum mean, so
each stratum is estimated on its own molecules. §0.2 gives 223 one-group molecules at ≤ 40 atoms in a 5,000-molecule
test split, so 100 per seed is available with room; the realised eligible counts are reported per seed, and if a seed
has fewer than 100 in a stratum the whole stratum is taken and the count reported.

Sizing arithmetic: GNNShap 5 × 100 × 12.45 s ≈ **1.7 h** GPU-serial (the whole B-set would be 3.5 h, and this is one of
four methods); SubgraphX 5 × 20 × ~200 s ≈ **5.6 h**, which is why it is last.

### 1.3 Methods

Atom scores per molecule, written one shard file per unit and method, resumable per molecule, as `tier10.expl` does.

- **occlusion** (new here for a trained model; the WOMBAT analogue is `tier8_wombat.OcclusionWB`): score of atom *i* =
  drop in the **logit margin** of the full graph's predicted class when row *i* of `x` is set to 0 and the bonds are
  kept (`rf.zero_nodes`, one graph per atom, `N + 1` graphs per molecule). Feature zeroing, not deletion, so the score
  is defined for every atom and matches Tier 9's peel readout.
- **EiG** and **GNNShap**: the Tier 5 ports, `src/explain/t5_explainers.py`, unchanged.
- **IG**: Captum, 50 steps, zero baseline, atom score = sum over features of |attribution| — the Tier 2 setting, via
  `tier2_explain.run_grad` (which also writes Saliency and IxG; they are stored but not part of the predictions).
- **SubgraphX** (`sx_fixed`): `tier2_explain.run_sx(..., rollout=20, sample=30, budget="score", tag="t11|sx")`,
  `node_frac` 0.25. `run_sx` composes the per-molecule seed string as `"<tag>|<unit>|<mol>"`, i.e. `"t11|sx|<unit>|<mol>"`.
- Every other method is seeded per molecule with `crc32("t11|<unit>|<method>|<mol>")`, as in Tier 5 and Tier 10.

### 1.4 Statistics (the Tier 9 T1 protocol, carried over so the numbers are comparable)

- **Node AUROC per molecule** against the mask, `roc_auc_score` with ties counting half (`tier9.auroc`):
  **merged** (all mask atoms positive, all other atoms negative) and **per-copy** (one component positive, the non-mask
  atoms negative) with **min over copies** reported. On one-group molecules min-copy equals merged by construction.
- **Strata**: 1 group vs 2+ groups, exactly the split used for the molecule sets.
- **Bootstrap**: hierarchical — resample the 5 seeds with replacement, then molecules within seed and stratum; 2,000
  reps, seed 2026, 95% percentile (Tier 9's `RA.hboot` settings).
- **DiD** (P-4) is Tier 9's statistic unchanged: `[EiG − GNNShap](1 group) − [EiG − GNNShap](2+ groups)`, computed
  within **3 atom-count bins** whose edges are the 1/3 and 2/3 quantiles of the 2+ molecules, weighted by the 2+ counts,
  on the **C-set** so both methods are on identical molecules.
- **EiG all-tied share**: molecules whose EiG atom-score vector has |max − min| ≤ 1e-12, per stratum (Tier 9's test).
- **Redundancy index R** (Tier 8 T4, unchanged): hide one mask component with `rf.zero_nodes` and hide all of them;
  R = mean(Δ margin, one group) / mean(Δ margin, all groups) over the **multi-group B-set molecules with Δall ≥ 1**,
  with Tier 8's bootstrap ratio CI; reported for "all 2+" and for "exactly 2 groups". Tier 8's reading rule: R ≤ 0.2 is
  "any copy", around 0.33–0.40 is "count-like". Comparators: indole D-MPNN 0.10 [0.05, 0.14] (0.11 on exactly 2),
  PAINS D-MPNN 0.38 (0.40), Mutagenicity 0.26–0.31 (0.33–0.40).

### 1.5 Predictions (direction fixed by §0.1: the label is a count threshold, so the non-failure is registered)

- **P-1.** On **2+ group** molecules, the mean merged node AUROC is **≥ 0.70** for **occlusion** and for **EiG**, each
  with its 95% CI entirely above 0.5. HELD only if both methods clear it.
- **P-2.** On **2+ group** molecules, the mean **min-copy** AUROC is **≥ 0.60** for occlusion and for EiG, each with its
  CI above 0.5. (This is the statistic that collapsed on WOMBAT: Tier 9's peel gave exactly 0.500 on separate copies
  under r2, and P-4 there failed 0/11.)
- **P-3.** The **EiG all-tied share** on 2+ group molecules is **≤ 0.05**. (Tier 9 found 6% on indole to 24% on
  Mutagenicity GIN on 2+ group molecules, against ≈ 0 on one-group molecules, with GNNShap ≈ 0 everywhere.)
- **P-4.** The Tier 9 indole DiD does **not** reproduce on this threshold task: DiD ≤ 0, i.e. its 95% CI **includes or
  lies below 0**. (Tier 9, indole D-MPNN: +0.045 [+0.021, +0.074], CI above 0 in 5 of 6 groups.)

**Kill rule J1 (registered here, before any number).** If **P-1 or P-2 fails** — occlusion or EiG collapses on 2+ group
molecules even though the label is a count threshold — then the **OR/redundancy explanation of the copy split is
dropped**: the Tier 9 result is reported as "multi-group molecules are harder for perturbation and path methods",
without a mechanism, and any sentence attributing it to OR-like readout is removed from the paper's claims.

Descriptive alongside, no prediction: R and its reading for these models; the one-group stratum for all methods; the
full ranking of the four (five with SubgraphX) methods by mean AUROC within each stratum, with bootstrap CIs on the
pairwise differences, as `tier9_ranking.py` does, and a flag where the top method changes between strata.

**SubgraphX does not gate anything.** It runs after everything else is finished and only supports the single
"ranks last on 2+ molecules" line. If it does not finish, J1 reports the other four methods and says SubgraphX was
not run.

### 1.6 What is not claimed

The mask covers a median 74% of the atoms (§0.2), so merged node AUROC here has few negatives per molecule and its
absolute level is not comparable with indole's; the registered bars are deliberately about collapse (0.5), not about
matching another task's level. The ≤ 40-atom cap keeps 64% of the test positives and drops the largest fused systems.

### 1.7 Optional extension: B-XAIC `X`

Only if J1 finishes with GPU time to spare, and reported as exploratory with no registered prediction: the same
pipeline on `X` (units `t11_x_s{0..4}`), whose annotation is single atoms (§0.3). What it can show is whether the
1-vs-2+ gap appears when the "copies" are one atom each; what it cannot show is anything about motif copies, and its
bond annotation does not exist.

---

## 2. J2: the connected null on the remaining R1 claims (reanalysis only)

**Why.** Tier 10 ends with the rule "report the random-connected null beside the random-node one for any R1 claim", but
the rule has only been applied to B-XAIC indole, 5 seeds, Fid+. Every other R1 number in the paper is single-null.

**How.** The null machinery of `src/analysis/tier10_r1_reconcile.py` is reused, not copied: J2 imports it, rebinds its
output directory to `runs/rq1_tier11/J2` and its spec source to `followups_phase2b.fid_units()` (needed for MUTAG-GT
seeds 5–9), and calls `unit_run` and `frag` unchanged. The only change to the Tier 10 module is a behaviour-preserving
indirection for those two module-level names; Tier 10's own outputs are not rewritten, and re-running a Tier 10 unit
through it still reproduces `runs/rq1_tier10/R1_reconcile/`.

**Units** (stored checkpoints, stored data, forward passes only — no training, no new explanations):
B-XAIC PAINS s0–s4; Mutagenicity D-MPNN / GIN / GINE / GCN s0–s4 (20 units); MUTAG-GT s0–s9; and, as a descriptive
extra because they are nearly free, B-XAIC X and P s0–s4. Molecules: every test molecule with a non-empty mask, which
is the set Part G used.

**Reported per family**, mean over molecules then over seeds, with the per-seed values and the per-seed sign counts:
mask minus random-node and mask minus random-connected, under **R1** (hard removal), in **probability** and in **margin**
space; the absolute Fid+ levels of mask, node null and conn null; the number of **masks per molecule** and the number of
**connected components per mask** (the connected-null argument only applies where a mask is connected); the fragment
counts left behind by the mask, a node draw and a conn draw (`frag`); and the same four cells recomputed from the stored
Part G arrays as an implementation check, as in Tier 10 §4.

**Predictions.**
- **P-5 (reproduction check).** Mask minus **random-connected** under R1 in probability space is **positive in 5 of 5
  seeds** for PAINS and for all four Mutagenicity models, and **negative in 10 of 10** seeds for MUTAG-GT — the known
  Tier 3 exception (T1 repeat, R1 conn: 8 groups 5/5 better, MUTAG-GT −0.239, 0/10 better). HELD only if all six
  families match their registered direction.
- **P-6 (the generalisation).** The connected null is the **easier** null in every family and both spaces: the
  difference (mask − conn) − (mask − node), equivalently (node null − conn null), is **> 0** in all of PAINS,
  the four Mutagenicity models and MUTAG-GT, in probability and in margin space.
- **P-7 (the mechanism, falsifiable).** That gap scales with mask size: it is **larger for PAINS** (mean mask 9.35
  atoms) than for **any** family whose mean mask is under 4 atoms (MUTAG-GT 2.91, Mutagenicity 2.03), in margin space.
  On X and P (one-atom masks) the two nulls coincide by construction, so they are reported and excluded from P-7.

**Consequence if P-6 fails** (registered, not a kill rule): the Tier 10 rule "report both nulls" stands, but its
explanation is reported as indole-specific rather than general, and the paper says so.

---

## 3. J3: isolate fragmentation (reanalysis only)

**Why.** `R1_reconcile.md` shows that hard removal leaves 2.21 components for the indole mask, 2.56 for a connected
null and 5.31 for a scattered one, and says that fragmentation *specifically* is what costs the margin is "consistent
with the levels above but was not tested separately". This tests it separately.

**Design: vary fragmentation at fixed set size.** Units are the ten of `R1_reconcile` (`t10_p0_s{0..4}` on its B-set,
`bxaic_indole_s{0..4}` on their ground-truth test molecules), so the numbers sit next to the ones they explain. For each
molecule let *k* = the number of atoms in the merged mask. Every drawn set has exactly *k* atoms; what varies is how
scattered it is:

- **The dial.** For *s* = 1, 2, 3, 4, 6, 8, *k* (values above *k* dropped, duplicates removed): pick *s* distinct seed
  atoms uniformly, then grow by repeatedly adding a uniformly chosen atom from the union of the seeds' frontiers until
  the set has *k* atoms; if the frontier empties, add a uniformly chosen unused atom (the fallback
  `connectivity_baseline.random_connected_subset` already uses). *s* = 1 is the connected null; *s* = *k* is a scattered
  null; the values between are the dial. **10 draws per *s***, with `default_rng([11000, crc32("t11|frag|<unit>"), s])`.
- **Reference rows**, scored the same way: the mask itself, 20 plain random-node sets and 20 plain random-connected
  sets of size *k*.
- **Recorded per drawn set:** size (always *k*), the **fragment count** left after hard removal (`n_components` of the
  remaining graph, the Tier 10 function), the **mask overlap** |S ∩ mask|, and the cost — the drop in the logit margin
  of the full graph's predicted class, and the probability drop next to it.

**The test.** Within each molecule (so set size is held fixed by construction, and the molecule's own margin is held
fixed too), regress the margin cost on the fragment count by OLS. Two fits, both registered:

1. **unadjusted**: cost ~ fragments;
2. **adjusted**: cost ~ fragments + mask overlap — a scattered set is more likely to cover mask atoms, and that is the
   confound that could produce the whole effect.

Per-molecule slopes are averaged over molecules, with a hierarchical bootstrap (resample seeds, then molecules within
seed; 2,000 reps, seed 2026, 95% percentile). Reported alongside: the per-molecule Spearman of cost against fragments,
the pooled within-molecule (fixed-effects) slope, the mean cost per fragment-count bin, and how much of the fragment
range the dial actually covers.

**Predictions.**
- **P-8.** With set size fixed, margin cost rises with the fragment count: the mean within-molecule slope (fit 1) is
  **> 0** with its 95% CI entirely above 0, in both families.
- **P-9.** The effect is not the overlap confound: the **adjusted** fragment slope (fit 2) stays **> 0** with its CI
  entirely above 0 in both families.

**Kill rule J3 (registered here, before any number; as requested).** If **margin cost does not track fragment count once
size is held fixed** — P-8 fails — the **fragmentation explanation is dropped**, and the existing caveat in
`R1_reconcile.md` ("consistent with the levels above but was not tested separately") stands as the final word, with no
mechanism claimed anywhere in the paper.

---

## 4. What runs where

- **GPU 1 only:** J1 training (5 units), occlusion, EiG, GNNShap, IG, SubgraphX; J2's and J3's forward passes.
- **CPU:** the molecule sets, the AUROC / ranking / R scoring, and every report.
- **Order:** J1 starts first under `tmux` (training → occlusion/EiG/IG → GNNShap → reports → SubgraphX last). J2 and
  J3 are forward passes only and run alongside it; both are small enough to share GPU 1 with J1's queue, with worker
  thread counts capped (`OMP_NUM_THREADS=2`, the Tier 10 lesson: 18 default-threaded workers put ada's load average at
  300 and left the GPU at 3%).
- Every stage skips finished work, shards per unit, and writes atomically.

## 5. Outputs

- `runs/rq1_tier11/J1/`: `ckpt_t11_rc_s<S>.pt`, `sets/s<S>.json`, `expl/<method>/<unit>/shard_*.pt`,
  `auroc/<unit>.npz`, `R/<unit>.npz`.
- `runs/rq1_tier11/J2/`: `<unit>.npz`, `frag_<unit>.npz`.
- `runs/rq1_tier11/J3/`: `<unit>.npz`.
- `J1.txt` / `J2.txt` / `J3.txt` (+ `.json`), `FINAL_REPORT.md` with every verdict including the failures, and `DONE`.
- Code: `src/analysis/tier11.py` (J1), `src/analysis/tier11_nulls.py` (J2), `src/analysis/tier11_frag.py` (J3),
  `src/analysis/tier11_report.py`, `scripts/tier11_run.sh`; a `t11_` branch in `tier2_common.dataset_of` mapping
  `t11_rc_s<S>` to `bxaic_rings-count` and `t11_x_s<S>` to `bxaic_X`.
