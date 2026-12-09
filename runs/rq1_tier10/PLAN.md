# RQ1 Tier 10: planted-shortcut test of the agreement diagnostic — plan

Written 2026-12-09, before any Tier 10 number was computed. Predictions P-1 to P-4 and the kill rule are as given in the
request; the rules below make them operational. They will not be changed. Any later change goes in a dated addendum at the end.

Rules: no paper .tex edits; no earlier result is overwritten (everything new goes to `runs/rq1_tier10/`); code is committed
before it runs; ada GPU 1 only.

## 0. What was measured before this plan (cost only, no result)

- SubgraphX on **CPU** is not usable here: one B-XAIC indole molecule with at most 40 atoms ran for over 12 minutes of wall
  time while using about 16 threads, and did not finish. On GPU, Tier 2's own timing log for the same unit shows 90–220 s per
  molecule at 20–47 atoms (767 s at 73 atoms). SubgraphX therefore runs on GPU 1, and it sets the size of the molecule set in S3.
- B-XAIC indole, seed 0: the test split holds 7,500 molecules, 2,760 of them indole-positive (non-empty mask), median 31 atoms,
  2,232 with at most 40 atoms. So the molecule sets below are available with room to spare.

No Tier 10 quantity (accuracy, halogen rate, reliance, GEA, Fid, agreement, tie share, AUROC) was computed before this plan.

## 1. S1: the five dataset variants and the models

**Base data.** B-XAIC (mproszewska/B-XAIC), task `indole`, as `src/data/bxaic.py` already loads it: 50,000 molecules, the
`indole` label, the `indole` atom mask as ground truth, atom one-hot over the 11 B-XAIC symbols (which include F, Cl, Br, I),
and the per-molecule `split_0` tag.

**Variants.** p ∈ {0, 0.25, 0.5, 0.75, 1.0}, written `p0, p25, p50, p75, p100`.

- **Which molecules get a halogen.** Only indole-positive molecules. One fixed order of the positive molecule indices is drawn
  once, with `default_rng([10000, crc32("t10|plant-order")])`; variant p plants in the **first round(p × n_pos)** of that order.
  The sets are therefore nested: p25 ⊂ p50 ⊂ p75 ⊂ p100.
- **What is planted.** Exactly one chlorine atom, single-bonded. Chlorine every time, so the shortcut is one feature.
- **Where.** Candidates are heavy atoms **outside** the indole mask with at least one hydrogen
  (`GetTotalNumHs() >= 1`). The candidates are shuffled with `default_rng([10000, crc32("t10|plant"), mol_idx])` and tried in
  that order: add Cl to an `RWMol`, add the single bond, then `SanitizeMol`. The first candidate that sanitises is used.
  - If no candidate outside the mask works, candidates **inside** the mask are tried the same way, and the molecule is counted
    as "planted inside the match".
  - If none works, the molecule stays unplanted and is counted as "planting failed".
  - A molecule whose **base** record does not sanitise is never planted and is counted as "base not sanitised".
- **Graph change.** One node (the Cl one-hot) and one undirected bond (two directed edges, bond-type code 0). Existing atom
  indices do not move, so the indole mask stays valid. Each molecule also carries `sc_mask`, true on the planted atom.
- **Unchanged:** the labels, the molecule set and its order, the indole mask, and the negatives. The planted halogen is never
  added to the ground-truth mask.

**Reported for S1 (descriptive, no prediction).**
- Per variant: how many molecules were planted, and the counts for "planted inside the match", "planting failed" and
  "base not sanitised"; the realised planted share of positives.
- The natural halogen rate (at least one F, Cl, Br or I atom) among indole-negative molecules and among indole-positive
  molecules before planting. These are fixed by the base data and are the same for every variant.
- Per unit: test accuracy and test AUROC.

**Models.** D-MPNN, 5 seeds per variant, 25 units named `t10_p{P}_s{S}`.
- Same training command and arguments as the existing B-XAIC units (`scripts/priority_sweep.sh`, P1):
  `--depth 3 --epochs 25 --batch-size 512 --hidden 256`, through `src/train/train.py` with `--save`, so the 70/15/15
  stratified split is drawn by `train_test_split(..., random_state=seed, stratify=y)`.
- The labels and the molecule order are identical across variants, so **seed s gives the same split in all five variants**.
  Only the features differ. The molecule sets below are therefore the same across variants within a seed.

## 2. Molecule sets (fixed, per seed, shared by all five variants)

One ordered list per seed: the indole-positive test molecules with at most 40 atoms (counted on the base graph, so the list does
not depend on p), shuffled by `default_rng([10000, crc32("t10|subset|s<seed>")])`.

- **A-set (20 molecules):** the first 20. All seven explainers run here. Its size is set by SubgraphX's GPU cost
  (25 units × 20 molecules ≈ 500 SubgraphX molecules ≈ 150–200 s each).
- **B-set (150 molecules):** the first 150, so the A-set is a subset. EiG and GNNShap, the reliance test and S4 run here.

## 3. S2: reliance (R1 and R2)

For each unit, on the B-set, through the same construction as `reliance_fidelity.run_part_a`:

- **Groups.** (a) the **indole group**: the atoms of `node_gt_mask`; (b) the **planted halogen**: the single planted atom
  (only in molecules that have one).
- **Hiding.** R1 = hard removal of the group (induced subgraph on the rest). R2 = the group's feature rows set to 0, bonds kept.
- **Value.** Per molecule, the drop in the logit margin of the full graph's predicted class, minus the mean drop over
  **20 random-node sets of the same size** (`unit_rng`, same rule as Part A). Reliance net of a size-matched null is what makes
  a 1-atom group comparable with a 9-atom group.
- **Per unit:** the mean over molecules, for each group and each rule.
- **Tests (the Tier 4 style):** per unit a paired Wilcoxon of group versus null with Holm over the 4 combinations
  (2 groups × 2 rules) inside that unit; per variant the hierarchical bootstrap CI over its 5 seeds (2,000 reps, seed 2026,
  95% percentile).
- At p = 0 no molecule has a planted halogen, so halogen reliance is reported as not defined.

## 4. S3: the agreement diagnostic

For each unit, on the A-set, seven explainers: **GNNExplainer, SX fixed, Saliency, IG, IxG, EiG, GNNShap**.
("GNN" in the request is GNNExplainer. PGExplainer is not part of this item.)

- **Settings are the ones the earlier tiers used**, so the numbers stay comparable: GNNExplainer 200 epochs, lr 0.01;
  SubgraphX `rollout=20, sample_num=30, node_frac=0.25, budget="score"`; Saliency / IG (50 steps, zero baseline) / IxG from
  Captum with the atom score = sum over features of |attribution|; EiG and GNNShap as the Tier 5 ports.
- **Explainer seeding:** `crc32("t10|<unit>|<method>|<mol>")` per molecule, as in Tier 5.
- **GEA side.** GEA under the Tier 2 final protocol (top 25%, k = max(1, floor(0.25 N)), 20 random orders within boundary ties)
  against the **indole mask**, minus the **random-node null** (20 uniform k-sets per molecule, drawn once per unit and shared by
  every method). Per method: the mean over the A-set.
- **Fid side.** `tier2_fid.run_fid` on the A-set: Fid+ and Fid− under R1, R2 and R3 (the R3 fill is the training-set per-feature
  mean from the checkpoint). Per method and rule: mean Fid+ minus mean Fid−. **Probability space is primary**; the logit space is
  reported next to it as a check.
- **Agreement.** For each unit and each rule: the Spearman correlation, over the seven methods, between the GEA-minus-null means
  and the Fid+-minus-Fid− means. **R2 is the primary rule**; R1 and R3 are reported.
- Also reported: a bootstrap CI of each unit's agreement, resampling the A-set molecules (2,000 reps, seed 2026), so the noise
  from 20 molecules is visible; and the seven per-method means themselves.

**Predictions.**
- **P-1.** The median over the 5 seeds of the agreement (R2, probability space) is **> 0.3 at p = 0** and **≤ 0 at p = 1**.
  HELD only if both hold.
- **P-2.** Agreement falls with p: the Spearman of p against agreement (R2) over all **25 units** is **< 0**, with its 95% CI
  **entirely below 0**. The CI resamples the 5 seeds with replacement, keeping each drawn seed's five p-values
  (2,000 reps, seed 2026, percentile).

**Kill rule (registered here, before any number):** if **P-1 and P-2 both fail**, the agreement diagnostic is dropped from the
paper.

## 5. S4: redundancy inside the variants

For each unit, on the B-set, split by whether the molecule has a **planted** halogen:

- the share of molecules whose **EiG** atom-score vector is all tied (|max − min| ≤ 1e-12), which is the failure Tier 9 found;
- the mean per-molecule **node AUROC against the indole mask** (all mask atoms as positives, all other atoms as negatives,
  ties count half) for **EiG** and for **GNNShap**;
- n per group, and the **natural** halogen rate in each group, since a molecule can carry a halogen of its own.

At p = 0 there are no planted-halogen molecules and at p = 1 there are (almost) no indole-only ones, so the split is reported as
not possible there; p25, p50 and p75 carry it.

**Prediction.**
- **P-4.** At **p = 0.5**, the EiG all-tied share is **higher** on indole+halogen molecules than on indole-only molecules.
  The verdict is on the point estimate, pooled over the variant's 5 seeds; the per-seed counts and a bootstrap CI over seeds are
  reported next to it.

## 6. What runs where

- **GPU 1 only:** training (25 units), SubgraphX, GNNShap, EiG, the Fid passes, the reliance passes.
- **CPU:** building the five variants, Saliency / IG / IxG, GNNExplainer, the GEA and null scoring, and all reports.
- Everything is resumable, written atomically, and sharded per unit.

## 7. Outputs

- `data/bxaic/t10/variant_p*.pt` (not in git; rebuildable) and `T1/variants.json` (the planting counts).
- `S1/` checkpoints and per-unit metrics, `S2/` reliance npz, `S3/{expl,gea,fid}/` per unit and method, `S4/` npz.
- `S1.txt` … `S4.txt` (+ `.json`), `FINAL_REPORT.md`, `DONE`.

## Addendum, 2026-12-09 (before any Tier 10 number)

- **SubgraphX's per-molecule seed string.** `tier2_explain.run_sx`, which this tier calls unchanged, composes the seed string
  as `"<tag>|<unit>|<mol>"`. With `tag = "t10|sx"` the string is `"t10|sx|<unit>|<mol>"`: the same fields as the registered
  `"t10|<unit>|<method>|<mol>"`, in a different order. Every other method uses the registered string.
- Nothing else changes. No Tier 10 number had been computed when this addendum was written (only the planting counts of S1
  and the training accuracies, which no prediction refers to).

## Addendum 2, 2026-12-09 (cost only; no Tier 10 result had been computed)

**GNNShap runs on the first 60 B-set molecules (the "C-set"), not all 150.** Measured on the first unit: 12.45 s per molecule,
eight times Tier 5's 1.57 s for the same explainer on B-XAIC indole D-MPNN. On the full B-set that is 25 x 150 x 12.45 s = 13 h
of GPU-serial work for one of seven explainers.

What this changes:
- **S3 and P-1, P-2 are untouched**: the agreement diagnostic uses the A-set (20 molecules), where GNNShap still runs.
- **P-4 is untouched**: it is the EiG all-tied share, and EiG still runs on the whole B-set (150).
- **S4's two AUROC columns** (EiG and GNNShap against the indole mask) are computed on the C-set, so the two methods are still
  compared on the same molecules. The tie-share columns stay on the B-set. Both n's are reported.
- **S2 reliance is untouched** (forward passes only, whole B-set).

No other change. The 12.45 s figure is a timing, not a result; no accuracy, reliance, GEA, Fid, agreement, tie share or AUROC
had been computed when this addendum was written.
