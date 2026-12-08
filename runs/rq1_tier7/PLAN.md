# RQ1 Tier 7 (small). Plan

Written 2026-12-08, BEFORE any Tier-7 number is computed. Looked up only which files exist, their keys and molecule sets, and
earlier definitions. No Tier-7 tau, gap, rho or Fid value has been computed or looked at.

Rules:
- Output goes to runs/rq1_tier7/ only. Earlier tiers' files are read only. No paper .tex file is edited.
- Code is committed before it runs. Push after each item and at the end.
- GPU 1 only (CUDA_VISIBLE_DEVICES=1).
- No new explainer runs: everything below is forward passes of existing models on existing explanations.

## Final protocol (as in Tiers 5-6)

- **Top-25%:** k = max(1, floor(0.25 N)), random tie-breaking (20 orders).
- **Fid:** src/analysis/tier2_fid.run_fid (Part-E protocol; R1 = delete, R2 = zero features, R3 = the unit's mean-feature fill).
  Probability and logit space. Target = the model's predicted class on the clean graph.
- **Main number:** hierarchical bootstrap (seeds, then molecules; 2,000 reps; seed 2026; 95% percentile CI).
- **Support:** per-seed paired Wilcoxon + Holm counts (better / worse / n.s.).

## Prediction (fixed now; not changed later; failure reported as failure)

**P-T1** (given in the request): "rho > 0.4 at group level."

Operational version:
- Spearman rho between the group mean of Kendall tau (Fid+ ranking vs GEA ranking, primary set below) and the group mean of the
  reliance gap (primary normalisation below), over the 13 groups.
- Fid+ in probability space.
- **Held if the point estimate of rho is > 0.4 under each of R1, R2 and R3** (all three needed; R2 is also shown on its own
  because the gap uses R2).
- Bootstrap and permutation intervals are reported but are not part of the decision.

T2 is exploratory (no prediction was given).

## T1. Does the Fid+ ranking agree with the GEA ranking where the model relies on the ground truth?

**Units and groups.** The 85 Tier 5 N1 units in 13 groups (dataset x architecture):
- B-XAIC indole and PAINS: D-MPNN seeds 0-9; GIN, GINE and GCN seeds 0-4.
- Mutagenicity: D-MPNN seeds 0-9; GIN, GINE and GCN seeds 0-4.
- MUTAG-GT D-MPNN: seeds 0-9.

The M1 models that miss the accuracy bar (runs/rq1_tier4/M1.json) stay in and are flagged.

**Molecules.** The unit's 100-molecule subset: the molecules of runs/rq1_tier5/N1/fid/<unit>.npz.

**Methods (primary set).** Every method with both a Fid file and a GEA value on those molecules:
- GNNExplainer, PGExplainer (logit-ranked), SX fixed, Saliency, IG, IxG, EiG and GNNShap;
- GStarX where it exists (seeds 0-4).
- IxG has no N1 Fid file, so it is computed now with the same run_fid call, fill and molecules
  (runs/rq1_tier7/T1/fid_ixg/<unit>.npz).

**Tau.**
- Rank the methods by mean Fid+ over the molecules and by mean GEA (top-k, N1 gea arrays restricted to the same molecules).
- Tau = Kendall tau-b between the two rankings, one tau per unit, rule (R1, R2, R3) and space.
- Secondary taus:
  - logit space;
  - a fixed 8-method set (GStarX left out), so every unit ranks the same methods;
  - SAME included: all methods, SAME among them, restricted to SAME's 25-molecule slice (seeds 0-4; SAME's Fid from the N1
    __same file; the others' per-molecule Fid and GEA cut to the slice).

**Reliance gap.**
- Part A arrays (runs/rq1_reliance_fidelity/partA; MUTAG-GT seeds 5-9 in runs/rq1_followups/phase1/partA):
  - delta_gt_R2 = m(G) - m(G with the GT atoms zero-filled);
  - null_conn_R2 = the same for 20 random-connected sets of the GT size;
  - m_full = m(G), the logit margin of the predicted class.
  - Molecules: the unit's GT test molecules.
- Primary: gap = mean(delta_gt_R2 - null_conn_R2) / mean(|m_full|) over the unit's molecules (ratio of means; a per-molecule
  ratio explodes when m_full is near 0, and no earlier tier defined this normalisation).
- Secondary: median over molecules of (delta_gt_R2 - null_conn_R2) / |m_full|.
- 45 N1 units have no Part A file: indole, PAINS and Mutagenicity D-MPNN seeds 5-9, and B-XAIC GIN / GINE / GCN.
  - They are computed now with the unchanged Part A code (src/analysis/reliance_fidelity.run_part_a, same rng streams) through a
    loader that reads the Tier 5 unit spec (runs/rq1_tier7/T1/partA/<unit>.npz).
  - Check before running them: recompute bxaic_indole_s0 and mutag_graphxai_s0 and require identical arrays to the stored files.

**Correlation.**
- Unit level: Spearman rho over the 85 units. Seeds of one group are not independent, so this is descriptive.
- Group level: tau and gap averaged over the group's seeds, then Spearman rho over the 13 groups.
  - 95% CI by resampling groups (2,000 reps, seed 2026) and a permutation p-value (10,000 permutations); both shown, not part of
    the decision.
  - Also shown: the group-level rho without MUTAG-GT (12 groups), because with 13 points one outlying group can set rho.
- All rho values shown for R1, R2, R3 x probability, logit x primary / fixed-8 / SAME-slice taus x primary / secondary gap.
  The decision uses only the cells named under P-T1.

## T2. Metric sanity check on full-reset models (extends Tier 3 item X, the randomised-model part)

**Reset models (full reset, read only).**
- Tier 2 R: Mutagenicity D-MPNN and B-XAIC indole D-MPNN, seeds 0-4 (runs/rq1_tier2/R/ckpt/<unit>_full.pt).
- Tier 6 T3: B-XAIC PAINS D-MPNN, indole GCN, PAINS GCN and Mutagenicity GCN, seeds 0-4 (on ada only:
  runs/rq1_tier6/T3/ckpt/<unit>_full.pt).

**Explanations on the reset models (existing runs).**
- Tier 2 R models: GNNExplainer, PGExplainer (logit), SX fixed, Saliency, IG, IxG (Tier 2 R), and EiG, GNNShap, GStarX, SAME
  (Tier 5 N2).
- Tier 6 T3 models: EiG, GNNShap, Saliency, IG, IxG.
- Cells with no reset explanation (GNNExplainer, PG, SX fixed, GStarX, SAME on the four Tier 6 T3 groups) are listed as missing,
  not run.

**Molecules.** The unit's 100-molecule subset for every method; SAME on its 25-molecule slice. Random-node (20 random rankings) is
on the same molecules as the method.

**Rules.**
- R1, R2, R3: run_fid on the reset model. The R3 fill = the trained unit's fill (a data statistic). It is checked to equal the
  Tier 2 R reset out.json fill where that exists.
- F: the bounded hiding rule of Tier 3 item F (pair_F: cap = max(1, floor(N/2)), 20 draws, zero fill), applied **to the reset
  model itself**.
  - Tier 3 F used a fine-tuned copy. Fine-tuning a reset model would train it, so it would no longer be a reset model.
  - So "F" here means the bounded hiding operation only.
  - As in Tier 3, F's Fid- is not comparable with R2's Fid- (F hides at most half the atoms).
  - Random-node for F: 20 random k-sets per molecule.

**Number.**
- Fid+ and Fid- of the method's top-25% minus random-node, hierarchical bootstrap CI over the 5 seeds.
- Per (explainer, dataset group, rule, metric, space).
- Holm per seed and (unit, method, space): 4 rules x 2 metrics = 8.

**Reported.**
- Which (metric, rule) pairs are NOT at random on reset models: the CI excludes 0. A summary table counts, per (metric, rule,
  space), the explainer-dataset cells above, below and including 0.
- Next to each difference: the random-node Fid itself, the reset model's test accuracy and its share of predicted positives.
  Several reset models predict one class for almost every molecule. If a model barely reacts to any hiding, method and random are
  both near 0, and "at random" then means "no power", not "sound metric".
- Integrity check: GNNExplainer on the Tier 2 R models, R1-R3, is compared per molecule with Tier 3 X (runs/rq1_tier3/X/fid/R)
  on the molecules where the ranking has no tie. They should be identical.

## Output

runs/rq1_tier7/T1/, T2/, T1.txt, T2.txt (+ .json), FINAL_REPORT.md, DONE.

## Addendum, 2026-12-08 (after the Part A check only; no tau, gap, rho or Fid number computed or looked at)

- **Part A identity check: FAILED as worded (not bitwise identical).** Recomputing bxaic_indole_s0 and mutag_graphxai_s0 gives the
  same molecules, counts and checkpoints. The float values differ by at most 6e-6 (largest relative difference about 1.2e-5), and
  the unit's gap agrees to 8 decimals.
- Cause: the same code run twice on the same GPU also differs bitwise (mutag_graphxai_s0: up to 3.8e-6), so the batched GPU
  forward pass is not bitwise deterministic. A bitwise check could not pass.
- Decision: the check is reported as failed and the run continues. The 45 missing units are computed with this code, and the 40
  stored units are used as stored. The check now records the largest relative difference instead of stopping the run.
