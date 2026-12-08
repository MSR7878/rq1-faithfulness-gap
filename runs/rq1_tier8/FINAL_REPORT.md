# RQ1 Tier 8: final report

**Tier 8 is complete.** T1–T4 ran as registered in `PLAN.md`: 266 WOMBAT jobs and 90 T4 jobs. The only failure was one copy-count job, which crashed on an unparsable SMILES and was re-run after the fix described in the PLAN addendum.

- **T1 check PASSED.** All 12 cells are within 0.01 of Table S7, and every per-molecule value equals WOMBAT's own shipped value.
- **P-1 HELD, P-2 HELD, P-3 HELD.** Each one only just met its threshold (11, 11 and 10 of 14) because 3 of the 14 patterns could not be tested (see section 3).

Source files: `T1.txt` to `T4.txt` (+ `.json`), `PLAN.md`.

## 1. Commits

| Commit | What |
|---|---|
| bf9ec57 | PLAN with P-1, P-2, P-3 and the T1 targets, before any number |
| 2c57296, 8178d6f | WOMBAT code and run script; GNNShap build environment |
| 595247d | T4 code |
| 96ba0e2 | Unparsable SMILES get no value; PLAN addendum (after the batched-forward check only) |
| f5c5a60 | Report code |
| 66f6b8e | T4 results |
| 9aabdad | T1 results (check PASSED) |
| d526a9c | T2 results |
| 86afb02 | T3 results (P-1, P-2, P-3 HELD) |
| (this commit) | FINAL_REPORT.md and DONE |

All jobs ran on ada on 2026-12-08. WOMBAT jobs ran 17:42–18:27 and T4 jobs 17:43–17:56. GNNShap and the T4 hiding test ran on GPU 1; everything else ran on CPU.

## 2. T1: reproducing WOMBAT

- WOMBAT is gmum/wombat at commit 3e60694, run in our environment: Python 3.10, captum 0.7 and RDKit 2024.03. WOMBAT itself used Python 3.12, captum 0.9 and RDKit 2026.3.
- The molecules are WOMBAT's own positive lists, taken from their shipped result files.

| Pattern | IG r1 | IG r2 | GNNExplainer r1 | GNNExplainer r2 |
|---|---|---|---|---|
| 4 (1,137 molecules) | 0.982 (S7 0.982) | 0.992 (0.992) | 0.500 (0.500) | 0.500 (0.500) |
| 10 (9,989) | 0.870 (0.870) | 1.000 (1.000) | 0.500 (0.500) | 0.500 (0.500) |
| 12 (9,999) | 0.980 (0.980) | 1.000 (1.000) | 0.980 (0.980) | 1.000 (1.000) |

- **Check PASSED: 12 of 12 cells**, every one with difference 0.000.
- Per molecule:
  - 100% of AUROCs equal WOMBAT's shipped values, GNNExplainer included.
  - 100% of AP baselines (share of atoms in the ground truth) are equal, so the ground truth and atom counts match despite the RDKit version gap.
- Only one WOMBAT SMILES fails to parse in RDKit 2024.03: Pattern 14, row 1,221. It is outside the T1 and T2 rows, so it only affects the all-rows copy count in T3.

## 3. T2 and T3: five methods, and the split by motif copies

**T2 (exploratory).** Mean AUROC over the 14 patterns. Molecules are the first 1,000 positives per pattern; GNNShap uses the first 200.

| Readout | IG | Saliency | Occlusion | EiG | GNNShap | GNNExplainer |
|---|---|---|---|---|---|---|
| r1 | 0.971 | 0.971 | 0.952 | 0.951 | 0.998 | 0.534 |
| r2 | 0.999 | 0.500 | 0.945 | 0.944 | 0.998 | 0.536 |

- Our IG, Saliency and GNNExplainer equal WOMBAT's shipped values on the same molecules.
- EiG and occlusion are almost identical, as expected: EiG's atom score is the sum of the output drops from removing each of the atom's bonds.
- Occlusion and EiG are lowest on Patterns 6, 10 and 11 (0.77–0.90). These are the common small motifs, which often occur more than once in a molecule.
- The batched-forward check passed with a difference of exactly 0.

**T3: copies.**
- A copy is one SMARTS match, plus the neighbours of the atoms the SMARTS marks with a D property. This is the same rule WOMBAT uses for its ground truth.
- Strata:
  - S1: one copy.
  - S2d: two or more copies with no shared atoms.
  - S2o: two or more copies that all overlap into one cluster.
  - S2m: a mix of overlapping and separate copies.
- Among the T2 molecules, 0–19% per pattern are in S2d.

Mean AUROC, S1 → S2d. Each range runs over the testable patterns.

| Method | r2 | r1 |
|---|---|---|
| Occlusion | 1.000 → 0.500 in every pattern | 1.000 → 0.500 (P11: 0.578) |
| EiG | 1.000 → 0.500 in every pattern | 1.000 → 0.500 (P11: 0.578) |
| IG | 0.99–1.00 → 1.00 | 1.000 → 0.70–0.74 |
| Saliency | 0.500 → 0.500 | 1.000 → 0.70–0.74 |
| GNNShap | 1.000 → 0.97–1.00 | 1.000 → 0.97–1.00 |
| GNNExplainer | 0.500 → 0.500 (P12: 1.000 → 1.000) | 0.500 → 0.500 (P12: 1.000 → 0.726) |

**Predictions** (under r2; a pattern needs at least 5 molecules in S1 and in S2d):

| Prediction | Result | Verdict |
|---|---|---|
| P-1: occlusion and EiG ≥ 0.95 on S1 and ≤ 0.65 on S2d, in ≥ 10 of 14 | occlusion 11, EiG 11 | **HELD** |
| P-2: GNNShap and IG drop < 0.10 from S1 to S2d, in ≥ 10 of 14 | GNNShap 11 (largest drop 0.03), IG 11 (largest 0.00) | **HELD** |
| P-3: GNNExplainer within 0.05 of 0.5 in both strata, in ≥ 10 of 14 | 10 (Pattern 12 misses: AUROC 1.000) | **HELD** |

How to read this:
- **Patterns 2, 3 and 5 could not be tested.** They have 2, 0 and 0 molecules in S2d. They count as "not met", so each prediction passed only by its margin of testable patterns.
  - On the 11 testable patterns, P-1 and P-2 hold in all 11, and P-3 in 10.
  - The decisions are the same under r1, and when overlap is defined by the match atoms alone.
- **Why exactly 0.500.**
  - Both readouts act as an OR over copies. Hiding one atom, or one bond, of one copy leaves the other copy, so the output does not change.
  - So every atom gets the score 0, all scores tie, and the AUROC is 0.5. The T2 averages near 0.95 for occlusion and EiG are a mix of 1.0 on single-copy molecules and 0.5 on multi-copy ones.
- **AP shows the same thing.** On S2d, occlusion and EiG AP equals the AP baseline exactly in every pattern, which is what all-tied scores give. AP by stratum is in `T3.txt`.
- **Overlapping copies (S2o)** fall in between, at 0.52–0.94. There, hiding a shared atom removes several copies at once.
- **The readout also matters for gradients.** Under r1 (max over atoms), the gradient reaches only one copy, so IG and Saliency drop to about 0.72 on S2d. Under r2 they do not drop.
- **GNNShap** gives credit to coalitions of bonds, so it sees redundant copies. It stays near 1 in every stratum. Its S2m values (mixed overlap) are lower in some patterns (0.84–0.95 under r2).

## 4. T4: our trained models (exploratory, no prediction)

**GEA − random-node, 1 GT group vs 2 or more.** These are the stored Tier 5 N1 explanations; difference = (1 group) − (2+ groups), with hierarchical bootstrap CI.

- **Mutagenicity.** The GEA scores the best single motif, so finding one of two groups is not penalised.
  - EiG, GNNShap and SX fixed are lower on molecules with 2+ groups in all four architectures. Differences: EiG +0.13 to +0.17, GNNShap +0.02 to +0.13, SX fixed +0.18 to +0.23. All CIs exclude 0 except GNNShap on GINE.
  - On 2+ group molecules, SX fixed is at random or below (−0.07 to +0.04).
  - IG is mixed. On D-MPNN it is *higher* with 2+ groups (−0.08 [−0.12, −0.04]); on GINE and GCN it is lower (+0.15); on GIN the difference is not significant.
  - Splitting by the number of GraphXAI motifs gives the same picture.
  - **The split is still not clean.**
    - The top-25% budget is fixed. A method that spreads it across both groups scores a lower best-single-motif match, even though that is the right answer on a two-group molecule.
    - Molecules with 2+ groups also differ in size, and therefore in the budget.
    - So the lower GEA on 2+ groups does not by itself show that the methods miss a copy.
- **B-XAIC indole and PAINS D-MPNN.** The GEA compares against the merged mask, so finding one of two copies is penalised. Only about 4% of molecules have 2+ groups.
  - All methods except GNNExplainer are lower on 2+ groups. Indole: +0.21 to +0.51. PAINS: +0.09 to +0.30 (IG +0.03, n.s.).
  - SX fixed falls to random on 2+ groups.
  - Because of the penalty, this split cannot tell a method that misses a copy from one that is unfairly scored.

**Hiding test** (R2 zero fill, change in logit margin): hiding one GT group, compared with hiding all of them.

R = mean change from hiding one group / mean change from hiding all groups.

| Group | Molecules with 2+ groups | R, all 2+ | R, exactly 2 groups | Reading (PLAN rule) | Class flips: one hidden / all hidden |
|---|---|---|---|---|---|
| Mutagenicity D-MPNN | 532 | 0.29 [0.27, 0.31] | 0.40 [0.39, 0.41] | count-like | 1% / 64% |
| Mutagenicity GIN | 268 | 0.26 | 0.36 [0.33, 0.38] | count-like | 1% / 82% |
| Mutagenicity GINE | 268 | 0.26 | 0.33 [0.30, 0.36] | in between | 0% / 87% |
| Mutagenicity GCN | 268 | 0.31 | 0.39 [0.37, 0.42] | count-like | 1% / 63% |
| indole D-MPNN | 142 | 0.10 [0.05, 0.14] | 0.11 [0.07, 0.15] | any copy | 0% / 92% |
| PAINS D-MPNN | 150 | 0.38 | 0.40 [0.38, 0.41] | count-like | 6% / 87% |

- **The margin adds up only partly.**
  - On Mutagenicity and PAINS, one of two groups carries about 0.33–0.40 of the effect of both. That is below the 0.5 an additive count would give.
  - The indole model acts like "any copy" (0.11), the same OR as the WOMBAT whiteboxes.
- **The predicted class rarely flips when one group is hidden** (0–6%), but flips in 63–92% of molecules when all groups are hidden. This follows from R being below 0.5 and from the size of the margins; it is not separate evidence.
- **What this does not show:**
  - On the WOMBAT whiteboxes, hiding one copy changes the output by exactly 0. On our Mutagenicity and PAINS models it changes the margin by a third or more of the full effect, so a margin-based perturbation would still give each copy credit. Only the indole model looks close to an OR.
  - Whether perturbation methods under-credit copies on our models was not tested.
  - There is no size-matched null: hiding all groups hides more atoms than hiding one.

## 5. Deviations and limits

- **Unparsable SMILES** (PLAN addendum): they get no value, like molecules that fail to kekulize. Only one exists, outside the T1/T2 rows.
- **The ported methods are adaptations.** EiG and GNNShap use the whitebox output f instead of a class probability, and an empty graph gets f = 0, as registered. GNNShap uses Tier 5's build environment (an existing ninja and gcc-9); nothing was installed.
- **GNNExplainer is seeded per molecule here.** WOMBAT did not seed it, yet the per-molecule values still matched.
- **One shim:** an empty pymupdf module, so that WOMBAT's ground-truth code imports. No WOMBAT file was edited.
- **The verdicts depend on the 5-molecule minimum.** With the first 1,000 positives, Patterns 2, 3 and 5 have almost no multi-copy molecules. WOMBAT's full lists do not help: they have 2, 0 and 0 such molecules.
- **Smoke test:** before the run, each method was tried on Pattern 3, writing into a separate folder. That folder was deleted; no reported number comes from it.
- No paper .tex file was edited, and no earlier result was overwritten.
