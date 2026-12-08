# RQ1 Tier 7: final report

**Tier 7 complete.** T1 and T2 ran as registered in `PLAN.md`. 160 forward-pass jobs, 0 failed. No explainer was re-run.

**P-T1 FAILED: group-level rho is not above 0.4 under any of R1, R2, R3.**

The Part A identity check also failed as worded. The data is reproduced only up to GPU float noise, not bit for bit (PLAN addendum).

Source files: `T1.txt`, `T2.txt` (+ `.json`), `PLAN.md`.

## 1. Commits

| Commit | What |
|---|---|
| 1e174d9 | PLAN with P-T1, before any number |
| cbb407b, 4db2d05, 4536c40, 7d8cd2b | Code: Part A loader and check, IxG Fid, reset-model Fid (R1–R3, F); PLAN addendum on the failed check; report code |
| bef3059 | T1 results. P-T1 FAILED |
| d75d104 | T2 results |
| (this commit) | FINAL_REPORT.md and DONE |

Jobs ran on ada GPU 1, 2026-12-08 15:34–15:46.

## 2. T1: does the Fid+ ranking agree with the GEA ranking where the model relies on the ground truth?

**How it was computed.**
- **Tau:** for each unit, the methods are ranked by mean Fid+ and by mean GEA on the unit's 100-molecule subset, and Kendall tau-b compares the two rankings. Methods: GNN, PG, SX fixed, Saliency, IG, IxG, EiG, GNNShap, plus GStarX in seeds 0–4.
- **Gap:** mean(delta_gt − null_conn) under R2, divided by mean |m_full|, over the unit's GT test molecules (Part A).
- **Units:** 85 units in 13 groups. For 45 units the gap was computed new in Tier 7; the other 40 were stored.

**Group means**, probability space:

| Group | Gap | Tau R1 | Tau R2 | Tau R3 |
|---|---|---|---|---|
| indole D-MPNN | 0.79 | 0.19 | 0.63 | 0.18 |
| indole GIN | 1.70 | 0.37 | 0.47 | 0.52 |
| indole GINE | 0.42 | 0.53 | 0.22 | 0.18 |
| indole GCN (misses accuracy bar) | 0.86 | −0.09 | −0.02 | −0.12 |
| PAINS D-MPNN | 0.72 | 0.34 | 0.70 | 0.38 |
| PAINS GIN (misses bar) | 0.26 | 0.39 | 0.17 | 0.52 |
| PAINS GINE (misses bar) | 0.63 | 0.47 | 0.53 | 0.52 |
| PAINS GCN (misses bar) | 0.33 | 0.23 | 0.34 | 0.22 |
| Mutagenicity D-MPNN | 0.64 | 0.54 | 0.49 | 0.69 |
| Mutagenicity GIN | 0.80 | 0.64 | 0.22 | 0.60 |
| Mutagenicity GINE | 0.78 | 0.71 | 0.43 | 0.58 |
| Mutagenicity GCN | 0.67 | 0.47 | 0.21 | 0.36 |
| MUTAG-GT D-MPNN | −0.10 | −0.40 | −0.22 | 0.05 |

**Spearman rho between tau and gap.** Primary tau and gap, probability space. The CI resamples the 13 groups.

| Rule | Group rho [95% CI] (13 groups) | Without MUTAG-GT | Unit rho (85 units, descriptive) |
|---|---|---|---|
| R1 | +0.105 [−0.52, +0.73] | −0.14 | 0.20 |
| R2 | +0.313 [−0.36, +0.82] | +0.13 | 0.47 |
| R3 | +0.184 [−0.43, +0.78] | +0.04 | 0.20 |

**P-T1 FAILED (0 of 3 rules above 0.4).**

What the numbers say:
- **MUTAG-GT drives the positive rho.** It is the only group with a negative gap, and it has negative tau under R1 and R2. Without it, group rho is −0.14 to +0.13.
- **Among the valid benchmarks, the reliance gap shows no clear relation with how well Fid+ and GEA agree.** With 12 groups the CIs are about 1.3 wide, so this is an absence of evidence, not evidence of no relation.
- Without the 10 MUTAG-GT units, the unit-level rho drops from 0.20 / 0.47 / 0.20 to −0.11 / +0.29 / +0.02 (R1 / R2 / R3). So part of the unit-level R2 signal remains within the valid benchmarks, but it is weak and counts seeds as independent.
- **The secondary versions don't change this.** Logit space, the fixed 8-method set, the SAME slice and the per-molecule median gap give group rho from −0.08 to +0.48. The highest values are on the median gap, R3 and R2 (0.43–0.48, CIs from about −0.1 to −0.2 up to +0.85). None of them is the registered cell. Full table in `T1.txt`.

## 3. T2: Fid on full-reset models (metric sanity check)

**Set-up.**
- Reset models: Mutagenicity D-MPNN and indole D-MPNN (Tier 2 R), plus PAINS D-MPNN, indole GCN, PAINS GCN and Mutagenicity GCN (Tier 6 T3); seeds 0–4.
- Every method with an existing reset explanation is scored, on the 100-molecule subset (SAME on its 25-molecule slice).
- Number: Fid+ and Fid− of the top-25% minus random-node.
- F = the Tier 3 bounded hiding rule applied to the reset model itself, with no fine-tuning.
- Cross-check: matches Tier 3 X up to float noise (largest difference 6e-6).

**Explainer-dataset cells whose CI is above / below / includes 0** (40 cells per row):

| Metric, rule | prob | logit |
|---|---|---|
| Fid+ R1 | 19 / 6 / 15 | 19 / 7 / 14 |
| Fid+ R2 | 15 / 2 / 23 | 15 / 2 / 23 |
| Fid+ R3 | 10 / 3 / 27 | 10 / 3 / 27 |
| Fid+ F | 15 / 3 / 22 | 15 / 2 / 23 |
| Fid− R1 | 1 / 22 / 17 | 1 / 22 / 17 |
| Fid− R2 | 0 / 14 / 26 | 0 / 12 / 28 |
| Fid− R3 | 3 / 12 / 25 | 3 / 11 / 26 |
| Fid− F | 2 / 16 / 22 | 2 / 14 / 24 |

**Every (metric, rule) pair is off random somewhere on the reset models**, in both spaces. R1 is off random most often (Fid+ 25 of 40 cells, Fid− 23 of 40) and R3 least often.

Off-random cells per method (all rules and metrics, probability space):

| Method | Off-random cells |
|---|---|
| GNNShap | 35 / 48 |
| EiG | 33 / 48 |
| SX fixed | 15 / 16 |
| SAME | 8 / 16 |
| Saliency | 17 / 48 |
| IG | 12 / 48 |
| IxG | 11 / 48 |
| PG | 5 / 16 |
| GStarX | 5 / 16 |
| GNNExplainer | 2 / 16 |

How to read this:
- **These are faithful explanations of the reset model, not evidence of learned reasoning.** The off-random cells are mostly perturbation-search methods: EiG, GNNShap, SX fixed and SAME. These methods optimise how the reset model's output changes, so they find the atoms that move a random model too.
  - EiG and GNNShap have Fid+ above random (and Fid− below) on all 6 reset groups under R1. Their Fid+ is above random in 4 of 6 groups under R2 and F, and in 3 of 6 under R3. On indole D-MPNN and PAINS D-MPNN, their Fid+ is at random under R2, R3 and F. (Details by metric are in `T2.txt`.)
  - SX fixed is better than random under R2, R3 and F on both groups where it exists, but **below** random on Fid+ under R1 on indole D-MPNN.
- **A Fid score that beats random therefore does not show that an explainer found what the trained model learned.** On a reset model it still beats random. (Tier 7 did not compute GEA on reset models. For the GEA side, see Tier 6 T3, where GEA is clearly lower on all 16 reset cells, and Tier 5 N2, where P-N4 failed because SAME and GStarX did not pass on indole.)
- **Some cells are worse than random**, including:
  - Fid+ below random: indole D-MPNN PG, SX fixed and IxG (R1); PAINS D-MPNN IxG (R1, logit); indole GCN IG and IxG (R1, R2, R3, F); PAINS GCN IxG (R1, R3); Mutagenicity D-MPNN PG (F, probability).
  - Fid− above random: indole GCN IG (R1, R3, F), indole GCN IxG (R3, F), PAINS GCN IxG (R3).
- **The effects are tiny in absolute terms.** The reset models barely react to any hiding. Random-node Fid+ is 0.000–0.12 in probability. The largest method − random difference is 0.09 (EiG, GNNShap), and the median is under 0.005.
- **The reset models predict one class for almost every molecule** (share of class 1 near 0 or 1 in most seeds; test accuracy 0.33–0.67). So "at random" partly means "no power", as the PLAN warned.

**Missing (no reset explanation exists, not run):** GNN, PG, SX fixed, GStarX and SAME on PAINS D-MPNN, indole GCN, PAINS GCN and Mutagenicity GCN (20 cells).

## 4. Deviations and limits

- **Part A identity check, failed as worded.** The same code run twice on the GPU is not bitwise identical. The difference from the stored files is at most about 5e-5 relative, and the gap agrees to 8 decimals. The run continued (PLAN addendum, before any T1/T2 number). The check ran twice: the PLAN addendum quotes the first run (largest relative difference 1.2e-5), and the chain's own run, stored in `T1/partA_check.json`, gave 5.1e-5.
- **F on reset models** is the bounded hiding operation only. A fine-tuned copy would retrain the reset model. F's Fid− is not comparable with R2's.
- **Small, dependent samples in T1.** There are only 13 groups. The 4 M1 groups that miss the accuracy bar stay in and are flagged. The unit-level rho treats seeds as independent, so it is descriptive.
- **First launch failed.** A CRLF line-ending error in the run script meant nothing ran; it was fixed and relaunched. The 20 T3 reset checkpoints stay on ada only, as in Tier 6.
- No paper .tex file was edited, and no earlier result was overwritten.
