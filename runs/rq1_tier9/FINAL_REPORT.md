# RQ1 Tier 9: final report

**Tier 9 is complete.**
- T1–T3 ran as registered in `PLAN.md`: 124 jobs, 0 failed, all on ada CPU on 2026-12-08 (23:46–23:50).
- The only new explainer runs are T3's.
- No paper .tex file was edited, and no earlier result was overwritten.

| Prediction | Result | Verdict |
|---|---|---|
| P-1: indole D-MPNN DiD > 0, CI above 0 | +0.045 [+0.021, +0.074] | **HELD** |
| P-2: DiD larger where Tier 8 R is smaller (ρ < 0) | ρ = +0.49 | **FAILED** |
| P-3: indole 2+ molecules, EiG min-copy AUROC < GNNShap min-copy AUROC | −0.016 [−0.049, +0.013] | **HELD on the point estimate only** |
| P-4: peel AUROC ≥ 0.95 on separate copies in ≥ 9 of 11 patterns | 0 of 11 in all 4 cells (occlusion and EiG, r1 and r2) | **FAILED** |

Source files: `T1.txt` to `T3.txt` (+ `.json`) and `PLAN.md`.

## 1. Commits

| Commit | What |
|---|---|
| 0f4020e | PLAN with P-1 to P-4 and all rules, before any number |
| 4275956 | T1/T2 code, WOMBAT prevalence and peel code, run script |
| 312240e | Report code |
| 8290c01 | Run logs |
| 04a238f | T1 results |
| e18bbef | T2 results |
| 67dc32d | T3 results |
| (this commit) | FINAL_REPORT.md and DONE |

Before the run, a smoke test tried each command once, writing into a separate folder. That folder was deleted, and no reported number comes from it.

## 2. T1: real-data redundancy test (stored Tier 5 N1 explanations)

**Method.**
- Per-molecule AUROC of the stored atom scores. GT groups are the connected components of `node_gt_mask`.
- **Merged** AUROC: all GT atoms against the non-GT atoms.
- **Min-copy** AUROC: the worst single group against the non-GT atoms.
- 5 PAINS molecules have no non-GT atom and are left out; no other molecule is.

Mean merged AUROC, 1 group → 2+ groups, pooled over seeds:

| Group (2+ molecules) | EiG | GNNShap | IG | SX fixed | GNNExplainer |
|---|---|---|---|---|---|
| indole D-MPNN (142) | 0.994 → 0.936 | 0.975 → 0.962 | 0.907 → 0.874 | 0.850 → 0.486 | 0.565 → 0.541 |
| PAINS D-MPNN (150) | 0.906 → 0.772 | 0.839 → 0.830 | 0.744 → 0.717 | 0.743 → 0.500 | 0.602 → 0.642 |
| Mutagenicity D-MPNN (532) | 0.951 → 0.749 | 0.949 → 0.823 | 0.966 → 0.921 | 0.760 → 0.528 | 0.874 → 0.758 |
| Mutagenicity GIN (268) | 0.955 → 0.728 | 0.958 → 0.796 | 0.670 → 0.623 | 0.714 → 0.477 | 0.643 → 0.519 |
| Mutagenicity GINE (268) | 0.934 → 0.726 | 0.918 → 0.811 | 0.862 → 0.670 | 0.705 → 0.495 | 0.631 → 0.521 |
| Mutagenicity GCN (268) | 0.948 → 0.773 | 0.945 → 0.831 | 0.798 → 0.660 | 0.653 → 0.437 | 0.739 → 0.616 |

DiD = [EiG − GNNShap](1 group) − [EiG − GNNShap](2+ groups), within 3 atom-count bins, with hierarchical bootstrap CI:

| Group | DiD (merged) | DiD (min-copy) | EiG − GNNShap min-copy, 2+ | Tier 8 R |
|---|---|---|---|---|
| indole D-MPNN | +0.045 [+0.021, +0.074] | +0.034 [+0.010, +0.063] | −0.016 [−0.049, +0.013] | 0.100 |
| PAINS D-MPNN | +0.112 [+0.063, +0.159] | +0.098 [+0.049, +0.142] | −0.045 [−0.088, −0.004] | 0.383 |
| Mutagenicity D-MPNN | +0.076 [+0.047, +0.105] | +0.073 [+0.036, +0.112] | −0.072 [−0.110, −0.033] | 0.289 |
| Mutagenicity GIN | +0.063 [−0.016, +0.135] | +0.060 [−0.037, +0.135] | −0.064 [−0.135, +0.027] | 0.263 |
| Mutagenicity GINE | +0.099 [+0.071, +0.129] | +0.127 [+0.094, +0.164] | −0.113 [−0.170, −0.068] | 0.260 |
| Mutagenicity GCN | +0.061 [+0.011, +0.112] | +0.081 [+0.033, +0.125] | −0.078 [−0.122, −0.032] | 0.306 |

How to read this:
- **EiG loses more than GNNShap on 2+ group molecules in all 6 groups.** DiD ranges from +0.045 to +0.112, and the CI is above 0 in 5 of 6 (GIN includes 0). So P-1 held on indole.
- **But the loss does not follow the Tier 8 R.**
  - Indole is the most "any copy" model (R = 0.10), yet it has the *smallest* DiD. PAINS has the largest R (0.38) and the largest DiD.
  - ρ = +0.49, the opposite sign to P-2. Using the "exactly 2" R gives the same ρ.
  - This is 6 points and descriptive, but the sign is clearly wrong, so P-2 failed.
- **On indole, EiG does not collapse on 2+ group molecules.** Its merged AUROC is 0.936 and its min-copy AUROC 0.933.
  - The indole model hides about 90% of the effect when one group is kept, but it is not an exact OR. So removing one bond still moves the output a little, and AUROC only needs the ranking, not the size.
  - The exact all-zero ties seen on the WOMBAT whiteboxes do not happen here.
  - The EiG − GNNShap min-copy gap on indole is −0.016, with a CI that includes 0. So P-3 held only on the point estimate.
  - The same gap is clearly below 0 on PAINS and on Mutagenicity D-MPNN, GINE and GCN.
- **Mutagenicity 2+ molecules are harder for every method.** GNNShap also drops by 0.11–0.16 (binned), as do IG and GNNExplainer on most architectures. The DiD is the extra drop EiG takes on top of that.
- **SX fixed falls to random on 2+ group molecules in every group.** Merged AUROC is 0.44–0.53, with binned drops of 0.22–0.38. This is the largest drop of any method, as in Tier 8 T4.

## 3. T2: how common are 2+ separate GT groups?

The table gives the share of molecules with a non-empty GT mask whose mask has 2 or more connected components, over the whole dataset.

| Dataset | Molecules with GT | 2+ groups | Note |
|---|---|---|---|
| MUTAG-GT | 188 | 39.4% | |
| Mutagenicity (GraphXAI) | 640 | 41.4% | 2+ GraphXAI motifs: 41.7% |
| B-XAIC B | 1,116 | 2.8% | single-atom groups |
| B-XAIC P | 6,612 | 20.9% | almost all single-atom groups |
| B-XAIC X | 27,934 | 42.3% | single-atom groups |
| B-XAIC indole | 18,403 | 5.7% | |
| B-XAIC PAINS | 16,446 | 3.8% | |
| B-XAIC rings-count | 49,330 | 73.5% | |
| B-XAIC rings-max | 2,841 | 2.5% | |

| WOMBAT pattern | Positives | 2+ groups | Tier 8 copy strata S2d + S2m |
|---|---|---|---|
| 1 | 7,674 | 1.1% | 1.1% |
| 2 | 248 | 0.4% | 0.8% |
| 3 | 24 | 0.0% | 0.0% |
| 4 | 1,146 | 3.7% | 4.0% |
| 5 | 34 | 0.0% | 0.0% |
| 6 | 10,000 | 10.1% | 13.0% |
| 7 | 10,000 | 4.0% | 4.2% |
| 8 | 10,000 | 7.5% | 8.1% |
| 9 | 10,000 | 4.7% | 4.8% |
| 10 | 10,000 | 21.1% | 29.3% |
| 11 | 10,000 | 15.8% | 17.6% |
| 12 | 10,000 | 7.0% | 7.2% |
| 13 | 10,000 | 5.1% | 5.1% |
| 14 | 9,999 | 6.4% | 6.7% |

- **Multiple GT groups are common in some datasets and rare in others.**
  - About 40% in MUTAG-GT, Mutagenicity and B-XAIC X, and 74% in rings-count.
  - Under 6% in indole, PAINS, B and rings-max, and in most WOMBAT patterns.
- **The two indole and PAINS tasks used in T1 are among the rare ones.**
- **The two WOMBAT columns mostly agree.** They differ most on Patterns 6 and 10. Copies that share no atom but are bonded to each other form one component, and S2m also counts molecules where some copies overlap.

## 4. T3: WOMBAT peel and repeat (occlusion and EiG)

**Method.**
- Each round explains the molecule and hides the connected set of positive-score atoms that holds the top atom.
- It stops when the output reaches 0, when no atom has a positive score ("stalled"), or after 5 rounds.
- Molecules are the Tier 8 T2 molecules.

**r2: every separate-copy molecule stalls at round 1, in every pattern and for both methods.**
- No atom has a positive score, so there is nothing to hide.
- Peel AUROC therefore stays exactly 0.500, the same as Tier 8. AP equals the baseline.

**r1: peeling reaches 0 only on some molecules of Patterns 1 and 11.** These are molecules where one copy gives the max output, so hiding it lowers the output.

| Pattern | Share reaching 0 | AUROC, Tier 8 → peel |
|---|---|---|
| 1 | 13% | 0.533 → 0.565 |
| 11 | 30% | 0.578 → 0.652 |

- Those molecules reach about 1.0. The rest stall and stay at 0.5.
- In the other 9 testable patterns every molecule stalls.

**Other strata.**
- **One-copy molecules stay at 1.000 in every pattern.** Peeling hides the copy in round 1, the output reaches 0, and nothing else changes.
- **Overlapping copies (S2o):** 0.52–0.96 across both readouts. This is descriptive only, with no verdict.

**Why P-4 failed (0 of 11 in all 4 cells).**
- Peeling only helps once some atom gets a positive score. With an exact OR over copies, no single atom or single bond changes the output, so the first round finds nothing to hide.
- The PLAN registered no tie-break, so stalled molecules keep AUROC 0.5.

## 5. Deviations and limits

- **No deviation from the PLAN.**
- **One PLAN statement is not exact.** It says B-XAIC P marks single atoms. In fact almost all P groups are single atoms (share 1.000 to 3 decimals), but not every one. B and X are exactly single-atom.
- **T1's 2+ group samples are small on indole and PAINS**, about 14–15 per seed. The bins hold 42–53 of these molecules on indole and 50 each on PAINS.
- **T1 uses stored explanations only.** EiG and GNNShap use the Tier 5 payoff (the trained model's predicted-class output), not the whitebox f.
- **P-2 rests on 6 points.** The exact permutation share is 0.85, so even its sign is weak evidence. But it is the wrong sign.
- **T3 tests only the registered peel rule.** No rule that picks something to hide when every score is 0 was tried. Any such rule would need information from outside the explainer.
