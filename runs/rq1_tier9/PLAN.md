# RQ1 Tier 9: plan (registered before any number)

Written 2026-12-08, before any Tier 9 number was computed. Predictions P-1 to P-4 are as given in the request; the rules
below make them operational. They will not be changed. Any later change goes in a dated addendum at the end.

Rules: no paper .tex edits; no earlier result is overwritten (everything goes to `runs/rq1_tier9/`); code is committed before it
runs; ada GPU 1 only (Tier 9 needs no GPU); no new explainer runs except in T3.

Checked before writing this plan (existence only, no metric):
- the Tier 5 N1 atom scores exist on ada for all 45 units of the 6 groups and all 5 methods;
- every molecule of each unit's N1 molecule list has scores of the right length;
- all 7 B-XAIC tasks have a node mask.

Molecule counts were taken from the Tier 8 T4 files. Molecules with 2+ GT groups, pooled over seeds:

| Group | Seeds | 2+ group molecules |
|---|---|---|
| indole D-MPNN | 10 | 142 |
| PAINS D-MPNN | 10 | 150 |
| Mutagenicity D-MPNN | 10 | 532 |
| Mutagenicity GIN | 5 | 268 |
| Mutagenicity GINE | 5 | 268 |
| Mutagenicity GCN | 5 | 268 |

## T1. Real-data redundancy test (stored Tier 5 N1 explanations; no explainer runs)

**Units.**
- indole D-MPNN: `bxaic_indole_s0-9`.
- PAINS D-MPNN: `bxaic_PAINS_s0-9`.
- Mutagenicity D-MPNN: `mutagenicity_dmpnn_s0-9`.
- Mutagenicity GIN, GINE and GCN: `mutagenicity_{gin,gine,gcn}_s0-4`.
- Molecules: each unit's Tier 5 N1 molecule list (all GT test molecules).

**Methods.**
- EiG and GNNShap: the Tier 5 N1 shards.
- IG, SX fixed and GNNExplainer: Tier 5 `old_scores`.
- "GNN" in the request means GNNExplainer.

**Scores.**
- Atom scores are used as stored, with higher meaning more important. This is the same ranking the GEA uses.

**GT groups.**
- Connected components of `node_gt_mask` on the molecule graph, via `reliance_fidelity.gt_masks("components", ...)`.
- These are the same groups Tier 8 T4 used, Mutagenicity included. GraphXAI motifs are not used here.
- Stratum "1 group" = 1 component; "2+ groups" = 2 or more components.

**Per-molecule AUROC.**
- Computed with `sklearn.metrics.roc_auc_score`; tied scores count half.
- **Merged AUROC:** positives are all atoms in `node_gt_mask`; negatives are all other atoms.
- **Per-copy AUROC:** for each group g, positives are the atoms of g; negatives are the non-GT atoms; atoms of the other groups are left out.
- **Min-copy AUROC:** the minimum of the per-copy AUROCs. On 1-group molecules it equals the merged AUROC.
- A molecule with no non-GT atom has no AUROC. It is left out, and the number left out is reported.

**Primary statistic.**

DiD = [EiG − GNNShap](1 group) − [EiG − GNNShap](2+ groups), on the merged AUROC, within atom-count bins:

- x = EiG AUROC − GNNShap AUROC per molecule.
- **Bins:** 3 per group. The edges are the 1/3 and 2/3 quantiles of the atom count among that group's 2+ group molecules, pooled over seeds. The bins are (−inf, q1], (q1, q2] and (q2, inf).
- **Bin means:** in each bin and stratum, x is averaged over molecules pooled across seeds.
- **Weights:** bin b gets weight w_b = the number of 2+ group molecules in b, from the full sample, fixed.
- **DiD** = Σ_b w_b · [mean x(1 group, b) − mean x(2+, b)] / Σ_b w_b, over the bins that have both strata.
- **Bootstrap CI:** hierarchical, 2,000 replicates, seed 2026, 95% percentile.
  - Each replicate resamples seeds with replacement, then resamples molecules within each drawn seed and stratum.
  - Bin means are then pooled across the drawn seeds.
  - Bin edges and weights stay fixed. A bin that lacks a stratum in a replicate is dropped, and the remaining weights are renormalised.

**Also reported (descriptive).** For all 5 methods and both strata:
- mean merged AUROC and mean min-copy AUROC;
- the same bin-adjusted 1 − 2+ difference for each method alone;
- DiD on min-copy AUROC.

**Predictions.**
- **P-1.** On indole D-MPNN, DiD > 0 with the 95% CI entirely above 0. HELD only if both hold.
- **P-2.** Across the 6 groups, DiD is larger where the Tier 8 R is smaller.
  - R is the Tier 8 "all 2+" R from `runs/rq1_tier8/T4.json`, unrounded. It is chosen because T1's stratum is also all 2+ molecules.
  - | Group | R |
    |---|---|
    | indole | 0.09992 |
    | PAINS | 0.38318 |
    | Mutagenicity D-MPNN | 0.28878 |
    | Mutagenicity GIN | 0.26297 |
    | Mutagenicity GINE | 0.25971 |
    | Mutagenicity GCN | 0.30642 |
  - HELD if Spearman ρ(DiD, R) < 0. This is descriptive: 6 points, no significance claim. The exact permutation p is shown for information.
  - ρ against the "exactly 2" R is shown as a secondary check and does not change the verdict.
- **P-3.** On indole D-MPNN 2+ group molecules, mean EiG min-copy AUROC < mean GNNShap min-copy AUROC.
  - The mean is over molecules pooled across seeds.
  - The verdict is on the point estimate of the paired difference, EiG − GNNShap < 0. The hierarchical bootstrap CI (as above, 2+ stratum only) is shown next to it.
  - If the point estimate is below 0 but the CI includes 0, the verdict reads "HELD on the point estimate only".

## T2. Prevalence of 2+ separate GT groups (no prediction; descriptive)

**Denominator.** Molecules with a non-empty GT atom mask, over the whole dataset; not only test molecules.

**Main column, for every dataset.** The share of those molecules whose GT atom mask has 2 or more connected components on the molecule graph.

**Datasets.**
- **MUTAG-GT:** `mutag_graphxai`, from `node_gt_mask`.
- **Mutagenicity:** `mutagenicity_graphxai`, from `node_gt_mask`.
  - Second column: the share with 2 or more GraphXAI motifs.
- **B-XAIC:** each of the 7 tasks in `BXAIC_TASKS` (B, P, X, indole, PAINS, rings-count, rings-max), from `node_gt_mask`.
  - B, P and X mark single atoms, so for them the share just counts molecules with 2 or more such atoms that are not bonded to each other.
- **WOMBAT:** each of the 14 patterns, over WOMBAT's full positive lists (all rows of the shipped CSVs).
  - GT mask = WOMBAT's `highlight_atoms_in_mol(mol, post SMARTS)`, as in Tier 8. Components are taken on the RDKit molecule graph.
  - Rows that do not parse or have no GT get no value, as in Tier 8.
  - Second column: the share in Tier 8's copy strata S2d ∪ S2m, i.e. 2+ copies with at least one pair not sharing atoms. Tier 8 computed these on all CSV rows.
  - The two columns can differ: two copies that share no atom but are bonded form one component.

## T3. WOMBAT "peel and repeat" for occlusion and EiG (the only new explainer runs)

**Molecules, methods and readouts.**
- Molecules: the Tier 8 T2 molecules (first 1,000 positives per pattern) in Tier 8 strata S1 (one copy) and S2d (2+ copies, pairwise disjoint).
- Readouts r1 and r2.
- Methods: `OcclusionWB` and `EiGWB` from `src/analysis/tier8_wombat.py`, unchanged (atom scores; payoff f).
- S2o and S2m are run too and reported as descriptive only.

**Hide operation.** Set the feature rows of the hidden atoms to 0 and keep the bonds. This is the same for both methods, and the same zero fill as Tier 8 occlusion.

**Peel loop** (H = hidden atoms, initially empty):
```
for round k = 1..5:
    G_k = G with the atoms in H zeroed
    if f(G_k) <= 1e-6: stop ("reached 0")
    s_k = explain(G_k)
    P = atoms not in H with s_k > 0
    if P is empty: stop ("stalled at round k")
    a = argmax of s_k over P (lowest atom index on ties)
    C = connected component of a in the subgraph of the molecule induced by P
    record round(i) = k and score(i) = s_k[i] for i in C;  H = H ∪ C
after round 5: stop ("round cap")
```

**Merged scores.**
- Atoms hidden in an earlier round rank above atoms hidden later. Within a round, atoms are ranked by that round's score.
- Atoms that were never hidden rank last, ordered by the last computed s_k. If nothing was explained at all, f(G) ≤ 1e-6 and all atoms tie.
- This is implemented as `lex_scores(primary = 6 − round, or 0 if never hidden; secondary = score)`.
- AUROC and AP come from WOMBAT's `get_stats_for_molecule`, as in Tier 8.

**No tie-break rescue.**
- When no atom has a positive score, the molecule stalls.
- No random choice, atom-index choice or other outside rule is used to pick a set to hide.
- Expected from Tier 8: on S2d, round 1 gives every atom exactly 0 in most patterns. So under this rule most S2d molecules will stall at round 1 and keep AUROC 0.5.

**Reported for each pattern × readout × method:**
- n, mean AUROC and mean AP in S1 and S2d;
- the share of molecules that reached 0, stalled, or hit the round cap;
- the mean number of rounds.

**Prediction.**
- **P-4.** Mean peel AUROC ≥ 0.95 on S2d in ≥ 9 of the 11 testable patterns.
  - The testable patterns are the Tier 8 ones: all except 2, 3 and 5, needing ≥ 5 molecules in S1 and in S2d.
  - The denominator stays 11. A testable pattern with fewer than 5 S2d molecules with a value counts as not met.
  - One verdict for each of the 4 cells: occlusion r1, occlusion r2, EiG r1, EiG r2. Each is HELD or FAILED on its own.
  - S1 AUROC is reported next to it as a check that peeling does not hurt single-copy molecules. It has no verdict.

## Outputs

- **`T1/`:** per-unit npz files with, for each molecule: n atoms, number of groups, and merged, per-copy and min-copy AUROC for each method.
  - `T1.txt` / `T1.json`.
- **`T2.txt` / `T2.json`:** the prevalence tables. `T2/` holds the per-dataset counts.
- **`T3/`:** one npz per pattern × readout × method, with per-molecule AUROC, AP, rounds and stop reason.
  - `T3.txt` / `T3.json`.
- `FINAL_REPORT.md`, `DONE`.
