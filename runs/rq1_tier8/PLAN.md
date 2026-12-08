# RQ1 Tier 8. Plan

Written 2026-12-08, BEFORE any Tier-8 number is computed. Looked at so far: the WOMBAT code, the paper's Tables S3-S8, and the
column means of WOMBAT's own shipped result files (the authors' numbers, used only to read Table S7 correctly; see T1). No
Tier-8 explainer has been run, and no WOMBAT molecule has been matched against its SMARTS copy count.

Rules:
- Output goes to runs/rq1_tier8/ only. Earlier tiers' files are read only. No paper .tex file is edited.
- Code is committed before it runs. Push after each item and at the end.
- GPU 1 only (CUDA_VISIBLE_DEVICES=1); only GNNShap uses the GPU. Everything else runs on CPU.
- Predictions below are fixed now and not changed later. A failure is reported as a failure.

## WOMBAT source

- Repository gmum/wombat (MIT; the GPL vendor/DIG folder is not used), commit 3e60694139bee280a530fc9964e154f2c4c7efeb,
  copied to third_party/wombat (no internet on ada). WOMBAT files are not edited.
- Paper: arXiv 2610.00713v1 (30 Sep 2026), Table S7 (mean node AUROC per pattern, readouts r1 and r2).
- Environment: our rq1 env (Python 3.10, torch 2.6, PyG 2.8, captum 0.7, RDKit 2024.03). WOMBAT was run with Python 3.12,
  captum 0.9 and RDKit 2026.3. T1 is the test of this gap.
- One shim: src/explain/t8_shims/pymupdf (empty module). WOMBAT's ground-truth module imports its drawing module, which imports
  pymupdf. Nothing is drawn.
- Models: the 14 whiteboxes in wombat/krfp_models.py (Pattern 1-14). Readout r1 = AllNonZeroMaxReadout (Eq. 3, max over atoms),
  r2 = AllNonZeroReadout (Eq. 4, soft OR over atoms), set by `model.readout = ...` as in WOMBAT's run_benchmark.py.
- Input and ground truth exactly as in WOMBAT's PositiveExplainabilityMethodTester: mol = RemoveAllHs(MolFromSmiles(s)),
  mol_to_torch(mol, add_hydrogen_ohe=True), GT = highlight_atoms_in_mol(mol, post SMARTS) (the match atoms plus all neighbours
  of SMARTS atoms with a D property). Node score = sum over features of |attribution|; per molecule AUROC = roc_auc_score(GT,
  score), AP = average_precision_score(GT, score); a molecule whose atoms are all GT, or that fails to kekulize, gets no value
  (as in WOMBAT). The mean is over molecules with a value. The AUROC/AP code is WOMBAT's own tester.
- Molecules: WOMBAT's positive list for each pattern, as shipped in
  artifacts/explainability_method_tester/R2/<Model>/positive_explainability_results.csv (SMILES column, in file order; this is
  their random sample of up to 10,000 positives, random_state 42). The R1 and R2 files list the same SMILES in the same order.

## T1. Reproduction check

- Reading of Table S7: pdftotext shifts its row labels by one (the row printed "2" is Pattern 1; the row printed "Mean" is
  Pattern 14; the last unlabelled row is the mean). Checked against Table S4 and against the column means of the shipped CSVs.
- **Patterns (fixed now): Pattern 4, Pattern 10, Pattern 12.**
  - Pattern 10: IG under r1 is far from 1 (0.870), so IG's exact behaviour matters.
  - Pattern 12: the only pattern where GNNExplainer is not 0.500 (r1 0.980, r2 1.000).
  - Pattern 4: IG is below 1 under both readouts (r1 0.982, r2 0.992).
- Methods: WOMBAT's IGAttributionMethod and GNNExplainerAttributionMethod with their defaults (IG: zero baseline, captum default
  steps; GNNExplainer: 100 epochs, lr 0.01). GNNExplainer is random; it is seeded per molecule
  (torch.manual_seed(crc32("T1|<pattern>|<readout>|<row>"))).
- Molecules: every row of the pattern's CSV (Pattern 4: 1,146; Pattern 10: 10,000; Pattern 12: 10,000).
- Targets (Table S7):

  | Pattern | IG r1 | IG r2 | GNNExplainer r1 | GNNExplainer r2 |
  |---|---|---|---|---|
  | 4 | 0.982 | 0.992 | 0.500 | 0.500 |
  | 10 | 0.870 | 1.000 | 0.500 | 0.500 |
  | 12 | 0.980 | 1.000 | 0.980 | 1.000 |

- **Check passes if all 12 cells are within 0.01 of Table S7.** The run of T2-T3 goes on either way; a failed check is
  reported as failed and the failing cells are named. Nothing is tuned to make it pass.
- Also reported (secondary): the number of molecules with a value (the CSV has a value for 1,137 / 9,989 / 9,999); per molecule,
  the share of molecules whose AUROC equals the CSV value within 1e-6; and the per-molecule AP baseline (= |GT| / atoms), which
  checks GT and atom counts independently of any explainer (RDKit version gap).

## T2. Five methods on WOMBAT positives

- Molecules: the first 1,000 rows of each pattern's CSV (all rows if fewer: Pattern 2: 248, Pattern 3: 24, Pattern 5: 34,
  Pattern 4: 1,000 of 1,146). GNNShap: the first 200 rows. The same molecules under r1 and r2.
- Methods (node scores, then WOMBAT's |.| and AUROC/AP):
  - **IG, Saliency**: WOMBAT's own IGAttributionMethod and SaliencyAttributionMethod.
  - **Occlusion**: score of atom i = f(G) - f(G with row i of x set to 0; bonds kept). f = the whitebox output (r1 or r2).
  - **EiG**: our Tier 5 port (src/explain/t5_explainers.EiG), with the payoff changed from log p(class) to the raw output f
    (the whitebox has one output and no classes): bond score = f(G) - f(G without that bond, both directions); node score =
    sum of the scores of its bonds. The size search (unchanged, on f) only sets the own-size set, which T2 does not score.
  - **GNNShap**: our Tier 5 wrapper of the authors' sampler and WLS solver (10,000 samples, capped at 2^B - 2), with payoff f;
    players = bonds; node score = sum of its bonds' values.
  - **GNNExplainer** (added for P-3): WOMBAT's GNNExplainerAttributionMethod, seeded per molecule
    (crc32("T2|<pattern>|<readout>|<row>")).
  - Empty graph (no atoms left) -> f = 0.
- Batched forward (EiG, GNNShap, occlusion): the whitebox readout is over all atoms, so a plain PyG batch would OR across
  molecules. The batched forward runs the MPNN layers on the batch and applies r1 / r2 per graph. **Check before T2:** on 50
  molecules per pattern and readout (14 x 2 x 50, plus their one-bond-removed and one-atom-zeroed copies), batched = unbatched
  within 1e-6. If it fails, T2 stops.
- Number: mean AUROC and mean AP per method x pattern x readout, next to WOMBAT's Table S7 value for IG and Saliency.
  Exploratory (no prediction on T2 by itself).
- Abs is primary (WOMBAT's protocol). The signed-score AUROC is shown as secondary for occlusion, EiG and GNNShap.

## T3. Split by number of motif copies

Copies (fixed now):
- Copies = Chem.Mol.GetSubstructMatches(post SMARTS) with RDKit defaults (uniquify on: matches with the same atom set count once).
- The atom set of a copy = its match atoms plus all neighbours of its D-property atoms (the same rule WOMBAT's GT uses).
- Two copies overlap if their atom sets share an atom. Clusters = connected groups of overlapping copies.
- Strata:
  - **S1**: exactly 1 copy.
  - **S2d**: 2 or more copies, all pairwise disjoint ("non-overlapping copies").
  - **S2o**: 2 or more copies forming one cluster (every copy linked through shared atoms).
  - **S2m**: 2 or more copies, some overlap and more than one cluster (mixed).
- Secondary: the same strata when overlap uses the match atoms only.
- Molecules: T2's molecules (no extra molecules are drawn to fill a stratum).
- Reported: n per stratum per pattern; mean AUROC (and AP) per method, stratum, pattern and readout.

**Minimum size: a stratum needs at least 5 molecules with a value.** A pattern where S1 or S2d has fewer counts as **not
meeting** a prediction. The denominator stays 14.

**P-1** (from the request): under r2, occlusion and EiG have mean AUROC >= 0.95 on 1-copy molecules and <= 0.65 on >= 2-copy
molecules (non-overlapping copies) in >= 10 of 14 patterns.
- Operational: for each method separately, a pattern meets P-1 if mean AUROC(S1) >= 0.95 and mean AUROC(S2d) <= 0.65 under r2.
- **P-1 holds if occlusion meets it in >= 10 of 14 patterns AND EiG meets it in >= 10 of 14 patterns.** Each method's count is
  reported.

**P-2** (from the request): GNNShap and IG drop by < 0.10 between strata.
- Drop = mean AUROC(S1) - mean AUROC(S2d), signed (a rise counts as a drop below 0.10).
- Operational: under r2, for each method separately, a pattern meets P-2 if drop < 0.10.
- **P-2 holds if GNNShap meets it in >= 10 of 14 patterns AND IG meets it in >= 10 of 14 patterns.** (GNNShap uses its 200
  molecules, so its strata are smaller.) r1 is reported, not part of the decision.

**P-3** (from the request): GNNExplainer stays near 0.5 in both strata.
- Near 0.5 = |mean AUROC - 0.5| <= 0.05.
- Operational: under r2, a pattern meets P-3 if GNNExplainer (T2 run) is near 0.5 in both S1 and S2d.
- **P-3 holds if it is met in >= 10 of 14 patterns.** r1, and the same split of WOMBAT's own shipped GNNExplainer AUROCs (all
  their positives), are reported, not part of the decision.

## T4. Our trained models (no new explainer runs)

Explanations: Tier 5 N1 per-molecule GEA, runs/rq1_tier5/N1/gea/<unit>.npz (`<method>__gea`, `<method>__mols`) and the
random-node null of the same molecules (`rn`). Stored, so T4 runs.

- Groups and units: Mutagenicity D-MPNN (s0-9), GIN, GINE, GCN (s0-4); B-XAIC indole D-MPNN (s0-9); B-XAIC PAINS D-MPNN (s0-9).
- Methods: EiG, GNNShap, IG, SX fixed, GNNExplainer (each on its own molecule list in the file).
- Number of GT groups = connected components of node_gt_mask on the molecule graph. Strata: 1 group vs 2 or more.
- Number: per group x method x stratum, mean of (GEA - random-node), hierarchical bootstrap (seeds, then molecules; 2,000 reps;
  seed 2026; 95% percentile CI). The stratum difference (1 group minus 2+) by the same bootstrap, resampling molecules within
  each stratum.
- **The two datasets are reported apart.** Mutagenicity's GEA takes the best match over the GraphXAI motif set, so finding one
  of two groups can score full GEA. B-XAIC's GEA compares with the merged GT mask, so finding one of two copies is penalised.
  Mutagenicity is also shown by the number of GraphXAI motifs (secondary).
- Exploratory: no prediction was given.

**Hiding test (forward passes only, exploratory).**
- Molecules: each unit's GT test molecules (as in Part A) with 2 or more GT groups.
- R2 hiding (zero the atoms' features, bonds kept; Part A's zero_nodes). m = logit margin of the class predicted on the full graph.
- Delta_one(c) = m(G) - m(G with copy c zeroed), for every copy c; Delta_one = mean over copies. Delta_all = m(G) - m(G with all
  copies zeroed).
- Group-level ratio R = mean(Delta_one) / mean(Delta_all) over molecules (ratio of means), with the hierarchical bootstrap CI.
  Also for molecules with exactly 2 groups. Only molecules with Delta_all >= 1 (logit units) enter R; the share left out is shown.
- Reading rule (fixed now):
  - R <= 0.2: "any copy" (hiding one copy does little while hiding all does a lot).
  - For exactly-2-group molecules, 0.35 <= R <= 0.65: "count-like" (each copy adds about half).
  - R >= 0.8: "every copy needed".
  - Otherwise "in between".
- Also: share of molecules whose predicted class flips when one copy is hidden (averaged over copies) and when all are hidden.

## Output

runs/rq1_tier8/: T1/, T2/ (per pattern x readout x method npz), T3.txt, T4/, T1.txt ... T4.txt (+ .json), FINAL_REPORT.md, DONE.
Code: src/analysis/tier8_wombat.py (T1-T3), src/analysis/tier8_T4.py, src/analysis/tier8_report.py, scripts/tier8_run.sh.

## Addendum, 2026-12-08 17:50 (after the batched-forward check only; no AUROC, AP, GEA or copy count looked at)

- **Batched-forward check: PASS** (largest |batched - unbatched| = 0 over all 14 x 2 x 50 molecules and their variants).
- **Some WOMBAT SMILES do not parse in RDKit 2024.03** (MolFromSmiles returns None; first seen in Pattern 14). WOMBAT's tester
  would crash on them. Decision: such a molecule gets no value, exactly like a molecule that fails to kekulize, and is left out of
  the means. The number of such molecules per pattern is reported. This is part of the RDKit version gap that T1 tests.
- Jobs that crashed on such a molecule are re-run with the fixed code (commit after this addendum); no other change.
