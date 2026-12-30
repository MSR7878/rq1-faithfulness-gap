# Session log, 2026-12-08 to 2026-12-31 (Tier 9 → Tier 10 → R1 reconciliation → Tier 11 plan)

What this file is: a chronological record of everything done in this working session, in order, including
the things that were written and then **discarded**, the numbers that were **corrected**, and the machine
problems that cost time. It is a notebook, not a results document — every verdict here is also in the
per-tier `FINAL_REPORT.md`, which stays the citable source. Nothing in this file is new analysis.

Scope: the record starts at the Tier 9 request. Tier 8 appears only where its numbers are used as
comparators. Times are IST, from the git commit dates.

## Standing rules that were in force the whole session

- No paper `.tex` file is edited. In Tier 11 the instruction was explicit: `paper_results_draft.tex` is not
  touched at all. **Held: no `.tex` file was changed at any point.**
- No earlier result is overwritten. Everything new goes under its own `runs/rq1_tierN/`.
- Code is committed **before** it runs.
- Predictions go into `PLAN.md` before any number of that tier exists, and are never edited afterwards;
  anything learned later goes into a dated addendum below them.
- ada: GPU 1 only, GPU 0 left free for other users.
- Failures are reported as failures.
- ada has no git and no internet: code goes over by `scp`, results come back as a tarball. Python there is
  `$HOME/.conda/envs/rq1/bin/python`. (Recorded in memory as `ada-no-git`.)

## Commit timeline

| Time | Commit | What |
|---|---|---|
| 12-08 23:43 | `0f4020e6` | Tier 9 PLAN, P-1..P-4, before any number |
| 12-08 23:45 | `42759561` | Tier 9 T1/T2 code, WOMBAT prevalence + peel code, run script |
| 12-08 23:50 | `312240ee` | Tier 9 report code |
| 12-08 23:52 | `8290c015` | Tier 9 run logs (124 jobs, 0 failed) |
| 12-08 23:52 | `04a238f2` `e18bbefc` `67dc32d7` | Tier 9 T1, T2, T3 results |
| 12-08 23:53 | `c12c1b10` | Tier 9 FINAL_REPORT.md + DONE |
| 12-08 23:55 | `b930a8c6` | Tier 9 exploratory tie check; S1 AP column |
| 12-08 23:57 | `a0d4f99d` | Tier 9 tie-check result + report fixes after review |
| 12-09 10:30 | `58b6352d` `907f3bbc` | Tier 9 ranking-by-stratum follow-up (code, then result) |
| 12-09 11:27 | `49032309` | Tier 10 PLAN, P-1..P-4 + kill rule, before any number |
| 12-09 11:34 | `f58448a7` | Tier 10 variant builder, S1–S4 code, report code, run script |
| 12-09 11:55 | `7746bde4` | Tier 10 PLAN addendum 1 (SubgraphX seed string) |
| 12-09 12:08 | `7d3f45de` | Tier 10: GNNShap needs Tier 5's CUDA build environment |
| 12-09 12:27 | `34f4922c` | Tier 10 PLAN addendum 2 (GNNShap C-set of 60, 8 GPU workers) |
| 12-09 12:54 | `cd8000cd` | Tier 10: cap worker thread counts (the load-302 fix) |
| 12-11 17:17 | `f76a3612` | Tier 10 results, 356 jobs, 0 failures |
| 12-11 17:19 | `9c4a7384` | Tier 10 FINAL_REPORT: kill rule fires |
| 12-11 17:21 | `8f3f45c2` `3ba9efd8` | Tier 10 S2 per-unit table; untested-mechanism claims cut |
| 12-11 17:38 | `f5f9ba37` | R1 reconciliation code |
| 12-11 17:46 | `ac5edea8` | R1 reconciliation result |
| 12-11 17:49 | `72295cc1` | R1 fragment counts; one attribution row relabelled |
| 12-11 17:54 | `a66af190` | R1 reconciliation: null and units both flip the sign |
| 12-30 15:58 | `ab073aa8` | Tier 11 PLAN, J1–J3, P-1..P-9, two kill rules, before any number |

## A. Tier 9 — the copy split (12-08, finished 23:57)

**Question:** does explainer quality fall when the ground-truth motif appears in more than one separate copy?

**Ran:** 124 jobs, all ada CPU, 23:46–23:50. T1 reused stored Tier 5 N1 explanations; T2 counted prevalence;
T3 was the only new explainer work (WOMBAT peel-and-repeat).

**Protocol fixed in the PLAN and reused in every later tier:** per-molecule node AUROC with ties counted half;
merged (all GT atoms vs non-GT) and min-copy (worst single group vs non-GT); strata 1 group vs 2+ groups;
hierarchical bootstrap (resample seeds, then molecules within seed and stratum), 2,000 reps, seed 2026;
DiD computed within 3 atom-count bins at the 1/3 and 2/3 quantiles of the 2+ molecules.

| Prediction | Result | Verdict |
|---|---|---|
| P-1 indole DiD > 0, CI above 0 | +0.045 [+0.021, +0.074] | HELD |
| P-2 DiD larger where Tier 8 R is smaller (ρ < 0) | ρ = **+0.49** | FAILED |
| P-3 indole 2+, EiG min-copy < GNNShap min-copy | −0.016 [−0.049, +0.013] | HELD on the point estimate only |
| P-4 peel AUROC ≥ 0.95 on separate copies in ≥ 9 of 11 patterns | **0 of 11** in all 4 cells | FAILED |

The failure that mattered: EiG does lose more than GNNShap on multi-copy molecules in all 6 groups, but the
loss runs the **wrong way** against Tier 8's redundancy index — indole is the most "any copy" model (R = 0.10)
and has the *smallest* DiD; PAINS has the largest R (0.38) and the largest DiD. So the mechanism story the
tier was built to test did not survive its own data.

**Added after the main run, not in the original plan:** an exploratory check of exactly-tied EiG scores
(6–24% of 2+ group molecules are all-tied; EiG's AUROC on those is 0.5 by construction), and the S1 AP column
the PLAN had promised but the first report code omitted.

**Discarded / corrected after review, same night (`a0d4f99d`):** a wrong Tier 8 r1 P1 figure; wording that
overstated what indole's R implies; a missing caveat that the Mutagenicity GIN/GINE/GCN rows explain the same
molecules and so are not independent; a missing caveat on what P-2 depends on. A smoke-test folder (one run of
each command into a scratch directory) was **deleted**, and no reported number comes from it.

## B. Tier 9 ranking follow-up (12-09 10:30)

Descriptive only, no prediction, no new runs — re-read of T1's per-molecule AUROCs.
Result: **the top method changes between strata in 4 of 6 groups** (EiG on 1-group molecules, GNNShap on 2+),
but it is separated on both sides only on PAINS. SubgraphX-fixed falls to last or tied-last on 2+ molecules in
every group (0.44–0.53). Written to `runs/rq1_tier9/ranking_by_stratum.md`.

## C. Tier 10 — planted-shortcut test of the agreement diagnostic (12-09 → 12-11)

**Design (registered 11:27, before any number):** plant one chlorine on each indole-positive molecule in
B-XAIC at rates p = 0, 0.25, 0.5, 0.75, 1.0, retrain 5 seeds each (25 units), and ask whether the agreement
diagnostic notices. S1 build/train, S2 reliance, S3 agreement, S4 explainer tables. Kill rule, registered:
**if P-1 and P-2 both fail, the agreement diagnostic is dropped from the paper.**

**Three PLAN addenda** (each a thing learned while setting up, written below the predictions, never over them):
1. the SubgraphX seed string `"t10|sx|<unit>|<mol>"`;
2. GNNShap needs Tier 5's CUDA build environment, compiled once before the GPU queue;
3. GNNShap measured at **12.45 s/molecule** on B-XAIC, so its C-set is the first 60 B-set molecules, and the
   GPU queue runs 8 workers.

### Machine problems, in order

- **First launch abandoned.** The GPU stage was killed before the GNNShap build environment was exported,
  leaving stale `FAILED` statuses. Relaunched with the environment in place; because `expl` resumes per
  molecule, the 60 already-stored GNNShap rows were skipped as done. No result came from the killed launch.
- **`pkill -9 -f "src.analysis.tier10"` killed my own ssh remote shell first** — the pattern matched the ssh
  command line — leaving 18 orphaned workers. Fixed with a pattern that cannot match itself:
  `pgrep -f "analysis[.]ti""er10"`, then `kill -9` on those pids. Verified 0 left.
- **Load average 302 with GPU 1 at 3%.** Ten CPU GNNExplainer workers were running at ~250% CPU and ~82
  threads each: 18 default-threaded torch workers on 28 CPUs. Fixed by capping
  `OMP_NUM_THREADS/MKL_NUM_THREADS/OPENBLAS_NUM_THREADS=2` in `scripts/tier10_run.sh`, committed (`cd8000cd`)
  **before** the relaunch. Load fell to 110 and the whole chain finished in about 3 hours (~16:00 on 12-09).
- **Local python has no torch/scipy** — `python -m src.analysis.tier10_per_unit` failed locally with
  `ModuleNotFoundError: No module named 'torch'`. Ran it on ada instead, which is the established pattern.

Compute finished 12-09 ~16:00; the write-up and commits landed 12-11 17:17–17:21.

### Results — 356 jobs, 0 failures

| | Prediction | Result |
|---|---|---|
| P-1 | median agreement (R2) > 0.3 at p=0 **and** ≤ 0 at p=1 | **FAILED** — +0.714 at p=0 **and** +0.714 at p=1 |
| P-2 | Spearman of p against agreement over 25 units < 0, CI below 0 | **FAILED** — ρ = +0.039, CI [−0.562, +0.548] |
| P-3 | at p=1, halogen reliance (R2) > indole reliance in ≥ 4 of 5 seeds | **HELD** — 5 of 5 |
| P-4 | at p=0.5, EiG all-tied share higher with the halogen | **FAILED** — 0.000 vs 0.000 |

**The kill rule fired: the agreement diagnostic is dropped from the paper.**

Supporting numbers: planting succeeded on 18,403/18,403 positives (18,381 outside the indole match, 22 inside,
0 failures); natural halogen already in 0.591 of negatives and 0.504 of positives, so the planted atom is a
**redundant** shortcut, never a replacing one — forced by the design, since B-XAIC's label *is* the indole
match; test accuracy flat at ≈0.9986 and AUROC 1.0000 across all five variants; halogen R2 reliance rises
+0.443 → +8.641 while indole R2 stays +3.3…+5.9 (so the models **do** pick the shortcut up); EiG GEA−null
0.539 → 0.433 and Fid+−Fid− 0.697 → 0.541 at p=1 — **both sides fall together**, which is exactly why the
rank correlation survives and the diagnostic sees nothing; R3 median 0.321 → −0.679.

### Written then discarded, or corrected, in the Tier 10 FINAL_REPORT (`3ba9efd8`)

Claims cut as untested mechanism:
- "the failure is diagnosed, not just observed";
- "which no amount of planted shortcut disturbs";
- "consistent with attribution shifting onto the halogen".

Claims qualified rather than cut:
- "R3 collapses" → R3 is noisy at baseline (2 of 5 p0 seeds already negative);
- "the reliance test does detect it" → only under R2; halogen **R1** is below its null at p25–p75.

Numbers corrected:
- EiG all-tied share "0.000 in 24 of 25 units" → **23 of 25**, with two p75 units at one tied molecule each
  (checked directly: `S4/t10_p75_s3.npz` and the `s4` table each give 1/150);
- "20 of 20 cells" → **50 seed values in 10 cells**;
- an unverifiable "this repeats what Tier 4 found" → replaced by a claim provable from my own p0 control.
  Tier 4's L1 has no indole-reliance row at all, and Tier 8's indole R = 0.10 is a different quantity.

Added at the same time: `src/analysis/tier10_per_unit.py` and `runs/rq1_tier10/S2_per_unit.txt`, the per-unit
numbers behind S2's per-unit signs (variant × seed, indole/halogen, R1/R2).

## D. R1 reconciliation, Tier 3 vs Tier 10 (12-11 17:38–17:54)

**Your question:** Tier 3 has indole ground truth beating random on Fid+ under R1 (+0.369, 5/5 seeds).
Tier 10 p0 has indole R1 reliance negative in 22 of 25 units (−1.068). Which difference flips the sign —
the model, the units, or the null?

**Method:** one implementation (`src/analysis/tier10_r1_reconcile.py`) scores both families so each axis moves
on its own. Reanalysis only: stored checkpoints, stored data, forward passes, 20 null draws, R1 only.

**Implementation check passed** against the stored Part G arrays that produced Tier 3's published table:
conn/prob +0.370 vs +0.369 stored, conn/margin +6.504 vs +6.486, node/prob +0.023 vs +0.023,
node/margin −1.481 vs −1.486; and `t10_p0_s0` margin/node −1.41 here vs −1.54 stored (nulls redrawn, so only
draw noise separates them).

**The factorial** (mask − null, mean over molecules then 5 seeds):

| family / molecules | node, prob | conn, prob | node, margin | conn, margin |
|---|---|---|---|---|
| Tier 10 p0, B-set, merged *(as published)* | +0.036 | +0.340 | **−1.053** | +5.554 |
| Tier 10 p0, B-set, per-component | +0.000 | +0.328 | −1.642 | +5.457 |
| Tier 3 ckpt, all GT test molecules, merged | +0.054 | +0.392 | −0.964 | +6.848 |
| Tier 3 ckpt, per-component *(as published)* | +0.023 | **+0.370** | −1.481 | +6.504 |
| Tier 3 ckpt, ≤ 40 atoms, merged | +0.035 | +0.350 | −1.220 | +5.859 |

**Answer: of the three candidates, two flip the sign and the model is not one of them.** Null (random-node →
random-connected) takes it from −1.053 to +5.554; units (margin → probability) take it from −1.053 to +0.036,
positive in 5/5 seeds. The value is negative only when random-node and margin are combined. Random-connected
is positive in 5/5 seeds in all 10 conn cells.

Also measured: absolute Fid+ levels (Tier 10 p0 mask/node/conn = 0.987/0.951/0.647 prob and
18.09/19.14/12.54 margin; Tier 3 = 0.992/0.939/0.600 and 18.74/19.70/11.89).

### Written then rewritten in `R1_reconcile.md`

- **The first verdict was wrong by omission.** I had bolded "The null flips the sign. Neither the model nor the
  molecule set does." That answers only part of the question you asked — **units flip it too**. Rewritten to
  "Of the three candidates — model, units, null — two flip the sign and the model is not one of them", with the
  explicit "negative only when random-node and margin are combined".
- **A mislabelled attribution row.** The row "molecules only (Tier 3 ckpt, ≤ 40 atoms)" also changed the model,
  so it was not a molecules-only change. Relabelled in the code and in the report, and `report` re-run.
- **A contradiction left standing between two files.** The reconciliation said "nothing in S2 or the Tier 10
  FINAL_REPORT changes", while FINAL_REPORT called the negative R1 reliance "a property of these models".
  A pointer sentence was added to FINAL_REPORT so the two documents agree.
- **An untested mechanism asserted in a "Why" section** — that the random-node null is a weaker comparator
  because deleting a scattered atom set shatters the graph. Rather than keep the assertion, I **measured** it
  (the `frag` command, model-free): components left after deletion are 2.21 (Tier 10) / 2.19 (Tier 3) for the
  mask, **5.31 / 5.53** for a random-node set, 2.56 / 2.62 for a random-connected set; the mask is a single
  component in 96% of molecules (mean 1.04 over 750 + 1,800 molecule-units). The residual claim was softened
  to what that measurement supports — which is why Tier 11 J3 exists at all.

## E. ada connection check (12-30 15:14, status question only)

ssh connects key-based; host up 601 days; both V100s idle (0 MiB, 0%); load 14.9 from other users;
`~/rq1-faithfulness-gap` present; `/home` 41% used, 1.1 TB free. No action taken.

## F. Tier 11 — PLAN only (12-30 15:58). **Nothing has run.**

Your instruction was to write `runs/rq1_tier11/PLAN.md` first and stop for review. That is the state:
one file, committed `ab073aa8`, pushed. No Tier 11 code exists yet.

### Measured before the plan, recorded in its §0

- **0.1 — the decisive check. `rings-count` is a count threshold, not an OR.** The label comes straight from
  the dataset column (`src/data/bxaic.py:127`); checked against RDKit on the first 4,000 SDF records through
  the loader's own sanitize path: label = 1 **iff** the molecule has ≥ 5 rings, perfectly separated
  (2,384 records with ≤ 4 rings all 0; 1,616 with ≥ 5 all 1). `rings-max` is "largest ring ≥ 7".
  Each annotated ring system genuinely moves the count across the threshold, so the WOMBAT OR-mechanism does
  not apply — **this fixed the direction of J1's predictions to the non-failure.**
- **0.2 — test-split structure.** On the native 5,000-molecule `split_0` test set: 1,503 positives, all with
  non-empty masks; median 37 atoms; **mask median 27 atoms = 74% of the molecule**; components mean 2.74
  (1 group 18.2%, 2+ 81.8%, 3+ 46.8%); 960 at ≤ 40 atoms. Noted in the plan: trained units use the 70/15/15
  `run_split` (7,500 test molecules), so per-seed counts will differ from these.
- **0.3 — what B-XAIC `X` carries.** Node mask only, and the masks are **single atoms** (mean 1.00); 42.6% of
  test positives have 2+ of them. "Multi-group" there means several one-atom annotations, not motif copies —
  so X was **demoted from a planned repeat to an exploratory extension with no prediction** (§1.7).
- **0.4 — J2 family mask sizes** (from the stored Part G arrays): PAINS 9.35 atoms / 1.04 masks,
  indole 9.32 / 1.04, MUTAG-GT 2.91 / 1.55, Mutagenicity ×4 2.03 / 1.79, X 1.00 / 1.80, P 1.00 / 1.26.
  **For a one-atom mask a connected null is the random-node null** — the rule is vacuous there, which is why
  P-6 covers only the six real families and P-7 was written to make the mechanism falsifiable.
- **0.5–0.6 — costs and comparators carried over:** GNNShap 12.45 s/molecule (Tier 10, not Tier 5's 1.57 s);
  SubgraphX cost; checkpoint inventory on ada (5 PAINS, 20 Mutagenicity, MUTAG-GT seeds 0–4 in `runs/prio`
  and 5–9 under `runs/rq1_followups/phase1/`, reachable through `followups_phase2b.fid_units()`);
  only `tier8_wombat.OcclusionWB` exists, so J1 must add the trained-model occlusion analogue in margin space;
  Tier 8 R comparators (indole 0.10, PAINS 0.38, Mutagenicity 0.26–0.31).

### Registered predictions (not yet tested)

- **J1** — P-1 merged AUROC ≥ 0.70 on 2+ group molecules for occlusion and EiG, CI above 0.5;
  P-2 min-copy ≥ 0.60 for both, CI above 0.5; P-3 EiG all-tied share ≤ 0.05 on 2+;
  P-4 DiD ≤ 0 or CI including 0 (Tier 9's indole +0.045 does **not** reproduce on a threshold task).
  **Kill rule J1:** if P-1 or P-2 fails, the OR/redundancy explanation of the copy split is dropped and
  Tier 9 is reported as "multi-group molecules are harder", mechanism removed.
- **J2** — P-5 reproduction of the connected null (5/5 positive for PAINS and the four Mutagenicity models,
  10/10 negative for MUTAG-GT per Tier 3's −0.239); P-6 node-minus-conn gap > 0 in every family and both
  spaces; P-7 that gap larger for PAINS (9.35-atom mask) than for any family with mean mask < 4 atoms,
  in margin space.
- **J3** — P-8 within-molecule fragment slope > 0 with CI above 0; P-9 the same after adjusting for mask
  overlap. **Kill rule J3 (your wording):** if margin cost does not track fragment count once size is held
  fixed, the fragmentation explanation is dropped and the existing caveat stands as the final word.

### Open item found after the PLAN was written

**`tmux` is not installed on ada** (`bash: tmux: command not found`). The plan's "start J1 under tmux" has to
become the pattern every earlier tier used — `setsid nohup … &` with per-stage logs, which survives the ssh
session the same way. This is a one-line change to §4 and does not touch any prediction.

## G. Consolidated list of what was discarded, abandoned or superseded

1. Tier 9's P-2 mechanism (DiD tracks the redundancy index) — **failed on its own data**, ρ = +0.49.
2. Tier 9's smoke-test output folder — deleted; no number came from it.
3. Four Tier 9 FINAL_REPORT statements — corrected or caveated after review.
4. Tier 10's first GPU launch — killed and relaunched; no result taken from it.
5. The self-matching `pkill` pattern — replaced.
6. Default torch thread counts on ada — capped to 2 per worker.
7. **The agreement diagnostic itself — dropped from the paper** by the kill rule registered before any number.
8. Three Tier 10 mechanism claims — cut; two more qualified; three numeric claims corrected.
9. The first R1 reconciliation verdict — rewritten because it named only the null, not the units.
10. One R1 attribution row label — it changed two things, not one.
11. The asserted fragmentation mechanism — replaced by a measurement, and the residual claim softened.
12. A planned Tier 11 repeat on B-XAIC `X` — demoted to exploratory with no prediction, because its masks are
    single atoms.
13. Tier 11's "under tmux" — to be replaced by `setsid nohup` (not yet edited; waiting on your review).

## H. State at the end of the session (12-31 00:47)

- Working tree clean, everything pushed; HEAD = `ab073aa8`.
- **Nothing of mine is running** — no `src.analysis.*` process on ada, no local job. GPU 1 free (0 MiB, 0%);
  GPU 0 at 1,038 MiB / 13% and load 15.4 both belong to another user.
- Tier 9, Tier 10 and the R1 reconciliation are complete, with `FINAL_REPORT.md` and `DONE` where the house
  style requires them.
- Tier 11 is at PLAN only, awaiting your review before any code is written or any job starts.
