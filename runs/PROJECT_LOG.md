# RQ1 project log — the whole chat, 2026-09-03 to 2026-12-31

Every piece of work in this conversation, in order: what was asked, what ran, what came out, and
**what was later withdrawn, corrected or abandoned**. The chat is one continuous session
(25,724 records, 190 messages from me, 9 context compactions) covering Phase 1 through Tier 11.
257 commits, `477a22f3` (initial scaffold) to `ab073aa8` (Tier 11 plan).

This is a notebook. The citable numbers live in each tier's `FINAL_REPORT.md`; the December
stretch has a finer-grained record in [SESSION_LOG_2026-12.md](SESSION_LOG_2026-12.md).

Dates are IST. "Discarded" is marked **[DROPPED]**, corrections **[FIXED]**, failed predictions
**FAILED**.

---

## Standing rules, as they accumulated

| Rule | From |
|---|---|
| No paper `.tex` file is edited | Oct 19, every task since |
| No earlier result is overwritten; each tier writes its own `runs/` folder | Oct 19 |
| Code is committed **before** it runs | Oct 26 |
| Predictions registered in `PLAN.md` before any number, never edited afterwards (changes go in dated addenda) | Oct 19 |
| GPU 1 only on ada; GPU 0 left free for other users | Sep 14 |
| Push after each item and at the end | Oct 28 |
| Failures are reported as failures; wording stays simple | Oct 19 |
| A status question gets only that question answered | Nov 18 |
| ada has no git and no internet — sync by `scp`, python is `$HOME/.conda/envs/rq1/bin/python` | Dec 9 |

Verified at the end of the session: **no `.tex` file was ever changed, and no earlier result file was
overwritten.**

---

## Phase 1 — setup (Sep 3)

- `requirements.txt` had `chemprop>=2.0`, which does not exist on PyPI (ceiling 1.6.1) → fixed to `>=1.6`,
  install run clean in the `rq1-faithfulness` conda env.
- DIG's default dependencies pull in `pyscf` (quantum chemistry, Windows source-only) → installed with
  `--no-deps`, only SubgraphX's real runtime imports added. **[DROPPED]** DIG as a full dependency.

## Phase 2 — models (Sep 3)

- Five datasets pulled and sanity-checked: MUTAG (PyG TUDataset, 188), GraphXAI-GT MUTAG, BBBP (2,039),
  Tox21 SR-p53, B-XAIC indole.
- MUTAG 10-fold CV **87.3% ± 7.5%** (passed the bar). GraphXAI MUTAG ground truth verified:
  **272 NO2 + 19 NH2** motifs.
- **[DROPPED] Chemprop as the base model and as a runtime dependency** — spec v4 switched to a PyG-native
  D-MPNN (Yang et al. 2019). Chemprop kept only as an informal accuracy cross-check, then not used.
- B-XAIC "indole" made an explicit choice of starting task, matching how SR-p53 was chosen for Tox21.
- Compute: the four CPU training jobs were left to finish, then torch CPU-only (2.14.0+cpu) was replaced
  with a CUDA build for the laptop's RTX 3050 Ti (4 GB, driver CUDA 13.4), and all five Phase-2 jobs
  re-ran on GPU.

## Phase 3 — the masking sweep (Sep 3 – Sep 9)

Three explainers (GNNExplainer and PGExplainer through PyG's `Explainer` API, SubgraphX through DIG)
scored under three hiding rules, in the locked build order **R3 → R2 → R1**, on all five datasets.

| Step | Dataset | Note |
|---|---|---|
| 1 | mutag_graphxai | first R3 run; SubgraphX rollout 10 |
| 2 | MUTAG (plain) | same 188 molecules, no GT → Fid/GEF only |
| 3 | BBBP | bigger and more diverse; R3 vacuity did replicate |
| 4 | Tox21 SR-p53 | 6.3% positive; stratified subsample |
| 5 | B-XAIC indole | node+edge GT, so GEA too; ~30 molecules |

- **SubgraphX rollout 10 → 20**: run as a separate result, not an overwrite. GEA moved enough to call
  rollout 10 under-searched, so **rollout 20 became the locked config**.
- **[FIXED]** a bug in the masking metric calculation (`628b5897`).
- **[FIXED]** `gef.py` clamps the softmax before the log — near-perfect models were producing NaN GEF.
- **[FIXED]** `run_phase3`'s sanity check now warns instead of asserting on a degenerate explainer, and
  records `explainer_health` in the JSON, so a bad unit is recorded rather than killing the run.
- Molecule 13's empty PGExplainer explanation was checked for distorting the means, and reported separately.
- R2 (zero-fill) and then R1 (hard removal) were implemented with their edge cases stated up front:
  emptied graph, single-node remainder, and disconnection into components.
- Output: findings **F1–F8**, with paired Wilcoxon + Holm throughout.

## Scale-out to ada (Sep 9 – Sep 10)

- ada reached first through MobaXterm, then directly by ssh config. No conda on it at that point
  (only `module anaconda3`, `cuda-11.0`); the `rq1` env was built there, `pip install --no-cache-dir`
  under nohup after a first attempt stalled.
- **Tox21 all 12 endpoints + B-XAIC 4 tasks** on 2× V100 (torch 2.6+cu118), with `scripts/rerun.sh` for
  crashed endpoints. Findings **F9–F13**; spec bumped v4 → v5.
- Recorded limitation: core Phase 3 ran torch 2.14+cu130 on the laptop, scale-out 2.6+cu118 on ada —
  comparable, not bit-identical.
- **F10 revised**: 4 "collapsed" endpoints plus 2 controls × 5 seeds showed **PGExplainer collapse is seed
  noise, not a property of those endpoints**.

## The ground-truth audit (Sep 10)

- **MUTAG identity.** The GraphXAI paper describes 1,768 graphs with five toxicophores; ours was the
  188-graph TUDataset with NO2+NH2 only. Confirmed, and the missing three toxicophore types quantified —
  this is what later became the Mutagenicity experiment (Oct 7).
- **GEA definition.** The paper's GEA is a **max of Jaccard over a set** of valid ground truths, not a
  single Jaccard. `gea.py` took one mask → corrected to max-over-set.
- **F14**: GEA binarization sensitivity, mean-threshold vs top-k = 0.25, with mean mask size per
  binarization — showing directly how much GEA had been tracking mask size.

## Priority scale-up sweep (Sep 14 – Sep 23)

Scope was set from measured cost on the V100, not extrapolation: SubgraphX timed on 20 molecules first,
then P1 = B-XAIC 4 tasks × 5 seeds (~300–400 molecules each, stratified so GEA sees hundreds of positives
rather than 13), P2 = MUTAG-GT full 188 graphs, P3 = Tox21 12 endpoints × 5 seeds. `tqdm` added to the long
loops; `--max-nodes 60/80` with the exclusion percentage recorded as a sampling limitation.

- **P2 split-membership check**: GEA reported three ways (all 188 / test-only / train-only) rather than
  assumed. They matched in 5/5 seeds → the full-188 pool was justified and said so.

### The significance corrections — the hardest stretch of the project

- **[FIXED, major]** F3's 5-seed pooled test (n = 940) was **pseudo-replicated** — 188 molecules × 5 seeds
  are not independent. The pooled p-values were withdrawn and replaced by (1) per-seed tests (n = 188 each,
  report all five) and (2) a seed-level test on the 5 per-seed means. **The same correction was then applied
  everywhere pooling had been used.**
- **Random baselines added** — the anchor the work had been missing: random-node and random-edge at matched
  top-k. **F15**: SubgraphX is **at or below chance** on mutag_graphxai. **F16**: on B-XAIC it beats random
  **20/20 units, zero exceptions**. **F17**: Tox21.
- **[FIXED]** the F15–F17 bottom line contradicted its own tables ("SX is the only explainer that ever clears
  random") → rewritten: GNN clears random on both GT datasets, SX clears it on B-XAIC only.
- B-XAIC task **X flagged as a trivial-recoverability risk** (GT ≈ 2 atoms, so a 7-atom random mask can cover
  it by luck), then resolved by running PAINS and X to 5/5 seeds.
- **F17-REVISION**: full 5-seed Tox21 sweep (60 units) put the PGExplainer collapse rate as high as **40%**.
- **F11-REVISION** (urgent, seed-aware): **confirmed, not withdrawn**. **F9-REVISION**: major correction.
  **F12-REVISION**: confirmed. Then a pooling/single-seed audit across F1–F17, which also recorded that
  MUTAG-std and BBBP were never multi-seeded.
- **F10-MECHANISM**: decoupling the model seed from the PGExplainer MLP seed **refuted the pure-seed
  hypothesis** — the same checkpoint collapsed under two unrelated explainer inits, so the failure tracks
  model weights.
- **Model seed decoupled from explainer seed** for all later work, with the existing coupling recorded as a
  confound rather than quietly fixed.
- **Connectivity-matched null (RandConn)** added — the fair null for SubgraphX, which only ever proposes
  connected subgraphs. This null is the one that matters again in Tier 10's R1 reconciliation, three months later.
- **Decoupled-protocol verification** on mutag_graphxai (5 units, ~14 h): F15 5/5, F3-v2 5/5, collapse rate
  unchanged — all three held.
- **CONSOLIDATED CURRENT-NUMBERS TABLE** with a **do-not-cite list** — the explicit record of which numbers
  had been superseded.
- A one-page framing memo (Sep 23): the headline moved from "the metrics disagree" to **explainer
  reliability**, with the metrics work as supporting evidence.

## Cleanup and figures (Sep 25 – Sep 29)

- **[FIXED]** F3's write-up had called the PG-vs-SX 3/5 split "genuine closeness between two signals".
  Restated: SX is below a fair null and PG is near coin-flip, so **two near-chance quantities swapping order
  is what noise looks like**, not a separate finding.
- Data gaps closed: the baseline scripts now **persist per-molecule arrays by default** instead of printing
  aggregates, and a consolidated collapse table was built (85 coupled units + 5 decoupled).
- **[FIXED]** collapse count **3/20 → 2/20** on B-XAIC: the spec prose was wrong, the CSV was right.
- **F18** promoted to its own finding: PGExplainer on X seed 4 produced a **structurally valid mask**
  (0/400 degenerate, non-constant, passes any health screen) that scored **significantly below its random
  baseline** (GEA 0.030, p = 3.7e-09) — a failure mode the degeneracy check cannot see.
- Three headline figures drawn **from saved data only**, then revised: per-seed means overlaid on each box,
  the connectivity-matched null added as a second band, and the collapsed PG seed annotated and kept in.

## Read-only pulls for the draft (Oct 5)

F8 per-seed agreement (5 of 30 cells), per-seed R3 noise domination and the R3→R2 GEF jump, and the F18
denominator (**75 as written vs 72 eligible** → corrected). Checkpoint test accuracy and AUROC reported for
every explained unit.

---

## GraphXAI Mutagenicity — the third GT dataset (Oct 7 – Oct 8)

The dataset the Sep 10 audit pointed at: GraphXAI's own 1,768-graph, five-toxicophore benchmark, with its
max-over-set GEA. Written to `runs/mutagenicity/`, nothing existing touched. Steps 1–2 ran, then **stopped
and reported** before anything at scale, as asked.

- Predictions pre-registered (`c39397bd`), then **prediction 2 revised before Step 3** and the scoring rules
  fixed **before** results, with an oracle ceiling added.
- **Label polarity:** GraphXAI's filter keeps label 1 = toxicophore present. Checked independently against the
  TUDataset readme, prevalence by class (53.0% vs 33.1%) and GraphXAI's own docs. **[DROPPED]** the
  polarity-corrected 2,569-graph set — in both sets the label is a function of toxicophore presence, so it
  would have doubled the cost without adding a regime. Recorded as a described choice, not a bug.
- 5-seed decoupled results (Steps 3–4), then exploratory follow-ups: PGExplainer's below-random masks on
  seeds 0–2 (near-collapse vs structurally-valid-but-wrong), normalised GEA, a **null-matching audit** (which
  mask size each null was matched to — one shared RandNode value per seed cannot be matched to each
  explainer's own size), matched-budget direction counts with 20 draws per molecule, edge-level GEA, and
  SubgraphX vs size-matched RandConn on PAINS, X and P (5/5 seeds each).

## Mutagenicity 5-fold CV (Oct 9 – Oct 10)

Every one of the 1,768 graphs explained **exactly once, by a model that never saw it**. Written to
`runs/mutagenicity_cv/`, separate from `runs/mutagenicity/`.

- Design, registered predictions and **the report script** all committed before any fold finished.
- Folds 1–4 launched alongside fold 0 on GPU 1, with per-fold caching so a fold can resume after a crash,
  and a one-hour checkpoint report with a revised finish time and an explicit stop rule if the total went
  over 24 h.
- **All three registered predictions held.**

## Architectures: GIN, GINE, GCN (Oct 10 – Oct 14)

- **The accuracy bar was checked before anything was explained.** GIN on Mutagenicity: seed 3 AUROC 0.9709
  against a registered bar of 0.98; MUTAG-GT 10-fold 0.814 / 0.894 against 0.83 / 0.90.
- Outcome, written as a dated amendment **before scoring**: Mutagenicity explained with the bar amended to
  AUROC ≥ 0.97, **MUTAG-GT not explained for GIN**, and **[DROPPED] prediction (c)**. The GIN config was not
  retrained to meet the bar.
- The run was then **held** on request and committed as "code and accuracy results, not explained"
  (`a6e528ac`), and resumed two days later once ada was reachable — with SubgraphX re-timed on 20 molecules
  first and a stop rule if the projection exceeded 24 h.
- **GIN results: (b) and (d) held, (a) did not.** GINE (param-matched to the D-MPNN, ~280k) and GCN
  (hidden 300) followed with their own registered predictions; results Oct 14.

## Library-source checks (Oct 11 – Oct 12)

- How explainer toolkits actually hide the non-explanation part when computing fidelity — read from the
  installed source, with file, function and line quoted, rather than from recollection.
- **The GEF discrepancy, documented:** GraphXAI's `metrics_graph.py:192` zeroes the **top-k** nodes (the
  explanation) despite a comment saying the opposite; our `gef.py` follows `formal/metrics.py`
  `graph_exp_faith` (explanation kept, rest zeroed) and the paper's definition; and the KL argument order is
  `KL(f(E) || f(G))`, which the spec's notation had **reversed**. Recorded in the docstring and the spec —
  **comments and spec text only, no code and no results changed**.

## Figures (Oct 16 – Oct 18)

`figures/figures.py` checked and corrected, colour version added, re-run and committed.

## Reliance (Part A) and logit fidelity (Part B) (Oct 19)

The reliance test that every later tier uses: margin `m = logit_c − logit_other`, GT mask removed under R1
and R2, against size-matched nulls.

- **Validation history, in order:** a first amendment scoped to SubgraphX on MUTAG and BBBP (stored values
  written before the Sep 9 torch reinstall; tie order in 0/1 masks is build-dependent) → **[DROPPED] and
  replaced** by one general rule for all units: a stored-vs-recomputed mismatch is accepted **only** where a
  tie at the selection boundary can be shown for that molecule, with unit, molecule, values and tie width
  logged; any unexplained mismatch stops the run. The registered predictions A1, A2, B1 did not change.
- **[FIXED]** a driver bug: the first launch wrote no unit list, so **it validated nothing**. Caught and
  re-run (`0b190bcb`).
- Stored MUTAG/BBBP SubgraphX values were never overwritten; recomputations went to new files, with a
  5-tie-order sensitivity check reported next to them.

## RQ1 follow-ups, Phases 1–3 (Oct 19 – Oct 21)

- **P4 did not hold → Phase 2 was STOPPED**, the failure recorded in `PLAN.md`, and **the prediction was not
  edited** (`48202e7a`, `d7f9bcee`).
- Phase 1 then scored **three ways** instead of one: (a) current torch order, (b) **random tie-break, 20 seeded
  orders per molecule, averaged — made the primary**, (c) mean-threshold cut. **[DROPPED]** the atom-index tie
  rule as primary: atom order follows the input file, so it is not neutral.
- **P1, P2, P3 held** on MUTAG-GT with 10 seeds. Phase 2b extended the random-tie robustness check to every
  stored top-k SubgraphX and PGExplainer result; Phase 3 diagnosed the PGExplainer collapse.

## Final export (Oct 21 – Oct 22)

Re-scoring only, from cached explanations: the cause of the MUTAG-GT PGExplainer mismatch, random-tie tables
(a)–(f), final figures. Then the architecture run JSONs committed, ada's copies brought back in line with the
repo so no run could pick up an old file, and — **[DROPPED]** putting checkpoints in git — one
`rq1_checkpoints_2026-10-22.tar.gz` with `SHA256SUMS.txt` kept on ada instead.

---

## Tier 1 revision — T1–T6 (Oct 26 – Oct 28)

The advisor tool was turned on at the start of this tier (Oct 26) and reviewed every report from here on.

- **T6**: the GCN negative null drop is **real, not a bug**.
- **T4**: PGExplainer collapse investigated properly. **[DROPPED]** the registered absolute rule
  `std < 1e-6` — MUTAG-GT masks sit at ~1e-21 but are still **ordered**, so the rule cannot count anything;
  its output was kept only as a record and **replaced, in a dated addendum, by a logit-based definition**
  (no ordering in the float64 pre-sigmoid logits).
- Result: **collapse is saturation in 35 of 36 units** — high saturation for the D-MPNN, low for GIN/GINE/GCN
  — with 2 units truly degenerate. **P-T4 did not hold** under the registered float32 rule (23/24 → 22/24 →
  23/24); the completion run with exact logits left **0 undetermined**.
- **T1** oracle test of the hiding rules: P-T1a held, P-T1b held (25 vs 24 of 25), P-T1c held (16/36 cells).
  **T5** sufficiency: held (R1: 5/5 Mutagenicity and every B-XAIC task, 9/10 MUTAG-GT). **T2** rankings: held
  at the threshold (median tau +1/3). **T3**: hierarchical-bootstrap effect sizes, GCN SubgraphX skew, Tox21 TOST.
- **[FIXED]** three driver faults in this tier: CPU oversubscription made the pass driver 10× slower (one
  thread per worker from then on — the first appearance of the problem that returns in Tier 10), a 5-seed
  table scored with a 10-seed list, and a stale re-run cache that let training be skipped.

## Tier 2 — H, G, R, S, M (Oct 28 – Nov 2)

~100 h estimated, run in the approved order without waiting between items.

| Item | What | Outcome |
|---|---|---|
| H | heuristic baselines (heteroatom, degree) | **P-H1 held**, **P-H2 held** (hetero 0.352 ≥ PG 0.118) |
| G | gradient methods (Saliency, IG, IxG) | **P-G1 held** (IG +0.373 [+0.344, +0.401] over random-node) |
| R | randomised-model check | **P-R1 FAILED** — only 9/20 cells within ±0.05 of random-node; Saliency, IG and head-randomised SubgraphX stay above random |
| S | fixed SubgraphX budget; rollout/sample sensitivity | **P-S1 held** (8/8 valid groups), **P-S2 held** (rollout 100 vs 20: +0.027 / +0.003) |
| M | 10 seeds instead of 5 | **P-M1 held** — CI category unchanged in all 10 cells |

- **The IG completeness check failed on 1 of 50 units** (Mutagenicity GINE s4, median error 0.073 > 0.05).
  Diagnosed: 100 steps brings it to 0.022 and leaves IG's GEA unchanged (0.212 → 0.214). Decision: **keep 50
  steps**, record the failure and the step table in the PLAN, no recompute. The run was stopped before item R
  until that decision was made.
- R's re-score afterwards made the **full** reset the main sanity check (a head-only reset keeps the trained
  encoder, so above-random scores there are expected), added `GEA(trained) − GEA(full reset)` with bootstrap
  CI, and showed the PGExplainer indole sign flip persists under logit ranking (Spearman −0.754).
  **P-R1 stayed failed.**
- **[FIXED]** two queue bugs: the runner kept only the first word of each command, and an empty MUTAG-GT list
  crashed the interleaver; the chain was then made to stop on a bad job list instead of running the scoring stage.

## Tier 3 — E, F, X (Nov 2 – Nov 3)

- **[DROPPED] P-E1 and P-E2, withdrawn before any number was computed — the premise was wrong**: the D-MPNN
  also applies the edge mask at every step. Item E was re-run as exploratory with no prediction, and the
  withdrawal written into the PLAN with its reason.
- **[FIXED]** all 60 E jobs crashed at model set-up with no output: the mask wrappers must keep the name
  `explain_message`, which PyG's `Inspector` looks up by name. After the fix, the restart check matched
  unmodified PyG exactly (0.0 difference on all four models) with a fractional mask.
- **F** (fine-tune a copy on random masks): **P-F1 held**; **P-F2 FAILED on a tie** — median tau Fid+ was
  +0.33 for F and +0.33 for R2, and the registered rule counted a tie as a failure.
- **X**: Fid+/Fid− under R1–R3 for the item-M seeds 5–9 and the item-R models; new Fig 1 (`fig1_v2`).
- 210 jobs, 0 failed.

## Tier 4 — settle the limits, L1–L7 + M1–M2 (Nov 4 – Nov 15)

| Item | Outcome |
|---|---|
| L1 MUTAG-GT test-only re-score | **P-L1 held** |
| L3 PGExplainer saturation split | **P-L3 FAILED** |
| L4 MUTAG-GT aromatic scaffold test | **P-L4 FAILED** |
| L5 deterministic PGExplainer repeats | **P-L5 held** |
| L7 re-tuned drifted fine-tuned copies | item F re-scored |
| L2 BBBP 5 seeds | exploratory, no prediction |
| L6 SubgraphX stability | no prediction |
| M1 GIN/GINE/GCN on indole and PAINS | **P-M1 FAILED** |
| M2 PAINS D-MPNN, 10 seeds | **P-M2 held** |

- TOST re-labelled with **four** labels instead of three (different / small but real / equivalent /
  undecided) — re-labelling of stored numbers only.
- **[FIXED]** after review: a sign-change claim in L1 and the GINE logit attribution in L5; caveats added on
  M1's ordering and the L7 rows. The GINE PGExplainer contradiction was resolved in favour of the stored run —
  deterministic repeats give −0.070 [−0.114, −0.011], and the single run that disagreed was Tier 3's E "all" re-run.

## Tier 5 — newer explainers, N0–N4 (Nov 15 – Nov 18)

EiG-Search, GNNShap, SAME and GStarX brought in next to the old methods.

| Item | Outcome |
|---|---|
| N0 integration + scale rule | done; addendum before any GEA number |
| N4 combinations from cached scores | **P-N5 FAILED** |
| N1 new explainers vs old | **P-N1 HELD, P-N2 FAILED, P-N3 FAILED** |
| N2 full-reset sanity check | **P-N4 FAILED** |
| N3 run-to-run stability | **the registered EiG determinism check FAILED** — not bitwise identical |

- Integration fixes, all wrapper-only: a `colorlog` shim for GNNShap, GNNShap's wrapper corrected to use the
  solver's return value with an `nsamples` cap, and a GStarX device fix for PyG 2.8's `sample_subgraph`.
- **[FIXED]** all 13 cross jobs failed silently because cells were passed as `dataset|arch` and the shell read
  `|` as a pipe → changed to `dataset__arch`.
- Follow-ups F1–F6 on request: stability in the Tier 4 format, `fig1_v3`, a summary table (above random? /
  above best trivial rule? / passes sanity check? / stable? / seconds per molecule), EiG's own mask size, and
  EiG's Fid and GEA rankings. SubgraphX-fixed timings were taken from its registered runs rather than estimated.

## Tier 6 — what the methods actually pick (Nov 19 – Nov 24)

- **T1**: aromatic share of chosen atoms minus random-connected, 10 seeds (GStarX and SAME seeds 5–9 new).
- **T2**: **P-T2 FAILED, 0 of 6 cells** — EiG and GNNShap do **not** move above random once the rings are
  unavailable, neither on the no-aromatic molecules nor with the scaffold hidden under R1/R2.
- **T3**: full-reset sanity check, 16/16 pass (reset checkpoints kept on ada only).
- **T4**: seconds per molecule for GNNExplainer, PGExplainer (training and inference separately), Saliency,
  IG, IxG, with a load check against N1.
- Addendum items: **T5** what the chosen top-25% atoms are on MUTAG-GT (GT / aromatic non-GT / other non-GT by
  element) — because EiG is below random on GEA but not ring-biased, so what it picks instead had to be
  looked at; and **T6**, a group test on scaffold-hidden graphs, which found **the model does not need the
  nitro/amino group more than random sets** of the same size.

## Tier 7 — does ranking agreement track reliance? (Dec 8)

- **T1**: Kendall tau between the Fid+ ranking and the GEA ranking per unit, correlated with the Tier 4
  reliance gap. **P-T1 FAILED** — predicted group-level rho > 0.4, measured **+0.10 (R1), +0.31 (R2),
  +0.18 (R3)** over 85 units / 13 groups.
- **T2**: Fid+/Fid− vs random-node on full-reset models for every explainer × rule (R1/R2/R3/F), 40 cells per
  metric-rule-space.
- **[FIXED]** the Part A identity check failed **as worded** — float32 GPU noise, not a bitwise match. A dated
  addendum changed it to report the size of the difference and not stop the run.
- **[FIXED]** after review: the worse-than-random cells listed explicitly, EiG/GNNShap scoped by rule, the
  GEA comparison stated exactly, unit-level rho given without MUTAG-GT, and both check values shown.

## Tier 8 — WOMBAT, the external check (Dec 8)

- **T1 reproduction PASSED**: 12/12 cells within 0.01 of WOMBAT's Table S7, with per-molecule AUROC and AP
  equal to their shipped values — so our ports are measuring what theirs do.
- **T2**: IG, Saliency, single-atom occlusion, EiG, GNNShap and GNNExplainer on WOMBAT positives,
  14 patterns × 2 readouts, with a batched-forward check (PASS).
- **T3**, split by number of motif copies: **P-1 HELD** (occlusion 11/14, EiG 11/14), **P-2 HELD**
  (GNNShap 11/14, IG 11/14), **P-3 HELD** (10/14). Patterns P2, P3 and P5 were **not testable** (fewer than
  5 molecules in the 2+ stratum) and were reported as such rather than counted either way.
- **T4** (exploratory): the **redundancy index R** — hide one GT group vs all — which gave indole 0.10
  ("any copy") and PAINS 0.38 ("count-like"). These two numbers drive Tier 9's P-2 and Tier 11's P-7.
- SMILES that RDKit 2024.03 cannot parse get **no value** rather than a guess, recorded as kekulize failures
  in a PLAN addendum. AP by stratum added after review; FINAL_REPORT scoped on the T4 hiding test and the
  Mutagenicity GEA split.

## Tier 9 — the copy split (Dec 8 – Dec 9)

124 jobs, 0 failed. T1 reused stored Tier 5 explanations; only T3 ran new explainer work.

| Prediction | Result | Verdict |
|---|---|---|
| P-1 indole DiD > 0, CI above 0 | +0.045 [+0.021, +0.074] | HELD |
| P-2 DiD larger where Tier 8 R is smaller (ρ < 0) | **ρ = +0.49** | FAILED |
| P-3 indole 2+, EiG min-copy < GNNShap min-copy | −0.016 [−0.049, +0.013] | HELD on the point estimate only |
| P-4 peel AUROC ≥ 0.95 on separate copies in ≥ 9/11 patterns | **0 of 11** in all 4 cells | FAILED |

- EiG does lose more than GNNShap on multi-copy molecules in all 6 groups (+0.045 to +0.112), but the loss
  runs the **wrong way** against the redundancy index: indole is the most "any copy" model (R = 0.10) yet has
  the smallest DiD, PAINS the largest R and the largest DiD. The mechanism the tier was built on did not
  survive its own data.
- Added after the run: an exploratory **tie check** (6–24% of 2+ group molecules have all-tied EiG scores, so
  AUROC 0.5 by construction) and the S1 AP column the PLAN had promised.
- **[FIXED]** after review: a wrong Tier 8 r1 P1 figure, overstated wording on indole's R, a missing
  non-independence caveat (the Mutagenicity GIN/GINE/GCN rows explain the same molecules), and a missing
  caveat on what P-2 depends on. The smoke-test folder was **deleted**; no reported number came from it.
- **Ranking follow-up (Dec 9, descriptive, no new runs):** the top method changes between strata in **4 of 6
  groups** (EiG on 1-group molecules, GNNShap on 2+), separated on both sides only on PAINS; SubgraphX-fixed
  falls to last or tied-last on 2+ molecules in every group.

## Tier 10 — planted-shortcut test of the agreement diagnostic (Dec 9 – Dec 11)

One chlorine planted on a fraction p of indole-positive molecules, 5 variants × 5 seeds = 25 models.
356 jobs, 0 failures. Three PLAN addenda: the SubgraphX seed string; GNNShap needing Tier 5's CUDA build
environment; GNNShap measured at **12.45 s/molecule**, so its C-set is 60 molecules and the GPU queue runs
8 workers.

| | Prediction | Result |
|---|---|---|
| P-1 | median agreement (R2) > 0.3 at p=0 **and** ≤ 0 at p=1 | **FAILED** — +0.714 at p=0 **and** +0.714 at p=1 |
| P-2 | Spearman of p against agreement < 0, CI below 0 | **FAILED** — ρ = +0.039, CI [−0.562, +0.548] |
| P-3 | halogen reliance (R2) > indole reliance at p=1, ≥ 4/5 seeds | **HELD** — 5/5 |
| P-4 | EiG all-tied share higher with the halogen at p=0.5 | **FAILED** — 0.000 vs 0.000 |

**The kill rule registered before any number fired: the agreement diagnostic is dropped from the paper.**

- Planting succeeded on 18,403/18,403 positives (18,381 outside the indole match, 22 inside). A halogen is
  already in 0.591 of negatives, so the planted atom is a **redundant** shortcut, never a replacing one —
  forced by the design, since B-XAIC's label *is* the indole match. Accuracy stayed flat at ≈0.9986 and
  AUROC 1.0000 across all five variants.
- The models **do** pick the shortcut up (halogen R2 reliance +0.443 → +8.641), and EiG's GEA−null and
  Fid+−Fid− **both fall together** (0.539 → 0.433 and 0.697 → 0.541) — which is exactly why the rank
  correlation survives and the diagnostic sees nothing.
- **[DROPPED]** from the FINAL_REPORT after review: "the failure is diagnosed, not just observed", "which no
  amount of planted shortcut disturbs", "consistent with attribution shifting onto the halogen" — all
  untested mechanism. **Qualified:** "R3 collapses" (R3 is noisy at baseline, 2 of 5 p0 seeds already
  negative) and "the reliance test does detect it" (R2 only — halogen R1 is below its null at p25–p75).
- **[FIXED]** three numbers: all-tied share "24 of 25 units" → **23 of 25** (two p75 units have one tied
  molecule each, checked in the arrays); "20 of 20 cells" → **50 seed values in 10 cells**; and an
  unverifiable "this repeats what Tier 4 found" → replaced by a claim provable from the p0 control (Tier 4's
  L1 has no indole reliance row; Tier 8's R = 0.10 is a different quantity).

### Machine problems in this tier, in order

1. The first GPU launch was **killed and abandoned** (stale FAILED statuses, GNNShap build environment not
   exported); no result came from it, and the relaunch skipped the 60 already-stored rows.
2. `pkill -9 -f "src.analysis.tier10"` **killed my own ssh shell first** — the pattern matched the ssh command
   line — leaving 18 orphans. Replaced by a pattern that cannot match itself.
3. **Load average 302 with GPU 1 at 3%**: 18 torch workers at default thread counts on 28 CPUs. Capped to
   2 threads each, committed **before** the relaunch; load fell to 110 and the chain finished in ~3 h.
4. Local python has no torch, so the per-unit table had to be computed on ada — the established pattern.

## R1 reconciliation, Tier 3 vs Tier 10 (Dec 11)

Reanalysis only. Tier 3 had indole GT beating random on Fid+ under R1 (+0.369, 5/5 seeds); Tier 10 p0 had
indole R1 reliance negative in 22 of 25 units (−1.068). One implementation scored both families so each axis
could move alone, and it reproduced both tiers' stored numbers (≤ 0.02 against Part G).

**Answer: of the three candidates — model, units, null — two flip the sign and the model is not one of them.**
Null (random-node → random-connected): −1.053 → **+5.554**. Units (margin → probability): −1.053 → **+0.036**,
positive in 5/5 seeds. The value is negative **only** when random-node and margin are combined.

- **[FIXED]** the first verdict said only "the null flips the sign" — it answered part of the question, since
  units flip it too. Rewritten.
- **[FIXED]** one attribution row labelled "molecules only" had also changed the model → relabelled in code
  and report, `report` re-run.
- **[FIXED]** a contradiction between two files: the reconciliation said nothing in the FINAL_REPORT changes,
  while the FINAL_REPORT called the negative reliance "a property of these models" → a pointer sentence added
  so they agree.
- **[DROPPED]** an asserted mechanism (that a scattered random-node set shatters the graph) → **measured**
  instead, model-free: components left after deletion are 2.21 for the mask, **5.31** for a random-node set,
  2.56 for a random-connected set; the mask is a single component in 96% of molecules. The residual claim was
  softened to what that supports — which is why Tier 11 J3 exists.

## Tier 11 — PLAN only (Dec 30). Nothing has run.

Asked for: `PLAN.md` first, then stop for review. That is the state — one file, `ab073aa8`, pushed.

**Measured before the plan** (its §0): **`rings-count` is a count threshold, not an OR** — label = 1 iff the
molecule has ≥ 5 rings, verified against RDKit on 4,000 records with perfect separation, which fixed J1's
predictions to the non-failure direction; the mask covers a **median 74%** of the atoms on test positives;
B-XAIC `X` carries **single-atom** annotations, so it was **[DROPPED] from a planned repeat to an exploratory
extension with no prediction**; family mask sizes (PAINS 9.35, indole 9.32, MUTAG-GT 2.91, Mutagenicity 2.03,
X and P 1.00 atoms), where **a one-atom mask makes the connected null identical to the random-node null**, so
P-6 covers only the six real families; costs, checkpoint inventory, and the Tier 8 R comparators.

Registered: **P-1..P-4** (J1, the copy split on a threshold task, with kill rule J1), **P-5..P-7** (J2, the
connected null on the remaining R1 claims), **P-8, P-9** (J3, fragmentation at fixed set size, with your kill
rule verbatim).

**Open item found after the PLAN was written:** `tmux` is not installed on ada, so "start J1 under tmux" has
to become `setsid nohup … &` with per-stage logs, as every earlier tier used. One line in §4; no prediction
is affected.

---

## Ledger of every registered prediction

**Held:** P-T1a, P-T1b, P-T1c, P-T5, P-T2 (Tier 1 T2), P-H1, P-H2, P-G1, P-S1, P-S2, P-M1 (Tier 2),
P-F1 (Tier 3), P-L1, P-L5, P-M2 (Tier 4), P-N1 (Tier 5), Tier 8 P-1, P-2, P-3, Tier 9 P-1, Tier 10 P-3,
the three Mutagenicity CV predictions, GIN (b) and (d), follow-ups P1, P2, P3.

**Failed:** P-T4 (Tier 1), **P-R1** (Tier 2), **P-F2** (Tier 3, on a tie), **P-L3**, **P-L4**, **P-M1**
(Tier 4), **P-N2, P-N3, P-N4, P-N5** and the N3 EiG determinism check (Tier 5), **P-T2** (Tier 6),
**P-T1** (Tier 7), **P-2, P-4** (Tier 9), **P-1, P-2, P-4** (Tier 10), GIN (a), follow-ups **P4**.

**Withdrawn before any number:** P-E1, P-E2 (Tier 3, wrong premise), GIN prediction (c) (model below bar).

**Held only on the point estimate:** P-3 (Tier 9). **Not testable, reported as such:** Tier 8 patterns
P2, P3, P5.

## Everything that was discarded, in one place

1. Chemprop as the base model and as a dependency; DIG's full dependency set.
2. SubgraphX rollout 10 (superseded by 20 after a sensitivity run).
3. All pooled-across-seeds p-values — pseudo-replication; replaced by per-seed and seed-level tests.
4. "SX is the only explainer that ever clears random" — contradicted its own tables.
5. "Genuine closeness between two signals" for the PG-vs-SX split — it was two near-chance quantities.
6. The B-XAIC collapse count 3/20 (prose wrong; the CSV's 2/20 was right); the F18 denominator 75 (72 eligible).
7. The polarity-corrected 2,569-graph Mutagenicity set — cost without a new regime.
8. GIN on MUTAG-GT, and GIN prediction (c) — the model missed the registered accuracy bar.
9. The SubgraphX-only tie amendment — replaced by one boundary-tie rule for all units.
10. The atom-index tie-break as primary — atom order follows the input file, so it is not neutral.
11. Checkpoints in git — a tarball plus SHA256SUMS on ada instead.
12. The `std < 1e-6` collapse rule — unusable on ordered 1e-21 masks; replaced by the logit rule.
13. P-E1 and P-E2 — wrong premise about where the edge mask is applied.
14. Tier 10's first GPU launch; the self-matching `pkill` pattern; default torch thread counts.
15. **The agreement diagnostic itself** — dropped from the paper by Tier 10's kill rule.
16. Three Tier 10 mechanism claims, two more qualified, three numbers corrected.
17. The first R1 reconciliation verdict (named only the null); one mislabelled attribution row.
18. The asserted fragmentation mechanism — replaced by a measurement.
19. A planned Tier 11 repeat on B-XAIC `X` — its masks are single atoms.
20. Tier 11's "under tmux" — to be replaced by `setsid nohup` (not yet edited; awaiting review).

## Recurring engineering faults worth remembering

- **Thread oversubscription twice** (Tier 1 pass driver, 10× slowdown; Tier 10, load 302 with an idle GPU).
  Cap threads per worker whenever more than a few workers share ada's 28 CPUs.
- **Silent job-list and shell-quoting bugs** (first word only; `|` read as a pipe; empty-list crash; a
  validation pass that validated nothing; a stale cache that skipped training). Every one produced *no*
  output rather than a wrong number, and each was caught by checking counts, not by reading results.
- **Name-dependent library hooks** (PyG's `Inspector` looks up `explain_message` by name) — renaming a wrapper
  crashed 60 jobs at model set-up.
- **Float32 vs float64** underlies three separate episodes: NaN GEF, the std<1e-6 collapse rule, and the
  Tier 7 identity check that failed only as worded.

## State at the end of the session (2026-12-31)

- Working tree clean, everything pushed. HEAD = `ab073aa8`.
- **Nothing of mine is running** on ada or locally. GPU 1 free; GPU 0's 1,038 MiB and the load average of
  15.4 belong to another user.
- Complete, with `FINAL_REPORT.md` and `DONE`: Tiers 2, 3, 4, 5, 6, 7, 8, 9, 10, the Tier 1 revision, the
  follow-ups and the final export. Tier 10 also carries `R1_reconcile.md`.
- **Tier 11 is at PLAN only**, waiting on review before any code is written or any job starts.
