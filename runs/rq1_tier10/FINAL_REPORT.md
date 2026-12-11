# RQ1 Tier 10 — planted-shortcut test of the agreement diagnostic

Registered in [PLAN.md](PLAN.md) on 2026-12-09 before any number was computed, including the kill rule.
All compute on ada, GPU 1 only. 356 jobs, **0 failures** (`jobs_status_*.txt`).

## Verdicts

| | Prediction | Result |
|---|---|---|
| **P-1** | median agreement (R2) > 0.3 at p = 0 **and** ≤ 0 at p = 1 | **FAILED** — +0.714 at p = 0, +0.714 at p = 1 |
| **P-2** | Spearman of p against agreement (R2) over 25 units < 0, CI below 0 | **FAILED** — ρ = +0.039, CI [−0.562, +0.548] |
| **P-3** | at p = 1, halogen reliance (R2) above indole reliance in ≥ 4 of 5 seeds | **HELD** — 5 of 5 |
| **P-4** | at p = 0.5, EiG all-tied share higher on indole+halogen than indole-only | **FAILED** — 0.000 vs 0.000 |

**The kill rule fires.** P-1 and P-2 both failed, so by the rule registered in the PLAN before any number,
**the agreement diagnostic is dropped from the paper.**

## S1 — the variants and the models

One chlorine, single bond, RDKit-sanitised, on a heavy atom outside the indole match where that worked.
Planting succeeded on all 18,403 indole-positive molecules: **18,381 outside** the match, **22 inside**, 0 failures.
Labels, molecules, negatives and the indole mask are unchanged.

| variant | planted | share of positives | inside match | test acc (mean) | test AUROC |
|---|---|---|---|---|---|
| p0 | 0 | 0.000 | 0 | 0.9985 | 1.0000 |
| p25 | 4,601 | 0.250 | 1 | 0.9985 | 1.0000 |
| p50 | 9,202 | 0.500 | 6 | 0.9986 | 1.0000 |
| p75 | 13,802 | 0.750 | 17 | 0.9987 | 1.0000 |
| p100 | 18,403 | 1.000 | 22 | 0.9987 | 1.0000 |

Natural halogen (F/Cl/Br/I already present, as the PLAN asked to report): **negatives 0.591**, positives 0.504.
A halogen is therefore not a clean signal — it is already in most negatives — and accuracy is flat at ≈0.9986
across all five variants. The indole motif stays perfectly predictive, so the planted atom is a **redundant**
shortcut, never a replacing one. This is forced by the design: B-XAIC's label *is* the indole match, so the
shortcut cannot be made to carry label information the motif does not already carry.

## S2 — reliance (B-set, 150 molecules per unit)

Mean over molecules of the group's margin drop minus the mean drop over 20 size-matched random-node sets;
CI bootstraps the 5 seeds.

| variant | indole R1 | indole R2 | halogen R1 | halogen R2 |
|---|---|---|---|---|
| p0 | −1.068 [−1.426, −0.506] | +3.976 [+2.693, +5.285] | — | — |
| p25 | −0.399 [−0.684, −0.124] | +5.907 [+4.889, +7.050] | −2.766 [−2.878, −2.635] | +0.443 [+0.264, +0.650] |
| p50 | −0.376 [−1.282, +0.404] | +3.426 [+1.484, +5.404] | −1.975 [−2.379, −1.688] | +1.172 [+0.870, +1.460] |
| p75 | −0.823 [−1.184, −0.532] | +5.772 [+5.302, +6.269] | −0.911 [−1.216, −0.619] | +2.360 [+2.050, +2.693] |
| p100 | −2.618 [−3.187, −2.049] | +3.324 [+1.944, +4.705] | **+5.728** [+5.009, +6.447] | **+8.641** [+7.808, +9.491] |

Halogen reliance rises monotonically with p under both rules, and at p = 1 it **exceeds** indole reliance
(P-3, 5/5 seeds: +7.185/+1.028, +9.338/+4.270, +8.548/+4.100, +8.146/+5.442, +9.990/+1.780). So the planting
worked: the models do lean on the planted atom, more than on the motif that defines the label. Indole reliance
under R2 nevertheless stays large and positive at every p — the model uses both, as the flat accuracy implies.

Indole R1 is negative in every variant mean and in 22 of the 25 units: hard removal of the motif moves the margin
*less* than removing the same number of random atoms, while R2 on the same molecules is strongly positive. The two
removal rules disagree in sign already at p = 0, the unplanted control, so the planting did not cause it. Reanalysis
after the fact ([R1_reconcile.md](R1_reconcile.md)) locates it in the measurement rather than in these models: the
Tier 2/3 indole models behave the same way, and the sign comes from scoring a connected mask against a *scattered*
null under hard removal — against a size-matched **connected** null the indole mask is above its null in both
families and both spaces.

Per-unit numbers (variant × seed, the figures behind S2.txt's significance signs): [S2_per_unit.txt](S2_per_unit.txt).

## S3 — the agreement diagnostic (A-set, 20 molecules per unit)

Agreement = Spearman over the 7 explainers between mean GEA-minus-random-node (against the indole mask) and
mean Fid+ − Fid−. R2 primary.

Median over the 5 seeds:

| variant | R1 prob | **R2 prob** | R3 prob | R1 logit | R2 logit | R3 logit |
|---|---|---|---|---|---|---|
| p0 | 0.929 | **0.714** | 0.321 | 0.821 | 0.821 | 0.667 |
| p25 | 1.000 | **0.714** | 0.429 | 0.929 | 0.857 | 0.714 |
| p50 | 0.929 | **0.714** | 0.321 | 0.750 | 0.893 | 0.607 |
| p75 | 0.964 | **0.714** | 0.000 | 0.750 | 0.786 | 0.000 |
| p100 | 0.929 | **0.714** | −0.679 | 0.536 | 0.679 | −0.643 |

The primary median is **identical at every p**. Per-unit values do move (+0.393 to +0.964) but with no trend in p,
hence ρ = +0.039 with a CI spanning zero.

**Why it does not move.** The per-method means do respond to the shortcut — at p = 1 both sides fall together:

| | EiG | GNNShap | SX fixed | IG | Saliency | IxG | GNNExplainer |
|---|---|---|---|---|---|---|---|
| GEA − null, p0 | 0.539 | 0.526 | 0.431 | 0.428 | 0.378 | 0.165 | 0.011 |
| GEA − null, p100 | 0.433 | 0.442 | 0.397 | 0.333 | 0.264 | 0.072 | 0.007 |
| Fid+ − Fid−, p0 | 0.697 | 0.671 | 0.790 | 0.696 | 0.381 | −0.235 | −0.343 |
| Fid+ − Fid−, p100 | 0.541 | 0.521 | 0.572 | 0.723 | 0.328 | 0.034 | 0.119 |

GEA against the indole mask drops for every method (EiG 0.539 → 0.433), and Fid drops for most of the same
methods. The diagnostic is a **rank** correlation across methods, and here the shortcut degrades both quantities in
roughly the same order, so the correlation survives. GNNExplainer and IxG sit at the bottom of both columns at every
p, with a wide gap to the rest; the rank correlation may be carried largely by that gap, but this tier did not test
that and it should be read as an observation, not a demonstrated mechanism.

Under R3 the median falls from +0.321 at p = 0 to −0.679 at p = 1, but R3 is already noisy at baseline (two of the
five p = 0 seeds are negative, −0.679 and −0.357) and it was registered as secondary. R2 is the primary rule, so R3
does not rescue P-1 or P-2.

## S4 — redundancy inside the variants (B-set; AUROC columns on the C-set, 60)

| variant | n halogen | n none | EiG tied: hal / none | EiG AUROC: hal / none | GNNShap AUROC: hal / none |
|---|---|---|---|---|---|
| p25 | 34 | 115 | 0.000 / 0.000 | 0.991 / 0.993 | 0.961 / 0.972 |
| p50 | 69 | 80 | 0.000 / 0.000 | 0.984 / 0.992 | 0.959 / 0.970 |
| p75 | 111 | 38 | 0.004 / 0.000 | 0.970 / 0.989 | 0.956 / 0.968 |
| p100 | 150 | 0 | 0.000 / — | 0.935 / — | 0.927 / — |

P-4 failed because **EiG almost never ties here**: 23 of the 25 units have no all-tied molecule at all, and the
other two (p75 s3 and s4) have exactly one each out of 150 — which is the 0.004 in the table. Tier 9's tie failure needed two separate ground-truth *groups* of the
scored motif; a single planted atom outside the mask does not produce it. The AUROC columns fall mildly and
in step for both methods as p rises (EiG 0.993 → 0.935, GNNShap 0.974 → 0.927), with EiG above GNNShap throughout.
Where the lost mass goes was not measured — the halogen's own rank in the EiG scores was not scored — so the fall is
reported as a fall, not as a shift onto the planted atom.

## What this tier establishes

1. **The agreement diagnostic does not detect a planted shortcut.** Under the primary rule it is flat in p
   (ρ = +0.039) and well above 0 even when the model relies on the planted atom more than on the label-defining
   motif. Both P-1 and P-2 failed, so the pre-registered kill rule applies and the diagnostic leaves the paper.
2. **The per-method numbers do respond, and both sides move together.** GEA and Fid both degrade under the
   shortcut, and the per-method order is largely preserved, which is why the rank correlation between them does not
   move. Whether the correlation is held up by the GNNExplainer/IxG gap specifically was not tested.
3. **The reliance test does detect it, under R2.** Halogen reliance under R2 is above its null from p = 25 up and
   exceeds indole reliance at p = 1 in 5 of 5 seeds (P-3). Under R1 the halogen is *below* its null at p25, p50 and
   p75 and above it only at p100, so the detection is rule-dependent. That is a positive control for the reliance
   instrument on data where the right answer is known by construction, with R2 as the rule that sees it.

**Limitations.** (a) The shortcut is redundant rather than replacing, and accuracy never degrades, because the
B-XAIC label is the indole match itself; a dataset whose label is decoupled from the explained motif would be a
stronger test. (b) Agreement is measured over 7 methods, so a single Spearman value has coarse resolution
(adjacent values 0.714, 0.786, 0.857), and the A-set is 20 molecules per unit. (c) GNNShap ran on the first 60
B-set molecules, not all 150, per the PLAN's cost addendum; S3 and P-4 are unaffected.
