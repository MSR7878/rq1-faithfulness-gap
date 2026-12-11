# Tier 3 vs Tier 10: indole reliance under R1

Reanalysis only — stored checkpoints, stored data, forward passes. No training, no new explanations, nothing
overwritten. Code: [`src/analysis/tier10_r1_reconcile.py`](../../src/analysis/tier10_r1_reconcile.py);
full tables [`R1_reconcile.txt`](R1_reconcile.txt), [`R1_reconcile.json`](R1_reconcile.json).

## The apparent contradiction

| | measured as | result |
|---|---|---|
| Tier 3, T1 repeat | indole mask − **random-connected**, Fid+, **probability**, R1 | **+0.369**, 5/5 seeds better |
| Tier 10, S2 p0 | indole mask − **random-node**, **logit margin**, R1 | **−1.068**, negative in 22 of 25 units |

Four things differ: the **model** (Tier 2/3 indole D-MPNNs vs Tier 10's p0 D-MPNNs), the **molecules**
(Tier 3's 360 ground-truth test molecules per seed, any size, vs Tier 10's B-set of 150 indole-positive
molecules of ≤ 40 atoms), the **mask convention** (per connected component, averaged, vs the whole merged mask),
and the **null plus the space**.

One implementation scored both families so each axis could be moved on its own. It reproduces both tiers'
stored numbers: against Tier 3's Part G arrays (`runs/rq1_revision/pass/G`, the source of the T1 repeat table)
the four cells agree to ≤ 0.02 — gt − conn prob **+0.370** here vs **+0.369** stored — and on `t10_p0_s0` it
gives −1.41 against Tier 10's stored −1.54 (the nulls are redrawn, so only draw noise separates them).

## The factorial

Mask minus null, mean over molecules then over the 5 seeds. 20 null draws, size-matched, R1 (hard removal).

| family / molecules | node, prob | conn, prob | node, margin | conn, margin |
|---|---|---|---|---|
| Tier 10 p0 ckpt, B-set, merged mask *(as published)* | +0.036 | +0.340 | **−1.053** | +5.554 |
| Tier 10 p0 ckpt, B-set, per-component mask | +0.000 | +0.328 | −1.642 | +5.457 |
| Tier 3 ckpt, all GT test molecules, merged mask | +0.054 | +0.392 | −0.964 | +6.848 |
| Tier 3 ckpt, all GT test molecules, per-comp. *(as published)* | +0.023 | **+0.370** | −1.481 | +6.504 |
| Tier 3 ckpt, GT test molecules ≤ 40 atoms, merged | +0.035 | +0.350 | −1.220 | +5.859 |

Per-seed counts: random-connected is positive in **5/5 seeds in every row and both spaces** — all 50 seed values
in the 10 random-connected cells. Random-node in margin space is negative in 4/5 Tier 10 seeds,
3/5 Tier 3 seeds with the merged mask and 5/5 with the per-component mask. Random-node in probability space is
positive in 5/5 seeds everywhere except the Tier 10 per-component row, where it is +0.000 (2/5 negative).

## Which difference flips the sign

Starting from Tier 10 as published and changing one thing at a time:

| change | value | sign |
|---|---|---|
| Tier 10 as published (B-set, random-node, margin) | −1.053 | negative |
| → null becomes random-connected | **+5.554** | **positive** |
| → space becomes probability | **+0.036** | **positive, but a near-tie** |
| → mask becomes per-component | −1.642 | negative |
| → model **and** molecules become Tier 3's | −0.964 | negative |
| → molecules only (Tier 3 ckpt, ≤ 40 atoms) | −1.220 | negative |
| Tier 3 as published (its molecules, random-connected, probability) | +0.370 | positive |

**The null flips the sign. Neither the model nor the molecule set does.** Tier 3's own checkpoints, on their own
molecules, under Tier 10's null and space, give −0.964 (−1.481 with Tier 3's per-component mask); restricting
them to Tier 10's ≤ 40-atom molecules gives −1.220. The mask convention does not flip it either — it makes the
number more negative. The space matters in a second, weaker way: against the random-node null the mask is a
near-tie in probability (+0.036) and clearly negative in margin, so Tier 10's negative sign needs **both** the
random-node null and margin space.

## Why

Absolute Fid+ levels under R1, not differences (mean over molecules, then over seeds):

| family | mask, prob | node, prob | conn, prob | mask, margin | node, margin | conn, margin |
|---|---|---|---|---|---|---|
| Tier 10 p0, B-set | +0.987 | +0.951 | +0.647 | +18.09 | +19.14 | +12.54 |
| Tier 3, GT test molecules | +0.992 | +0.939 | +0.600 | +18.74 | +19.70 | +11.89 |

Under R1 the atoms are deleted, so hiding *k* scattered atoms tears the molecule into fragments, while hiding
*k* connected atoms leaves the rest intact. Deleting a random scatter costs slightly **more** margin (+19.1)
than deleting the indole mask itself (+18.1); deleting a connected set of the same size costs far **less**
(+12.5). The indole mask is a single connected component in 96% of these molecules (mean 1.04 components,
750 Tier 10 and 1,800 Tier 3 molecule-units), so the random-node
null is not size-matched in any behavioural sense — it is a strictly harsher perturbation. In probability space
all three sit near the ceiling (0.99 / 0.95 / 0.65), which compresses the mask-vs-node gap to +0.04 while the
mask-vs-conn gap survives at +0.34.

## Resolution

1. **Tier 3 and Tier 10 do not disagree.** Both numbers reproduce; they compare the indole mask with different
   nulls. Against a size-matched **connected** null the mask wins under R1 in every family and both spaces
   (20/20 seed cells). Against a **random-node** null it ties in probability and loses in margin space.
2. **Tier 10's S2 number stands as registered.** Its PLAN registered the random-node null only, and the
   recomputation here agrees with it. Nothing in S2 or the Tier 10 FINAL_REPORT changes.
3. **What the negative R1 value may not be read as.** It is not evidence that these models ignore the indole
   motif. The same models under R2 (feature zeroing, no fragmentation) put the indole mask far above its
   random-node null: +3.976 at p0, positive in 5/5 units (`S2.txt`). The negative R1 value is a property of
   hard removal against a scattered null.
4. **For any future R1 claim**, report the connected null beside the random-node one, as Tier 2 and Tier 3 did.
   A connected ground-truth mask needs a connected null; the Tier 10 S2 design, which carried only the
   random-node null into R1, is the narrower choice.

**Limits.** 5 seeds per family and one task (B-XAIC indole); the connected null is itself a weaker perturbation
than a scattered one, so "the mask beats the connected null" is a claim about a *fair-connectivity* comparison,
not an absolute one. Nulls were redrawn here, so every figure differs from the stored ones by draw noise
(≤ 0.02 on the Tier 3 check cells). Fid+ only, R1 only; the mask-only CI over 5 seeds is not reported, the
per-seed values in `R1_reconcile.json` are.
