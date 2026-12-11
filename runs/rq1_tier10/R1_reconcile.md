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
| → **null** becomes random-connected | **+5.554** | **positive** |
| → **units** become probability instead of margin | **+0.036** | **positive** (5/5 seeds) |
| → mask becomes per-component | −1.642 | negative |
| → **model** becomes Tier 3's, on its own molecules | −0.964 | negative |
| → then the molecules too (Tier 3 ckpt, ≤ 40 atoms) | −1.220 | negative |
| Tier 3 as published (its molecules, random-connected, probability) | +0.370 | positive |

**Of the three candidates — model, units, null — two flip the sign and the model is not one of them.**

- **Null:** random-node → random-connected takes Tier 10 from −1.053 to **+5.554**. This is much the larger
  effect, and it is positive in 5/5 seeds in all 10 random-connected cells.
- **Units:** margin → probability takes Tier 10 from −1.053 to **+0.036**, positive in 5/5 seeds. It is a sign
  flip, though the resulting value is a near-tie next to the +0.340 the same molecules get against the
  connected null.
- **Model (and molecules):** no flip. Tier 3's own checkpoints, on their own molecules, under Tier 10's null
  and units give **−0.964**; the molecules-only contrast within Tier 3's model (all GT molecules −0.964 vs
  ≤ 40 atoms −1.220) does not flip it either. Nor does the mask convention, which makes it more negative
  (−1.642).

**The value is negative only when random-node and margin are combined.** From Tier 3's side neither change
alone suffices: its own units give +0.023 against random-node in probability and +6.504 against
random-connected in margin — both positive.

## Why

Absolute Fid+ levels under R1, not differences (mean over molecules, then over seeds):

| family | mask, prob | node, prob | conn, prob | mask, margin | node, margin | conn, margin |
|---|---|---|---|---|---|---|
| Tier 10 p0, B-set | +0.987 | +0.951 | +0.647 | +18.09 | +19.14 | +12.54 |
| Tier 3, GT test molecules | +0.992 | +0.939 | +0.600 | +18.74 | +19.70 | +11.89 |

Deleting a random scatter of *k* atoms costs slightly **more** margin (+19.1) than deleting the indole mask
itself (+18.1); deleting a connected set of the same size costs far **less** (+12.5). In probability space all
three sit near the ceiling (0.99 / 0.95 / 0.65), which compresses the mask-vs-node gap to +0.04 while the
mask-vs-conn gap survives at +0.34.

What R1 leaves behind, counted directly on the graphs (no model, same molecules, 20 draws):

| family | after deleting the mask | a random-node set | a random-connected set |
|---|---|---|---|
| Tier 10 p0, B-set | 2.21 components | **5.31** | 2.56 |
| Tier 3, GT test molecules | 2.19 components | **5.53** | 2.62 |

The indole mask is a single connected component in 96% of these molecules (mean 1.04 components, over 750
Tier 10 and 1,800 Tier 3 molecule-units), and deleting it leaves ~2.2 fragments. A size-matched scatter leaves
~5.4 — more than twice as many — while a size-matched connected set leaves ~2.6, close to the mask. So the
random-node null is matched to the mask in size but not in what it does to the graph; the connected null is
matched in both. That the extra fragmentation is what costs the margin is consistent with the levels above but
was not tested separately.

## Resolution

1. **Tier 3 and Tier 10 do not disagree.** Both numbers reproduce; they compare the indole mask with different
   nulls. Against a size-matched **connected** null the mask wins under R1 in every family and both spaces
   (20/20 seed cells). Against a **random-node** null it ties in probability and loses in margin space.
2. **Tier 10's S2 number stands as registered.** Its PLAN registered the random-node null only, and the
   recomputation here agrees with it. No S2 or S1–S4 number changes. One sentence in the Tier 10
   FINAL_REPORT needs a pointer, not a correction: it calls the negative R1 "a property of these models",
   and Tier 3's models do the same thing, so it is a property of R1 measured in margin space against a
   random-node null.
3. **What the negative R1 value may not be read as.** It is not evidence that these models ignore the indole
   motif. The same models under R2 (feature zeroing, which deletes no atoms) put the indole mask far above its
   random-node null: +3.976 at p0, positive in 5/5 units (`S2.txt`). The negative R1 value is a property of
   hard removal scored against a scattered null in margin space.
4. **For any future R1 claim**, report the connected null beside the random-node one, as Tier 2 and Tier 3 did.
   A connected ground-truth mask needs a connected null; the Tier 10 S2 design, which carried only the
   random-node null into R1, is the narrower choice.

**Limits.** 5 seeds per family and one task (B-XAIC indole); the connected null is itself a weaker perturbation
than a scattered one, so "the mask beats the connected null" is a claim about a *fair-connectivity* comparison,
not an absolute one. Nulls were redrawn here, so every figure differs from the stored ones by draw noise
(≤ 0.02 on the Tier 3 check cells). Fid+ only, R1 only; the mask-only CI over 5 seeds is not reported, the
per-seed values in `R1_reconcile.json` are.
