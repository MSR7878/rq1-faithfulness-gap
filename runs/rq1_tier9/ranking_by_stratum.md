# RQ1 Tier 9: method ranking by number of GT groups

Descriptive only, with no prediction and no new runs. Source: the Tier 9 T1 per-molecule AUROCs (`runs/rq1_tier9/T1/`),
computed by `src/analysis/tier9_ranking.py`. Numbers: `ranking_by_stratum.json`.

- **Molecules:** as in T1. The 5 PAINS molecules without an AUROC are left out. Means are pooled over seeds.
- **Merged AUROC:** all GT atoms against the non-GT atoms. **Min-copy AUROC:** the worst single GT group against the non-GT atoms.
  On 1-group molecules the two are equal, so min-copy is shown for 2+ group molecules only.
- **CIs:** hierarchical bootstrap (seeds, then molecules within seed and stratum), 2000 reps, seed 2026, 95% percentile.
  All methods share the resampled molecules, so the differences are paired.
- **Top separated:** the CI of (top − second) is above 0. **Top share:** the share of bootstrap replicates in which a method ranks first.
- **GNNExplainer** is the method the Tier 9 request called "GNN".

## What this shows (written by hand from the tables below)

- **The top method changes in 4 of 6 groups:** indole D-MPNN, PAINS D-MPNN, Mutagenicity GINE and Mutagenicity GCN. In each, EiG is top on 1-group molecules and GNNShap is top on 2+ group molecules.
  - Only PAINS is separated on both sides. EiG is ahead by +0.067 on 1 group, and GNNShap by +0.059 on 2+ groups.
  - On indole, EiG is clearly ahead on 1 group (+0.018). GNNShap is ahead on 2+ groups but not separated (+0.026 [−0.003, +0.061]).
  - On GINE and GCN, EiG and GNNShap are tied on 1 group (CI includes 0), and GNNShap is separated on 2+ groups.
- **No change in 2 groups.**
  - Mutagenicity D-MPNN: IG is top in both strata. It is not separated on 1 group and is separated on 2+ groups.
  - Mutagenicity GIN: GNNShap is top in both strata, never separated from EiG.
- **Merged vs min-copy on 2+ group molecules:** the top method is the same in every group.
- **Further down the ranking:**
  - SX fixed falls to last, or tied last, on 2+ group molecules in every group (merged AUROC 0.44–0.53). On 1 group it ranks 3rd to 5th.
  - EiG drops from 2nd to 4th on Mutagenicity D-MPNN 2+ group molecules (merged). It sits below GNNExplainer there, but the two are not separated.
- **Caveat:** 2+ group molecules are few on indole (142) and PAINS (150), so their CIs are wide. Mutagenicity GIN, GINE and GCN explain the same molecules, so they are not independent.

## Summary: top method by stratum

| Group | 1 group (merged) | 2+ groups (merged) | 2+ groups (min-copy) | Top changes? |
|---|---|---|---|---|
| indole D-MPNN | EiG 0.994 (separated; top share 1.00) | GNNShap 0.962 (not separated; top share 0.95) | GNNShap 0.949 (not separated; top share 0.81) | **yes** (merged), **yes** (min-copy) |
| PAINS D-MPNN | EiG 0.906 (separated; top share 1.00) | GNNShap 0.830 (separated; top share 1.00) | GNNShap 0.811 (separated; top share 0.98) | **yes** (merged), **yes** (min-copy) |
| Mutagenicity D-MPNN | IG 0.966 (not separated; top share 0.80) | IG 0.921 (separated; top share 1.00) | IG 0.884 (separated; top share 1.00) | no |
| Mutagenicity GIN | GNNShap 0.958 (not separated; top share 0.60) | GNNShap 0.796 (not separated; top share 0.97) | GNNShap 0.743 (not separated; top share 0.93) | no |
| Mutagenicity GINE | EiG 0.934 (not separated; top share 0.82) | GNNShap 0.811 (separated; top share 0.97) | GNNShap 0.784 (separated; top share 0.99) | **yes** (merged), **yes** (min-copy) |
| Mutagenicity GCN | EiG 0.948 (not separated; top share 0.76) | GNNShap 0.831 (separated; top share 0.99) | GNNShap 0.815 (separated; top share 1.00) | **yes** (merged), **yes** (min-copy) |

## indole D-MPNN

Molecules: 3458 with 1 group, 142 with 2+ groups.

| Method | 1 group, merged | 2+ groups, merged | 2+ groups, min-copy | Rank (1 / 2+ / 2+ min-copy) |
|---|---|---|---|---|
| EiG | 0.994 [0.991, 0.996] | 0.936 [0.902, 0.964] | 0.933 [0.899, 0.962] | 1/2/2 |
| GNNShap | 0.975 [0.967, 0.983] | 0.962 [0.947, 0.972] | 0.949 [0.933, 0.961] | 2/1/1 |
| IG | 0.907 [0.879, 0.935] | 0.874 [0.830, 0.914] | 0.864 [0.818, 0.907] | 3/3/3 |
| SX fixed | 0.850 [0.835, 0.862] | 0.486 [0.451, 0.519] | 0.427 [0.398, 0.458] | 4/5/5 |
| GNNExplainer | 0.565 [0.456, 0.675] | 0.541 [0.425, 0.649] | 0.507 [0.389, 0.621] | 5/4/4 |

Top minus second:

- 1 group, merged: EiG − GNNShap = +0.018 [+0.012, +0.026] (separated)
- 2+ groups, merged: GNNShap − EiG = +0.026 [-0.003, +0.061] (not separated)
- 2+ groups, min-copy: GNNShap − EiG = +0.016 [-0.013, +0.049] (not separated)

Pairwise differences (row method − column method), mean AUROC with 95% CI:

*1 group, merged*

| | GNNShap | IG | SX fixed | GNNExplainer |
|---|---|---|---|---|
| EiG | +0.018 [+0.012, +0.026] | +0.087 [+0.060, +0.114] | +0.144 [+0.132, +0.159] | +0.429 [+0.319, +0.538] |
| GNNShap |  | +0.069 [+0.040, +0.098] | +0.125 [+0.110, +0.142] | +0.411 [+0.303, +0.517] |
| IG |  |  | +0.057 [+0.030, +0.081] | +0.342 [+0.243, +0.439] |
| SX fixed |  |  |  | +0.285 [+0.177, +0.390] |

*2+ groups, merged*

| | GNNShap | IG | SX fixed | GNNExplainer |
|---|---|---|---|---|
| EiG | -0.026 [-0.061, +0.003] | +0.062 [+0.016, +0.106] | +0.450 [+0.406, +0.492] | +0.395 [+0.294, +0.504] |
| GNNShap |  | +0.088 [+0.044, +0.134] | +0.476 [+0.444, +0.505] | +0.421 [+0.312, +0.536] |
| IG |  |  | +0.388 [+0.329, +0.442] | +0.333 [+0.241, +0.425] |
| SX fixed |  |  |  | -0.055 [-0.158, +0.052] |

*2+ groups, min-copy*

| | GNNShap | IG | SX fixed | GNNExplainer |
|---|---|---|---|---|
| EiG | -0.016 [-0.049, +0.013] | +0.070 [+0.022, +0.115] | +0.506 [+0.464, +0.544] | +0.427 [+0.321, +0.539] |
| GNNShap |  | +0.085 [+0.040, +0.133] | +0.522 [+0.490, +0.548] | +0.442 [+0.328, +0.559] |
| IG |  |  | +0.436 [+0.374, +0.492] | +0.357 [+0.261, +0.450] |
| SX fixed |  |  |  | -0.079 [-0.188, +0.035] |

## PAINS D-MPNN

Molecules: 3445 with 1 group, 150 with 2+ groups.

| Method | 1 group, merged | 2+ groups, merged | 2+ groups, min-copy | Rank (1 / 2+ / 2+ min-copy) |
|---|---|---|---|---|
| EiG | 0.906 [0.891, 0.920] | 0.772 [0.710, 0.834] | 0.766 [0.706, 0.829] | 1/2/2 |
| GNNShap | 0.839 [0.813, 0.867] | 0.830 [0.772, 0.888] | 0.811 [0.747, 0.875] | 2/1/1 |
| IG | 0.744 [0.722, 0.768] | 0.717 [0.670, 0.762] | 0.704 [0.656, 0.750] | 3/3/3 |
| SX fixed | 0.743 [0.732, 0.753] | 0.500 [0.456, 0.541] | 0.416 [0.381, 0.452] | 4/5/5 |
| GNNExplainer | 0.602 [0.585, 0.619] | 0.642 [0.582, 0.704] | 0.597 [0.534, 0.665] | 5/4/4 |

Top minus second:

- 1 group, merged: EiG − GNNShap = +0.067 [+0.041, +0.095] (separated)
- 2+ groups, merged: GNNShap − EiG = +0.059 [+0.017, +0.099] (separated)
- 2+ groups, min-copy: GNNShap − EiG = +0.045 [+0.004, +0.088] (separated)

Pairwise differences (row method − column method), mean AUROC with 95% CI:

*1 group, merged*

| | GNNShap | IG | SX fixed | GNNExplainer |
|---|---|---|---|---|
| EiG | +0.067 [+0.041, +0.095] | +0.162 [+0.140, +0.184] | +0.163 [+0.152, +0.174] | +0.304 [+0.279, +0.328] |
| GNNShap |  | +0.095 [+0.059, +0.131] | +0.096 [+0.065, +0.127] | +0.237 [+0.203, +0.275] |
| IG |  |  | +0.001 [-0.021, +0.024] | +0.142 [+0.114, +0.173] |
| SX fixed |  |  |  | +0.140 [+0.119, +0.161] |

*2+ groups, merged*

| | GNNShap | IG | SX fixed | GNNExplainer |
|---|---|---|---|---|
| EiG | -0.059 [-0.099, -0.017] | +0.054 [-0.015, +0.129] | +0.272 [+0.205, +0.339] | +0.130 [+0.036, +0.225] |
| GNNShap |  | +0.113 [+0.049, +0.179] | +0.330 [+0.273, +0.388] | +0.188 [+0.104, +0.278] |
| IG |  |  | +0.217 [+0.174, +0.262] | +0.075 [-0.008, +0.154] |
| SX fixed |  |  |  | -0.142 [-0.226, -0.063] |

*2+ groups, min-copy*

| | GNNShap | IG | SX fixed | GNNExplainer |
|---|---|---|---|---|
| EiG | -0.045 [-0.088, -0.004] | +0.062 [-0.006, +0.136] | +0.350 [+0.287, +0.414] | +0.169 [+0.071, +0.265] |
| GNNShap |  | +0.107 [+0.041, +0.177] | +0.395 [+0.338, +0.453] | +0.214 [+0.123, +0.311] |
| IG |  |  | +0.288 [+0.249, +0.327] | +0.107 [+0.016, +0.190] |
| SX fixed |  |  |  | -0.181 [-0.264, -0.102] |

## Mutagenicity D-MPNN

Molecules: 732 with 1 group, 532 with 2+ groups.

| Method | 1 group, merged | 2+ groups, merged | 2+ groups, min-copy | Rank (1 / 2+ / 2+ min-copy) |
|---|---|---|---|---|
| EiG | 0.951 [0.921, 0.971] | 0.749 [0.718, 0.780] | 0.699 [0.667, 0.732] | 2/4/3 |
| GNNShap | 0.949 [0.919, 0.970] | 0.823 [0.792, 0.854] | 0.771 [0.728, 0.811] | 3/2/2 |
| IG | 0.966 [0.948, 0.981] | 0.921 [0.885, 0.950] | 0.884 [0.831, 0.928] | 1/1/1 |
| SX fixed | 0.760 [0.714, 0.798] | 0.528 [0.495, 0.556] | 0.424 [0.406, 0.441] | 5/5/5 |
| GNNExplainer | 0.874 [0.832, 0.913] | 0.758 [0.687, 0.836] | 0.593 [0.503, 0.688] | 4/3/4 |

Top minus second:

- 1 group, merged: IG − EiG = +0.016 [-0.015, +0.052] (not separated)
- 2+ groups, merged: IG − GNNShap = +0.098 [+0.055, +0.132] (separated)
- 2+ groups, min-copy: IG − GNNShap = +0.113 [+0.061, +0.156] (separated)

Pairwise differences (row method − column method), mean AUROC with 95% CI:

*1 group, merged*

| | GNNShap | IG | SX fixed | GNNExplainer |
|---|---|---|---|---|
| EiG | +0.002 [-0.003, +0.005] | -0.016 [-0.052, +0.015] | +0.191 [+0.150, +0.237] | +0.076 [+0.031, +0.123] |
| GNNShap |  | -0.017 [-0.055, +0.014] | +0.189 [+0.149, +0.234] | +0.075 [+0.029, +0.121] |
| IG |  |  | +0.206 [+0.160, +0.255] | +0.092 [+0.044, +0.142] |
| SX fixed |  |  |  | -0.115 [-0.183, -0.048] |

*2+ groups, merged*

| | GNNShap | IG | SX fixed | GNNExplainer |
|---|---|---|---|---|
| EiG | -0.074 [-0.103, -0.045] | -0.172 [-0.205, -0.135] | +0.221 [+0.194, +0.251] | -0.009 [-0.088, +0.060] |
| GNNShap |  | -0.098 [-0.132, -0.055] | +0.296 [+0.259, +0.336] | +0.065 [-0.016, +0.136] |
| IG |  |  | +0.393 [+0.362, +0.423] | +0.163 [+0.067, +0.242] |
| SX fixed |  |  |  | -0.230 [-0.321, -0.153] |

*2+ groups, min-copy*

| | GNNShap | IG | SX fixed | GNNExplainer |
|---|---|---|---|---|
| EiG | -0.072 [-0.110, -0.033] | -0.185 [-0.227, -0.137] | +0.275 [+0.247, +0.306] | +0.107 [+0.013, +0.189] |
| GNNShap |  | -0.113 [-0.156, -0.061] | +0.347 [+0.306, +0.386] | +0.179 [+0.081, +0.264] |
| IG |  |  | +0.461 [+0.416, +0.498] | +0.292 [+0.175, +0.387] |
| SX fixed |  |  |  | -0.169 [-0.267, -0.080] |

## Mutagenicity GIN

Molecules: 364 with 1 group, 268 with 2+ groups.

| Method | 1 group, merged | 2+ groups, merged | 2+ groups, min-copy | Rank (1 / 2+ / 2+ min-copy) |
|---|---|---|---|---|
| EiG | 0.955 [0.935, 0.972] | 0.728 [0.667, 0.787] | 0.679 [0.619, 0.735] | 2/2/2 |
| GNNShap | 0.958 [0.937, 0.974] | 0.796 [0.741, 0.839] | 0.743 [0.653, 0.809] | 1/1/1 |
| IG | 0.670 [0.472, 0.828] | 0.623 [0.504, 0.713] | 0.548 [0.435, 0.631] | 4/3/3 |
| SX fixed | 0.714 [0.634, 0.782] | 0.477 [0.443, 0.513] | 0.407 [0.396, 0.422] | 3/5/5 |
| GNNExplainer | 0.643 [0.520, 0.758] | 0.519 [0.445, 0.589] | 0.417 [0.340, 0.498] | 5/4/4 |

Top minus second:

- 1 group, merged: GNNShap − EiG = +0.002 [-0.013, +0.018] (not separated)
- 2+ groups, merged: GNNShap − EiG = +0.067 [-0.001, +0.133] (not separated)
- 2+ groups, min-copy: GNNShap − EiG = +0.064 [-0.027, +0.135] (not separated)

Pairwise differences (row method − column method), mean AUROC with 95% CI:

*1 group, merged*

| | GNNShap | IG | SX fixed | GNNExplainer |
|---|---|---|---|---|
| EiG | -0.002 [-0.018, +0.013] | +0.285 [+0.135, +0.485] | +0.241 [+0.175, +0.328] | +0.312 [+0.202, +0.428] |
| GNNShap |  | +0.288 [+0.131, +0.485] | +0.243 [+0.182, +0.323] | +0.314 [+0.200, +0.433] |
| IG |  |  | -0.044 [-0.166, +0.064] | +0.027 [-0.119, +0.138] |
| SX fixed |  |  |  | +0.071 [-0.030, +0.176] |

*2+ groups, merged*

| | GNNShap | IG | SX fixed | GNNExplainer |
|---|---|---|---|---|
| EiG | -0.067 [-0.133, +0.001] | +0.105 [+0.007, +0.234] | +0.252 [+0.202, +0.301] | +0.209 [+0.165, +0.256] |
| GNNShap |  | +0.172 [+0.042, +0.320] | +0.319 [+0.245, +0.380] | +0.276 [+0.187, +0.365] |
| IG |  |  | +0.147 [+0.051, +0.215] | +0.104 [+0.001, +0.194] |
| SX fixed |  |  |  | -0.043 [-0.093, +0.013] |

*2+ groups, min-copy*

| | GNNShap | IG | SX fixed | GNNExplainer |
|---|---|---|---|---|
| EiG | -0.064 [-0.135, +0.027] | +0.131 [+0.029, +0.270] | +0.272 [+0.211, +0.328] | +0.262 [+0.200, +0.333] |
| GNNShap |  | +0.195 [+0.048, +0.356] | +0.336 [+0.242, +0.404] | +0.326 [+0.205, +0.433] |
| IG |  |  | +0.141 [+0.031, +0.222] | +0.131 [+0.039, +0.215] |
| SX fixed |  |  |  | -0.010 [-0.087, +0.064] |

## Mutagenicity GINE

Molecules: 364 with 1 group, 268 with 2+ groups.

| Method | 1 group, merged | 2+ groups, merged | 2+ groups, min-copy | Rank (1 / 2+ / 2+ min-copy) |
|---|---|---|---|---|
| EiG | 0.934 [0.894, 0.970] | 0.726 [0.626, 0.809] | 0.671 [0.568, 0.768] | 1/2/2 |
| GNNShap | 0.918 [0.883, 0.949] | 0.811 [0.708, 0.902] | 0.784 [0.676, 0.880] | 2/1/1 |
| IG | 0.862 [0.745, 0.956] | 0.670 [0.580, 0.756] | 0.602 [0.508, 0.690] | 3/3/3 |
| SX fixed | 0.705 [0.642, 0.770] | 0.495 [0.446, 0.544] | 0.400 [0.386, 0.415] | 4/5/4 |
| GNNExplainer | 0.631 [0.523, 0.720] | 0.521 [0.431, 0.617] | 0.363 [0.291, 0.447] | 5/4/5 |

Top minus second:

- 1 group, merged: EiG − GNNShap = +0.016 [-0.005, +0.039] (not separated)
- 2+ groups, merged: GNNShap − EiG = +0.085 [+0.046, +0.125] (separated)
- 2+ groups, min-copy: GNNShap − EiG = +0.113 [+0.068, +0.170] (separated)

Pairwise differences (row method − column method), mean AUROC with 95% CI:

*1 group, merged*

| | GNNShap | IG | SX fixed | GNNExplainer |
|---|---|---|---|---|
| EiG | +0.016 [-0.005, +0.039] | +0.072 [-0.048, +0.216] | +0.230 [+0.146, +0.314] | +0.304 [+0.200, +0.424] |
| GNNShap |  | +0.056 [-0.057, +0.187] | +0.213 [+0.129, +0.295] | +0.287 [+0.184, +0.412] |
| IG |  |  | +0.157 [+0.087, +0.215] | +0.231 [+0.175, +0.292] |
| SX fixed |  |  |  | +0.074 [+0.001, +0.153] |

*2+ groups, merged*

| | GNNShap | IG | SX fixed | GNNExplainer |
|---|---|---|---|---|
| EiG | -0.085 [-0.125, -0.046] | +0.056 [-0.096, +0.207] | +0.231 [+0.109, +0.344] | +0.205 [+0.059, +0.344] |
| GNNShap |  | +0.141 [-0.008, +0.290] | +0.316 [+0.195, +0.429] | +0.290 [+0.146, +0.429] |
| IG |  |  | +0.175 [+0.123, +0.229] | +0.149 [+0.075, +0.224] |
| SX fixed |  |  |  | -0.026 [-0.103, +0.051] |

*2+ groups, min-copy*

| | GNNShap | IG | SX fixed | GNNExplainer |
|---|---|---|---|---|
| EiG | -0.113 [-0.170, -0.068] | +0.070 [-0.087, +0.227] | +0.271 [+0.165, +0.367] | +0.308 [+0.175, +0.430] |
| GNNShap |  | +0.183 [+0.030, +0.335] | +0.384 [+0.272, +0.480] | +0.421 [+0.280, +0.561] |
| IG |  |  | +0.201 [+0.118, +0.284] | +0.239 [+0.166, +0.319] |
| SX fixed |  |  |  | +0.037 [-0.040, +0.106] |

## Mutagenicity GCN

Molecules: 364 with 1 group, 268 with 2+ groups.

| Method | 1 group, merged | 2+ groups, merged | 2+ groups, min-copy | Rank (1 / 2+ / 2+ min-copy) |
|---|---|---|---|---|
| EiG | 0.948 [0.908, 0.976] | 0.773 [0.716, 0.837] | 0.737 [0.684, 0.801] | 1/2/2 |
| GNNShap | 0.945 [0.906, 0.975] | 0.831 [0.797, 0.862] | 0.815 [0.782, 0.848] | 2/1/1 |
| IG | 0.798 [0.711, 0.878] | 0.660 [0.600, 0.710] | 0.596 [0.533, 0.648] | 3/3/3 |
| SX fixed | 0.653 [0.614, 0.699] | 0.437 [0.419, 0.456] | 0.382 [0.374, 0.392] | 5/5/5 |
| GNNExplainer | 0.739 [0.646, 0.825] | 0.616 [0.531, 0.678] | 0.525 [0.438, 0.596] | 4/4/4 |

Top minus second:

- 1 group, merged: EiG − GNNShap = +0.003 [-0.005, +0.011] (not separated)
- 2+ groups, merged: GNNShap − EiG = +0.058 [+0.008, +0.108] (separated)
- 2+ groups, min-copy: GNNShap − EiG = +0.078 [+0.032, +0.122] (separated)

Pairwise differences (row method − column method), mean AUROC with 95% CI:

*1 group, merged*

| | GNNShap | IG | SX fixed | GNNExplainer |
|---|---|---|---|---|
| EiG | +0.003 [-0.005, +0.011] | +0.150 [+0.069, +0.236] | +0.295 [+0.233, +0.347] | +0.209 [+0.100, +0.322] |
| GNNShap |  | +0.147 [+0.061, +0.241] | +0.292 [+0.228, +0.347] | +0.206 [+0.093, +0.321] |
| IG |  |  | +0.145 [+0.061, +0.226] | +0.058 [-0.054, +0.183] |
| SX fixed |  |  |  | -0.086 [-0.160, -0.005] |

*2+ groups, merged*

| | GNNShap | IG | SX fixed | GNNExplainer |
|---|---|---|---|---|
| EiG | -0.058 [-0.108, -0.008] | +0.113 [+0.037, +0.211] | +0.336 [+0.276, +0.405] | +0.156 [+0.070, +0.248] |
| GNNShap |  | +0.171 [+0.114, +0.242] | +0.394 [+0.361, +0.433] | +0.215 [+0.140, +0.307] |
| IG |  |  | +0.223 [+0.169, +0.271] | +0.043 [-0.035, +0.151] |
| SX fixed |  |  |  | -0.180 [-0.240, -0.096] |

*2+ groups, min-copy*

| | GNNShap | IG | SX fixed | GNNExplainer |
|---|---|---|---|---|
| EiG | -0.078 [-0.122, -0.032] | +0.142 [+0.062, +0.245] | +0.355 [+0.303, +0.418] | +0.213 [+0.114, +0.322] |
| GNNShap |  | +0.220 [+0.158, +0.290] | +0.433 [+0.400, +0.466] | +0.291 [+0.206, +0.393] |
| IG |  |  | +0.213 [+0.154, +0.263] | +0.071 [-0.016, +0.186] |
| SX fixed |  |  |  | -0.142 [-0.213, -0.055] |

