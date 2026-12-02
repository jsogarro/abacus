# Light ST-GNN local synthetic summary

The V1-relative filter below is the screen's own diagnostic. It does not select `wd` or the architecture. The interim lock is `readoutrecommendation.md`: `L1_lin3_rgat1`, `wd` unpinned, `L0` provisional.

**Noise filter bar:** V1@wd=0.1 noise ratio = 1.0338 (in-harness, this run). A cell passes when its 5-seed mean noise ratio is at or below this number.

Wall time: 2055.7s. Fits: 420. Filter cleared by 21 of 28 cells.

### 4.3 Top-5 shortlist

| rank | role | variant | wd | mid rec | strong rec | noise ratio | filter vs V1@0.1 | param_count | params_per_row |
|---:|---|---|---:|---|---|---|---|---:|---:|
| 1 | challenger | `L0_raw_rgat1` | 0.1 | 0.3565 [0.2141, 0.4391] | 0.2823 [0.1542, 0.3433] | 1.0357 [1.0047, 1.1309] | ❌ | 199 | 1.83 |
| 2 | challenger | `L0_raw_rgat1` | 1 | 0.3351 [0.2014, 0.4122] | 0.2646 [0.1466, 0.3214] | 1.0320 [1.0041, 1.1183] | ✅ | 199 | 1.83 |
| 3 | challenger | `L0_raw_rgat1` | 3 | 0.2914 [0.1764, 0.3567] | 0.2285 [0.1304, 0.2765] | 1.0246 [1.0028, 1.0935] | ✅ | 199 | 1.83 |
| 4 | challenger | `L2_lin3_rgat2` | 0.1 | 0.2447 [0.0020, 0.3494] | 0.4167 [0.3679, 0.4520] | 1.1008 [1.0087, 1.2767] | ❌ | 793 | 7.28 |
| 5 | challenger | `L2_lin3_rgat2` | 1 | 0.2313 [0.0279, 0.3177] | 0.3807 [0.3373, 0.4101] | 1.0848 [1.0053, 1.2364] | ❌ | 793 | 7.28 |

### 4.1 Ranked table (all 28 cells)

Sorted mid rec descending → strong rec descending → noise ratio ascending.

| role | Variant | wd | strong rec | mid rec | noise ratio | filter vs V1@0.1 | same-wd (diag) | vs 1.02 (diag) |
|---|---|---:|---|---|---|---|---|---|
| challenger | `L0_raw_rgat1` | 0.1 | 0.2823 [0.1542, 0.3433] | 0.3565 [0.2141, 0.4391] | 1.0357 [1.0047, 1.1309] | ❌ | ❌ | ❌ |
| challenger | `L0_raw_rgat1` | 1 | 0.2646 [0.1466, 0.3214] | 0.3351 [0.2014, 0.4122] | 1.0320 [1.0041, 1.1183] | ✅ | ❌ | ❌ |
| challenger | `L0_raw_rgat1` | 3 | 0.2285 [0.1304, 0.2765] | 0.2914 [0.1764, 0.3567] | 1.0246 [1.0028, 1.0935] | ✅ | ❌ | ❌ |
| challenger | `L2_lin3_rgat2` | 0.1 | 0.4167 [0.3679, 0.4520] | 0.2447 [0.0020, 0.3494] | 1.1008 [1.0087, 1.2767] | ❌ | ❌ | ❌ |
| challenger | `L2_lin3_rgat2` | 1 | 0.3807 [0.3373, 0.4101] | 0.2313 [0.0279, 0.3177] | 1.0848 [1.0053, 1.2364] | ❌ | ❌ | ❌ |
| challenger | `L1_lin3_rgat1` | 0.1 | 0.3614 [0.3061, 0.3922] | 0.2145 [0.0684, 0.2809] | 1.0599 [0.9985, 1.1361] | ❌ | ❌ | ❌ |
| challenger | `L1_lin3_rgat1` | 1 | 0.3331 [0.2815, 0.3596] | 0.1998 [0.0718, 0.2606] | 1.0490 [0.9968, 1.1145] | ❌ | ❌ | ❌ |
| challenger | `L2_lin3_rgat2` | 3 | 0.3036 [0.2721, 0.3272] | 0.1945 [0.0599, 0.2518] | 1.0529 [0.9996, 1.1570] | ❌ | ❌ | ❌ |
| challenger | `L1_mlp` | 0.1 | 0.2815 [0.2418, 0.3344] | 0.1742 [0.0811, 0.2178] | 1.0346 [0.9995, 1.0770] | ❌ | ❌ | ❌ |
| challenger | `L0_raw_rgat1` | 10 | 0.1331 [0.0825, 0.1596] | 0.1735 [0.1090, 0.2085] | 1.0082 [0.9985, 1.0393] | ✅ | ❌ | ✅ |
| challenger | `L1_lin3_rgat1` | 3 | 0.2752 [0.2317, 0.2970] | 0.1676 [0.0722, 0.2179] | 1.0309 [0.9942, 1.0761] | ✅ | ❌ | ❌ |
| challenger | `L1_mlp` | 1 | 0.2531 [0.2166, 0.3018] | 0.1564 [0.0788, 0.1944] | 1.0262 [0.9965, 1.0608] | ✅ | ❌ | ❌ |
| challenger | `L1_mlp` | 3 | 0.1969 [0.1676, 0.2378] | 0.1212 [0.0702, 0.1495] | 1.0131 [0.9927, 1.0359] | ✅ | ❌ | ✅ |
| challenger | `L2_lin3_rgat2` | 10 | 0.1192 [0.1110, 0.1289] | 0.0830 [0.0501, 0.0982] | 1.0058 [0.9952, 1.0254] | ✅ | ❌ | ✅ |
| challenger | `L1_lin3_rgat1` | 10 | 0.1327 [0.1110, 0.1446] | 0.0823 [0.0476, 0.1079] | 1.0044 [0.9911, 1.0178] | ✅ | ❌ | ✅ |
| challenger | `L1_mlp` | 10 | 0.0741 [0.0624, 0.0946] | 0.0450 [0.0344, 0.0549] | 0.9994 [0.9932, 1.0061] | ✅ | ✅ | ✅ |
| challenger | `V1_H8` | 0.1 | 0.0086 [-0.0002, 0.0258] | 0.0005 [-0.0012, 0.0018] | 1.0008 [0.9997, 1.0039] | ✅ | ✅ | ✅ |
| challenger | `V1_H8` | 1 | 0.0068 [-0.0002, 0.0196] | 0.0004 [-0.0007, 0.0014] | 1.0006 [0.9997, 1.0032] | ✅ | ✅ | ✅ |
| incumbent | `V1` | 3 | 0.0480 [0.0232, 0.0953] | 0.0004 [-0.0076, 0.0085] | 1.0068 [1.0027, 1.0118] | ✅ | ✅ | ✅ |
| challenger | `V1_H8` | 3 | 0.0034 [-0.0004, 0.0081] | 0.0001 [-0.0008, 0.0005] | 1.0004 [0.9994, 1.0023] | ✅ | ✅ | ✅ |
| challenger | `L1_nograph` | 10 | 0.0001 [-0.0001, 0.0004] | 0.0001 [-0.0004, 0.0007] | 0.9998 [0.9996, 1.0000] | ✅ | ✅ | ✅ |
| incumbent | `V1` | 10 | 0.0058 [0.0023, 0.0139] | 0.0001 [-0.0011, 0.0018] | 1.0000 [0.9988, 1.0006] | ✅ | ✅ | ✅ |
| challenger | `L1_nograph` | 3 | -0.0000 [-0.0002, 0.0001] | -0.0000 [-0.0007, 0.0005] | 0.9997 [0.9994, 1.0000] | ✅ | ✅ | ✅ |
| challenger | `L1_nograph` | 1 | -0.0001 [-0.0004, 0.0002] | -0.0000 [-0.0008, 0.0003] | 0.9997 [0.9993, 1.0000] | ✅ | ✅ | ✅ |
| challenger | `L1_nograph` | 0.1 | -0.0001 [-0.0005, 0.0002] | -0.0001 [-0.0008, 0.0003] | 0.9997 [0.9992, 1.0000] | ✅ | ✅ | ✅ |
| challenger | `V1_H8` | 10 | 0.0000 [-0.0004, 0.0002] | -0.0001 [-0.0009, 0.0004] | 1.0003 [0.9994, 1.0013] | ✅ | ❌ | ✅ |
| incumbent | `V1` | 1 | 0.0784 [0.0440, 0.1363] | -0.0063 [-0.0432, 0.0078] | 1.0208 [1.0080, 1.0388] | ✅ | ✅ | ❌ |
| incumbent | `V1` | 0.1 | 0.0971 [0.0599, 0.1639] | -0.0119 [-0.0723, 0.0098] | 1.0338 [1.0127, 1.0651] | ✅ | ✅ | ❌ |

### 4.2 Reference rows

| Reference | strong recoverable | mid recoverable | noise ratio |
|---|---|---|---|
| **V1** (PR #246 recorded) | 0.0978 [0.0614, 0.1649] | -0.0125 [-0.0757, 0.0101] | **1.0334 [1.0131, 1.0637]** |
| **E1** (PR #246 recorded) | 0.1132 [0.0475, 0.1979] | — | 1.0556 [1.0149, 1.1162] |
| **E3** (PR #246 recorded) | 0.2218 [0.1028, 0.3768] | — | **1.2357 [1.1679, 1.3089]** |
| **Head-only** (PR #246 recorded) | 0.0000 | −0.0000 | 1.0000 |
| **OLS** | 0 [ref] | 0 [ref] | 1.00 [ref] |
| **Oracle** | 1 [ref] | 1 [ref] | — |

In-harness V1@wd=0.1 (this run): strong 0.0971 [0.0599, 0.1639], mid -0.0119 [-0.0723, 0.0098], noise 1.0338 [1.0127, 1.0651]. Harness offset vs PR #246 recorded: strong -0.0007, mid +0.0006, noise +0.0004.

### 4.4 Commentary

1. Leading cell is challenger `L0_raw_rgat1` at wd=0.1. Vs in-harness V1@0.1: mid +0.3684 (0.3565 [0.2141, 0.4391] vs -0.0119 [-0.0723, 0.0098]), strong +0.1852 (0.2823 [0.1542, 0.3433] vs 0.0971 [0.0599, 0.1639]). Filter ❌.
2. Top two cells, per seed (`L0_raw_rgat1`@0.1 minus `L0_raw_rgat1`@1): mid mean +0.0214, 5/5 positive, min +0.0128, max +0.0268; strong mean +0.0176, 5/5 positive, min +0.0075, max +0.0219; noise ratio mean +0.0037, 5/5 positive, min +0.0002, max +0.0127. Separability is this within-seed difference, not whether the five-seed ranges overlap. This does not promote `L0`.
3. Capacity: leader `L0_raw_rgat1` has 199 params (1.83 per row) vs V1 50.21 per row (~41 from Part 1) and V1_H8 13.95 per row (~13).
4. Package caveat: the headline V1-vs-light comparison moves encoder depth, hidden width, decoder nonlinearity **and dropout** (0.1 on V1/V1_H8, 0.0 on light). It is a package comparison. Only L1_mlp vs L1_lin3_rgat1 (decoder), L1_lin3_rgat1 vs L1_nograph (graph), and L1_lin3_rgat1 vs L2_lin3_rgat2 (R-GAT depth) are single-variable.
5. Attribution at wd=0.1, per seed (left minus right; mean, sign count, min, max). Range overlap is not the separability test.
   - L1_mlp minus L1_lin3_rgat1 (decoder): mid mean -0.0403, 1/5 positive, min -0.0871, max +0.0127; strong mean -0.0799, 0/5 positive, min -0.1358, max -0.0577; noise mean -0.0253, 4/5 negative, min -0.0592, max +0.0010.
   - L1_lin3_rgat1 minus L1_nograph (graph): mid mean +0.2146, 5/5 positive, min +0.0681, max +0.2806; strong mean +0.3615, 5/5 positive, min +0.3060, max +0.3927; noise mean +0.0602, 4/5 positive, min -0.0013, max +0.1361.
   - L2_lin3_rgat2 minus L1_lin3_rgat1 (R-GAT depth): mid mean +0.0302, 3/5 positive, min -0.0663, max +0.0959; strong mean +0.0552, 5/5 positive, min +0.0389, max +0.0618; noise mean +0.0409, 4/5 positive, min -0.0050, max +0.1405.
   - Same-wd noise: 15 of 16 graph-bearing cells (L0, L1, L2, L1_mlp at four decays) are noisier than V1 at the matched decay. The exception is L1_mlp@10.
6. Same-wd reading for the leading challenger: noise vs V1 at wd=0.1 is ❌ (leader 1.0357 [1.0047, 1.1309]).
7. Filter: 21 cell(s) at or below V1@wd=0.1. Diagnostic `vs 1.02` is not the filter; V1's recorded 1.0334 fails it too.

**Fold-fingerprint status:** skipped: paired-manifest.json has no fold_combined_sha256; fingerprint parity not checked. Nested fold_fingerprints.noise_seed0.combined is recorded 4dc9982eede9f6680ced950e48f2e51a5695ca44a9e458b2e8839082001d6712; current make_fold produces 4bb4efdf915c141ca147e352c60bb28f8226f6399df540bb8ba0deb617f555c9 — not byte-identical to the recorded PR #246 run.

