# Fastlambert Next: measured results and limitations

Experimental v0.2, November 1, 2026. Final production source was frozen before the two fresh-data throughput runs. No fast-math, GPU or multithreading was used. All timings below are **full Cartesian solve throughput**, not isolated-call latency. The fastest backend is eight-wide binary64 AVX-512 on one CPU thread.

## 1. Primary held-out speed comparison

CPU: **AMD EPYC 9V74 80-Core Processor**. GCC/GFortran **14.2.0**, `-O3 -march=native`, CPU affinity 0. 131,072 inputs per workload, 15 randomized timing rounds, two warmup passes, seed 202611011337. Output writes and residual guards are included. Reference initialization and input generation are excluded.

| Implementation | Mixed ns/solve | Short elliptic ns/solve | Broad ns/solve |
| --- | --- | --- | --- |
| Original v1 scalar | 263.624 | 224.459 | 260.310 |
| Next scalar | 286.917 | 199.250 | 281.166 |
| **Next AVX-512 batch** | 64.420 | 41.341 | 66.033 |
| ivLam2 individual API loop | 235.836 | 237.420 | 241.497 |
| ivLam2 native batch | 235.096 | 239.629 | 240.321 |
| FAT Gooding, fixed outputs | 440.490 | 489.153 | 429.782 |
| PyKEP assembled kernel | 288.335 | 320.226 | 295.379 |

| Workload | Million solves/s | vs ivLam2 batch | vs Gooding fixed | vs original v1 | Mean ± SD ns | Paired median vs ivLam2 | Paired wins |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Mixed | 15.523 | 3.649× | 6.838× | 4.092× | 66.327 ± 4.536 | 3.596× | 15/15 |
| Short elliptic | 24.189 | 5.796× | 11.832× | 5.429× | 42.824 ± 4.311 | 5.820× | 15/15 |
| Broad logarithmic times | 15.144 | 3.639× | 6.509× | 3.942× | 65.570 ± 3.557 | 3.753× | 15/15 |

SD is the sample standard deviation of **batch-average** times. It is not a per-call latency SD. Individual-call p99 latency was not measured in this new experiment; percentiles of batch averages must not be labeled per-call percentiles. Raw wall and thread-CPU samples are in `results/benchmark_final.json`. No trimming was used. The shared host introduces timing noise.

## 2. Independent-seed repeat

| Workload | Next batch ns | ivLam2 batch ns | Gooding ns | vs ivLam2 batch | Paired wins |
| --- | --- | --- | --- | --- | --- |
| Mixed | 64.385 | 231.883 | 435.816 | 3.601× | 15/15 |
| Short elliptic | 40.921 | 230.336 | 479.135 | 5.629× | 15/15 |
| Broad logarithmic times | 67.491 | 245.845 | 433.275 | 3.643× | 15/15 |

Repeat seed 202611011338, same sizes and method. Across both seeds there were **786,432 distinct benchmark inputs** and zero reported/nonfinite failures for all seven methods. Next won **90 of 90 paired rounds** versus ivLam2's native batch entry point. Those rounds are not independent hardware replications. Do not pool exploratory timings with these final runs.

## 3. Independent high-precision accuracy

The oracle recomputes endpoint geometry, flight time, the scalar root and both velocities with **80 decimal digits**, starting from the **exact binary64 Cartesian inputs**. It uses independent Python/mpmath arithmetic, a secant root solve, high-precision bisection fallback and its own residual verification. Seed selection from the tested solver does not certify accuracy; the oracle checks its own solution to substantially tighter precision. Zero-revolution root uniqueness avoids branch ambiguity for the supported inputs.

Error = `max(||v1-v1_reference||, ||v2-v2_reference||) / max(||v1_reference||, ||v2_reference||)`. Summary error statistics exclude failed or nonfinite returns, which are counted separately. Failures include intentional domain rejection by a reference API, not necessarily an implementation bug.

The main comparison has **10,436 cases**: 10,000 randomized conic cases, 252 structured cases, and 184 additional near-collinear adversarial cases. This is deliberately not a representative frequency distribution of ordinary missions. For the vector path in this suite, each case is repeated eight times because cases have different gravitational parameters; the distinct-lane test below closes that coverage gap.

| Implementation | Median relative error | p99 relative error | Maximum relative error | Failed/rejected/nonfinite |
| --- | --- | --- | --- | --- |
| Next scalar | 3.39453e-16 | 2.03357e-15 | 6.0822e-15 | 0 |
| Next AVX-512 batch | 4.03029e-16 | 2.35452e-15 | 5.94056e-15 | 0 |
| Original v1 | 3.83019e-16 | 7.54125e-09 | 0.0238071 | 0 |
| ivLam2 v2.50 | 2.44052e-16 | 8.0865e-14 | 0.0432496 | 155 |
| FAT Gooding fixed | 3.63177e-16 | 0.000154818 | 2.10348e+06 | 0 |
| FAT Izzo API | 5.51655e-16 | 1.66766e-05 | 1.68985 | 679 |

ivLam2 has the **better median** in this suite. The accuracy win is reduced tails and extreme-geometry failures, not pointwise superiority or precision beyond binary64. Some references use angle reconstruction or plane tolerances that are inappropriate for the adversarial extremes; these observations concern the pinned implementations, not every implementation of Gooding or Izzo.

### Separate heterogeneous-lane test

| Cases | Failures | Median error | p99 error | Maximum error | Scalar fallbacks |
| --- | --- | --- | --- | --- | --- |
| 3252 | 0 | 3.94768e-16 | 2.24929e-15 | 1.64379e-14 | 480 |

This test batches **different transfers together**, normalizes their common gravitational parameter to one, and compares every result to the same 80-digit oracle. It uses a third RNG seed. Its larger maximum, **1.64e-14**, is part of the result, not discarded. The combined 13,688 high-precision cases had zero Next failures. Full per-case errors: `precision_final.json` and `precision_mixed.json`.

### Near-collinear adversarial subset

| Implementation | Maximum normalized velocity error |
| --- | --- |
| Next scalar | 8.9978991e-16 |
| Next AVX-512 batch | 2.5674842e-15 |
| Original v1 | 0.023807057 |
| ivLam2 v2.50 | 0.043249592 |

The original v1 reaches 2.38% error on the exact supplied inputs, versus about 2.57e-15 for the new batch path on this subset. The previous explanation attributing all such loss to input conditioning was incomplete: subtracting rounded radii and constructing a plane from rounded unit vectors caused avoidable arithmetic loss. Compensated raw-vector determinants and stable radius differences remove much of it.

This does **not** recover an unrounded generating trajectory from uncertain measurements. Near-collinear geometry can amplify input uncertainty even when the mathematical problem defined by the rounded inputs is solved accurately. The separate analytic-orbit test uses that different target and error normalization.

## 4. Physical and software validation

| Test | Result |
| --- | --- |
| Analytic elliptic/parabolic/hyperbolic conic cases | 2252/2252; 0 failures |
| Independent DOP853 endpoint propagations | 120 |
| Maximum normalized propagated position error | 1.2810374e-10 |
| Native scalar checks | 689 passed |
| Native batch checks under ASan + UBSan | 4,489 passed |
| Native scalar checks under ASan + UBSan | 689 passed |
| Python native-backend API checks | 100 passed |
| Python separately compiled portable-backend checks | 100 passed |
| Selected expert coefficient regeneration | Byte-identical SHA-256 |
| Held-out/boundary expert-only probes | 103,000; maximum computed long-double relative TOF residual 6.12e-15 |

The sanitizer reruns reuse tests; they are not additional independent orbit cases. Leak detection was disabled (`ASAN_OPTIONS=detect_leaks=0`). No memory/undefined-behavior errors were reported. Python API checks cover broadcasting, tails, NaNs/infinities, invalid input, empty batches and failure handling.

## 5. How the speed and accuracy improvements work

### Physics-normalized learned residual, not a generic neural network

Write `q=c/s=1−lambda²`, `T=sqrt(2*mu/s³)*dt`, `tau=T/q`, `z=T²/q`, and `p=x*tau`. For positive lambda, `q<=0.4`, `z<=4`, remove the dominant behavior and fit a smooth residual R:

```text
p = 1 − z/4 + q*z*R(q,z)
x = p/tau
w = 1+x
```

The expert has 16×32 cells with degree-five tensor-product polynomials (36 doubles per cell), totaling **147,456 coefficient bytes**. Long-double bisection provides offline labels; spectral fitting and conversion to Horner form produce the runtime coefficients. No MLP is trained or executed. The current SIMD path selects this expert only when all eight lanes qualify; that is true for the short elliptic benchmark.

The expert predicts the answer closely enough to skip root correction on most covered inputs. The solver still evaluates the analytical time-of-flight equation; failing lanes use the corrected scalar solver. In the primary short benchmark 40 of 131,072 lanes went to scalar refinement. The direct-expert counter counts **attempts**, not certified accepts.

Outside the expert path, a **152,000-byte** dyadic quartic warm-start table feeds a vector Householder correction and a fresh residual check. Combined coefficient storage is **299,456 bytes (292.44 KiB)**, excluding code and tiny constants. Difficult lanes fall back to the scalar solver; this is neither a fixed unchecked neural answer nor a guarantee every possible input converges.

### Native vector execution

Eight independent full solves share AVX-512 instructions, with vector atan2/asinh from glibc libmvec and a short-series/Padé treatment near the parabolic region. Geometry is computed from each Cartesian pair inside the timed call; there is no hidden cached geometry in the reported comparison. No fast-math, thread parallelism or GPU offload is used. This is a major part of the speed gain, and is separate from the approximation contribution; these results do not isolate a numerical percentage attributable solely to learning.

### Accuracy engineering

Cross products use compensated differences of products on raw vectors. The radius difference is evaluated using `(r1_norm−r2_norm) = (r1_vector+r2_vector)·(r1_vector−r2_vector)/(r1_norm+r2_norm)` rather than subtracting nearly equal rounded norms. Near-radial velocity terms use stable weighted forms, and the elliptic time equation uses atan2 rather than cancellation-prone inverse-angle reconstruction.

The scalar solver targets a computed relative time residual of **2e-15** and can accept its best iterate at the rounding floor up to **8e-15**; the vector fast path requires **2e-15** before acceptance. This is tighter than v1’s 8e-14. It is still a floating-point convergence guard, not a rigorous Cartesian-error certificate.

## 6. Benchmark scope and honest limits

The scalar-only Next path is about 193–287 ns/solve in these runs and is **slower** than v1/ivLam2 on the mixed and broad workloads. Do not advertise the 3.6–5.8× throughput advantage as single-call latency. Tail and mixed-regime batches can trigger fallback and lose speed. AVX-512/libmvec is required for the winning measured route; a portable scalar backend is shipped, but Apple Silicon/NEON, AVX2, GPUs and other CPUs were not benchmarked.

ivLam2 is its real v2.50 implementation, using both individual and native zero-revolution batch entry points. Gooding is the pinned FAT implementation with allocations removed from its zero-revolution output wrapper, retaining the numerical routine. The PyKEP timing is its pinned scalar root kernel assembled with allocation-free geometry/reconstruction, **not** the public PyKEP object constructor. FAT Izzo appears in high-precision validation but is not an additional timing row here. Broader competitor features such as multiple revolutions and sensitivities are not implemented by Next.

No worldwide record, exhaustive proof of all-domain accuracy, rigorous error certification, GPU comparison or all-hardware win is established. Near machine precision, lowering every error simultaneously is not a meaningful promise; the measured improvement is substantial one-core batch throughput plus greatly better robustness in the tested tails.

## 7. Exact throughput distributions

| Workload | Radii | Angle | Time | Long-way fraction |
| --- | --- | --- | --- | --- |
| Mixed | r1,r2 independently log-uniform [0.5,2] | uniform [0.015, pi−0.015] | T log-uniform [0.03,30] | 50% |
| Short elliptic | r1 uniform [0.8,1.2], r2/r1 uniform [0.95,1.05] | uniform [0.01,0.4] | T/Tparabolic log-uniform [1.05,3] | 0% |
| Broad logarithmic times | same as mixed | same as mixed | T/Tparabolic log-uniform [0.002,10000] | 50% |

All have random 3D orientations, mu=1, and zero completed revolutions. Timed results include status processing and output storage. Original v1 and Next additionally write residuals. Native ivLam2 batch additionally computes its API-required revolution output. Different checks and APIs are intentionally retained rather than claiming identical instruction workloads.

## 8. Reproduction and provenance

See README.md for build, reference compilation, benchmark and validation commands. `results/benchmark_final.json` and `benchmark_repeat.json` retain every round; `results/timing_trials.csv` and `timing_summary.csv` expose those values without parsing JSON. `MANIFEST.sha256` identifies shipped source and reports. Training output provenance and exploratory files are labeled separately in `results/EXPERIMENTS.md`.

Algorithm papers and compared software are cited in `REFERENCES.bib`. Exact pinned versions, source hashes, licenses, and wrapper changes are recorded in `references/v1/bench/reference_provenance.json` and `references/gooding/provenance.json`.
