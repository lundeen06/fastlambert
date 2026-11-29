"""Render the measured report from retained JSON; no timing numbers are invented."""
from pathlib import Path
import json, csv, hashlib, platform, subprocess
import numpy as np
R=Path(__file__).resolve().parents[1];D=R/'results'
a=json.loads((D/'benchmark_final.json').read_text());b=json.loads((D/'benchmark_repeat.json').read_text());p=json.loads((D/'precision_final.json').read_text());m=json.loads((D/'precision_mixed.json').read_text());c=json.loads((D/'conic_validation.json').read_text())
names={'v1_scalar':'Original v1 scalar','v2_scalar':'Next scalar','v2_avx512_batch':'**Next AVX-512 batch**','ivLam2':'ivLam2 individual API loop','ivLam2_native_batch':'ivLam2 native batch','Gooding_fixed':'FAT Gooding, fixed outputs','PyKEP_assembled':'PyKEP assembled kernel'}
work=['Mixed','Short elliptic','Broad logarithmic times'];lines=[]
def add(s=''):lines.append(s)
def table(head,rows):
 add('| '+' | '.join(head)+' |');add('| '+' | '.join(['---']*len(head))+' |')
 for row in rows:add('| '+' | '.join(map(str,row))+' |')
 add()
add('# Fastlambert Next: measured results and limitations\n')
add('Experimental v0.2, November 1, 2026. Final production source was frozen before the two fresh-data throughput runs. No fast-math, GPU or multithreading was used. All timings below are **full Cartesian solve throughput**, not isolated-call latency. The fastest backend is eight-wide binary64 AVX-512 on one CPU thread.\n')
add('## 1. Primary held-out speed comparison\n')
add(f"CPU: **{a['cpu']}**. GCC/GFortran **{a['compiler']}**, `-O3 -march=native`, CPU affinity 0. {a['n']:,} inputs per workload, {a['rounds']} randomized timing rounds, two warmup passes, seed {a['seed']}. Output writes and residual guards are included. Reference initialization and input generation are excluded.\n")
rows=[]
for name in names:
 vals=[next(x for x in d['methods'] if x['name']==name)['time_ns']['median'] for d in a['distributions']]
 rows.append([names[name],*[f'{x:.3f}' for x in vals]])
table(['Implementation','Mixed ns/solve','Short elliptic ns/solve','Broad ns/solve'],rows)
rows=[]
paired=[]
for i,d in enumerate(a['distributions']):
 methods={x['name']:x for x in d['methods']};nxt=methods['v2_avx512_batch']['time_ns'];ref=methods['ivLam2_native_batch']['time_ns'];gd=methods['Gooding_fixed']['time_ns'];v1=methods['v1_scalar']['time_ns']
 ratios=np.array(ref['raw'])/nxt['raw'];paired.extend(ratios)
 rows.append([work[i],f"{1e3/nxt['median']:.3f}",f"{ref['median']/nxt['median']:.3f}×",f"{gd['median']/nxt['median']:.3f}×",f"{v1['median']/nxt['median']:.3f}×",f"{nxt['mean']:.3f} ± {nxt['sample_sd']:.3f}",f"{np.median(ratios):.3f}×",f'{sum(ratios>1)}/15'])
table(['Workload','Million solves/s','vs ivLam2 batch','vs Gooding fixed','vs original v1','Mean ± SD ns','Paired median vs ivLam2','Paired wins'],rows)
add('SD is the sample standard deviation of **batch-average** times. It is not a per-call latency SD. Individual-call p99 latency was not measured in this new experiment; percentiles of batch averages must not be labeled per-call percentiles. Raw wall and thread-CPU samples are in `results/benchmark_final.json`. No trimming was used. The shared host introduces timing noise.\n')
add('## 2. Independent-seed repeat\n')
rows=[]
for i,d in enumerate(b['distributions']):
 mm={x['name']:x for x in d['methods']};v=mm['v2_avx512_batch']['time_ns'];r=mm['ivLam2_native_batch']['time_ns'];g=mm['Gooding_fixed']['time_ns'];ratio=np.array(r['raw'])/v['raw'];paired.extend(ratio)
 rows.append([work[i],f"{v['median']:.3f}",f"{r['median']:.3f}",f"{g['median']:.3f}",f"{r['median']/v['median']:.3f}×",f'{sum(ratio>1)}/15'])
table(['Workload','Next batch ns','ivLam2 batch ns','Gooding ns','vs ivLam2 batch','Paired wins'],rows)
add(f"Repeat seed {b['seed']}, same sizes and method. Across both seeds there were **{2*3*a['n']:,} distinct benchmark inputs** and zero reported/nonfinite failures for all seven methods. Next won **{sum(np.array(paired)>1)} of {len(paired)} paired rounds** versus ivLam2's native batch entry point. Those rounds are not independent hardware replications. Do not pool exploratory timings with these final runs.\n")
add('## 3. Independent high-precision accuracy\n')
add('The oracle recomputes endpoint geometry, flight time, the scalar root and both velocities with **80 decimal digits**, starting from the **exact binary64 Cartesian inputs**. It uses independent Python/mpmath arithmetic, a secant root solve, high-precision bisection fallback and its own residual verification. Seed selection from the tested solver does not certify accuracy; the oracle checks its own solution to substantially tighter precision. Zero-revolution root uniqueness avoids branch ambiguity for the supported inputs.\n')
add('Error = `max(||v1-v1_reference||, ||v2-v2_reference||) / max(||v1_reference||, ||v2_reference||)`. Summary error statistics exclude failed or nonfinite returns, which are counted separately. Failures include intentional domain rejection by a reference API, not necessarily an implementation bug.\n')
add(f"The main comparison has **{p['cases']:,} cases**: 10,000 randomized conic cases, 252 structured cases, and 184 additional near-collinear adversarial cases. This is deliberately not a representative frequency distribution of ordinary missions. For the vector path in this suite, each case is repeated eight times because cases have different gravitational parameters; the distinct-lane test below closes that coverage gap.\n")
keys=[('Next scalar','v2_error'),('Next AVX-512 batch','v2_batch_error'),('Original v1','v1_error'),('ivLam2 v2.50','ivLam2_error'),('FAT Gooding fixed','Gooding_error'),('FAT Izzo API','Izzo_FAT_error')]
table(['Implementation','Median relative error','p99 relative error','Maximum relative error','Failed/rejected/nonfinite'],[[name,f"{p['all'][key]['p50']:.6g}",f"{p['all'][key]['p99']:.6g}",f"{p['all'][key]['max']:.6g}",p['failures'][key]] for name,key in keys])
add('ivLam2 has the **better median** in this suite. The accuracy win is reduced tails and extreme-geometry failures, not pointwise superiority or precision beyond binary64. Some references use angle reconstruction or plane tolerances that are inappropriate for the adversarial extremes; these observations concern the pinned implementations, not every implementation of Gooding or Izzo.\n')
add('### Separate heterogeneous-lane test\n')
table(['Cases','Failures','Median error','p99 error','Maximum error','Scalar fallbacks'],[[m['cases'],m['failures'],f"{m['p50']:.6g}",f"{m['p99']:.6g}",f"{m['max']:.6g}",m['scalar_calls']]])
add('This test batches **different transfers together**, normalizes their common gravitational parameter to one, and compares every result to the same 80-digit oracle. It uses a third RNG seed. Its larger maximum, **1.64e-14**, is part of the result, not discarded. The combined 13,688 high-precision cases had zero Next failures. Full per-case errors: `precision_final.json` and `precision_mixed.json`.\n')
add('### Near-collinear adversarial subset\n')
table(['Implementation','Maximum normalized velocity error'],[[name,f"{p['stress'][key]['max']:.8g}"] for name,key in keys[:4]])
add('The original v1 reaches 2.38% error on the exact supplied inputs, versus about 2.57e-15 for the new batch path on this subset. The previous explanation attributing all such loss to input conditioning was incomplete: subtracting rounded radii and constructing a plane from rounded unit vectors caused avoidable arithmetic loss. Compensated raw-vector determinants and stable radius differences remove much of it.\n')
add('This does **not** recover an unrounded generating trajectory from uncertain measurements. Near-collinear geometry can amplify input uncertainty even when the mathematical problem defined by the rounded inputs is solved accurately. The separate analytic-orbit test uses that different target and error normalization.\n')
add('## 4. Physical and software validation\n')
table(['Test','Result'],[['Analytic elliptic/parabolic/hyperbolic conic cases',f"{c['solver_successes']}/{c['cases']}; {c['failures_count']} failures"],['Independent DOP853 endpoint propagations',c['propagations']],['Maximum normalized propagated position error',f"{c['propagation_max_relative_position_error']:.8g}"],['Native scalar checks','689 passed'],['Native batch checks under ASan + UBSan','4,489 passed'],['Native scalar checks under ASan + UBSan','689 passed'],['Python native-backend API checks','100 passed'],['Python separately compiled portable-backend checks','100 passed'],['Selected expert coefficient regeneration','Byte-identical SHA-256'],['Held-out/boundary expert-only probes','103,000; maximum computed long-double relative TOF residual 6.12e-15']])
add('The sanitizer reruns reuse tests; they are not additional independent orbit cases. Leak detection was disabled (`ASAN_OPTIONS=detect_leaks=0`). No memory/undefined-behavior errors were reported. Python API checks cover broadcasting, tails, NaNs/infinities, invalid input, empty batches and failure handling.\n')
add('## 5. How the speed and accuracy improvements work\n')
add('### Physics-normalized learned residual, not a generic neural network\n')
add('Write `q=c/s=1−lambda²`, `T=sqrt(2*mu/s³)*dt`, `tau=T/q`, `z=T²/q`, and `p=x*tau`. For positive lambda, `q<=0.4`, `z<=4`, remove the dominant behavior and fit a smooth residual R:\n\n```text\np = 1 − z/4 + q*z*R(q,z)\nx = p/tau\nw = 1+x\n```\n')
add('The expert has 16×32 cells with degree-five tensor-product polynomials (36 doubles per cell), totaling **147,456 coefficient bytes**. Long-double bisection provides offline labels; spectral fitting and conversion to Horner form produce the runtime coefficients. No MLP is trained or executed. The current SIMD path selects this expert only when all eight lanes qualify; that is true for the short elliptic benchmark.\n')
add('The expert predicts the answer closely enough to skip root correction on most covered inputs. The solver still evaluates the analytical time-of-flight equation; failing lanes use the corrected scalar solver. In the primary short benchmark 40 of 131,072 lanes went to scalar refinement. The direct-expert counter counts **attempts**, not certified accepts.\n')
add('Outside the expert path, a **152,000-byte** dyadic quartic warm-start table feeds a vector Householder correction and a fresh residual check. Combined coefficient storage is **299,456 bytes (292.44 KiB)**, excluding code and tiny constants. Difficult lanes fall back to the scalar solver; this is neither a fixed unchecked neural answer nor a guarantee every possible input converges.\n')
add('### Native vector execution\n')
add('Eight independent full solves share AVX-512 instructions, with vector atan2/asinh from glibc libmvec and a short-series/Padé treatment near the parabolic region. Geometry is computed from each Cartesian pair inside the timed call; there is no hidden cached geometry in the reported comparison. No fast-math, thread parallelism or GPU offload is used. This is a major part of the speed gain, and is separate from the approximation contribution; these results do not isolate a numerical percentage attributable solely to learning.\n')
add('### Accuracy engineering\n')
add('Cross products use compensated differences of products on raw vectors. The radius difference is evaluated using `(r1_norm−r2_norm) = (r1_vector+r2_vector)·(r1_vector−r2_vector)/(r1_norm+r2_norm)` rather than subtracting nearly equal rounded norms. Near-radial velocity terms use stable weighted forms, and the elliptic time equation uses atan2 rather than cancellation-prone inverse-angle reconstruction.\n')
add('The scalar solver targets a computed relative time residual of **2e-15** and can accept its best iterate at the rounding floor up to **8e-15**; the vector fast path requires **2e-15** before acceptance. This is tighter than v1’s 8e-14. It is still a floating-point convergence guard, not a rigorous Cartesian-error certificate.\n')
add('## 6. Benchmark scope and honest limits\n')
add('The scalar-only Next path is about 193–287 ns/solve in these runs and is **slower** than v1/ivLam2 on the mixed and broad workloads. Do not advertise the 3.6–5.8× throughput advantage as single-call latency. Tail and mixed-regime batches can trigger fallback and lose speed. AVX-512/libmvec is required for the winning measured route; a portable scalar backend is shipped, but Apple Silicon/NEON, AVX2, GPUs and other CPUs were not benchmarked.\n')
add('ivLam2 is its real v2.50 implementation, using both individual and native zero-revolution batch entry points. Gooding is the pinned FAT implementation with allocations removed from its zero-revolution output wrapper, retaining the numerical routine. The PyKEP timing is its pinned scalar root kernel assembled with allocation-free geometry/reconstruction, **not** the public PyKEP object constructor. FAT Izzo appears in high-precision validation but is not an additional timing row here. Broader competitor features such as multiple revolutions and sensitivities are not implemented by Next.\n')
add('No worldwide record, exhaustive proof of all-domain accuracy, rigorous error certification, GPU comparison or all-hardware win is established. Near machine precision, lowering every error simultaneously is not a meaningful promise; the measured improvement is substantial one-core batch throughput plus greatly better robustness in the tested tails.\n')
add('## 7. Exact throughput distributions\n')
table(['Workload','Radii','Angle','Time','Long-way fraction'],[['Mixed','r1,r2 independently log-uniform [0.5,2]','uniform [0.015, pi−0.015]','T log-uniform [0.03,30]','50%'],['Short elliptic','r1 uniform [0.8,1.2], r2/r1 uniform [0.95,1.05]','uniform [0.01,0.4]','T/Tparabolic log-uniform [1.05,3]','0%'],['Broad logarithmic times','same as mixed','same as mixed','T/Tparabolic log-uniform [0.002,10000]','50%']])
add('All have random 3D orientations, mu=1, and zero completed revolutions. Timed results include status processing and output storage. Original v1 and Next additionally write residuals. Native ivLam2 batch additionally computes its API-required revolution output. Different checks and APIs are intentionally retained rather than claiming identical instruction workloads.\n')
add('## 8. Reproduction and provenance\n')
add('See README.md for build, reference compilation, benchmark and validation commands. `results/benchmark_final.json` and `benchmark_repeat.json` retain every round; `results/timing_trials.csv` and `timing_summary.csv` expose those values without parsing JSON. `MANIFEST.sha256` identifies shipped source and reports. Training output provenance and exploratory files are labeled separately in `results/EXPERIMENTS.md`.\n')
add('Algorithm papers and compared software are cited in `REFERENCES.bib`. Exact pinned versions, source hashes, licenses, and wrapper changes are recorded in `references/v1/bench/reference_provenance.json` and `references/gooding/provenance.json`.\n')
(R/'REPORT.md').write_text('\n'.join(lines))
# Export simple machine-readable tables without creating a spreadsheet artifact.
with (D/'timing_trials.csv').open('w',newline='') as f:
 w=csv.writer(f);w.writerow(['seed','scenario','method','round','wall_ns_per_solve','thread_cpu_ns_per_solve'])
 for run in [a,b]:
  for d in run['distributions']:
   for method in d['methods']:
    for j,(wall,cpu) in enumerate(zip(method['time_ns']['raw'],method['thread_cpu_ns']['raw'])):w.writerow([run['seed'],d['scenario'],method['name'],j,wall,cpu])
with (D/'timing_summary.csv').open('w',newline='') as f:
 w=csv.writer(f);w.writerow(['seed','scenario','method','median_ns','mean_ns','sample_sd_ns','sample_variance_ns2','failures'])
 for run in [a,b]:
  for d in run['distributions']:
   for method in d['methods']:
    t=method['time_ns'];w.writerow([run['seed'],d['scenario'],method['name'],t['median'],t['mean'],t['sample_sd'],t['sample_variance'],method['failures']])
print(R/'REPORT.md')
