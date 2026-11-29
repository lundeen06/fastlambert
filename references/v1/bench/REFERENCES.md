# Reproducing the reference comparisons

The primary benchmark compares **both terminal velocity vectors from Cartesian
endpoint positions and flight time**. Both solvers receive exactly the same input
arrays, use double precision and `mu=1`, and run on one thread. Geometry caching is
reported as a separate workload. Initialization, coefficient loading, and input
generation are outside the timed section.

## Reference implementations

**ivLam2 2.50** is Ryan P. Russell's actual Fortran implementation, downloaded
from the author's [Zenodo release](https://zenodo.org/records/18102116). The
benchmark calls its public zero-revolution entry point. The numerical source,
parameters, and interpolation coefficients are unchanged. CR bytes and the final
Ctrl-Z byte are removed to make the distributed text compile portably. The
reference is compiled with GNU Fortran 13.3, `-O3 -march=native
-ffree-line-length-none`, with neither fast-math nor OpenMP enabled. Its GPLv3-or-
later license is retained beside the source. The coefficient file occupies
1,037,510 bytes and is loaded before timing.

Early exploratory JSON files record an additional `-fPIC` flag. The final native
executable comparison removes that unnecessary flag so that the reference can
benefit from ordinary executable compilation; historical measurements retain
their original settings.

**PyKEP's extracted root kernel** comes from ESA's source at commit
`bb3ac329decb3a31b6cdc3ac308260b1005d9cbc`. Its initial guesses, time-of-flight
expressions, derivatives, stopping rule, and Householder updates are preserved.
Only namespace/class names, declarations, and `inline` specifiers are adapted.
This measures scalar root solving from lambda and normalized flight time. It is
**not a benchmark of PyKEP's complete constructor or Python API**. The excerpt
retains its MPL-2.0 license and is generated reproducibly by
`extract_pykep_kernel.py` from a verified upstream SHA-256.

Exact URLs, versions, licenses, hashes, and build settings are recorded in
`reference_provenance.json`. These references are benchmark dependencies; neither
is needed to use the MIT-licensed fastlambert core. The executable linking ivLam2
is GPLv3-or-later.

## Build and run

With Python 3, GNU Fortran, and a C++17 compiler installed:

```sh
python3 bench/fetch_references.py
g++ -std=c++17 -O3 -march=native -Iinclude bench/benchmark.cpp \
  bench/third_party/ivLam2/ivLamV2p50_739981p74401/fortranInterface/ivLamRuntime.o \
  -lgfortran -lquadmath -o bench/benchmark
taskset -c 0 ./bench/benchmark \
  bench/third_party/ivLam2/ivLamV2p50_739981p74401/fortranInterface/ivLamTree_20210202_160219_i2d8.bin \
  131072 11 results/benchmark.json
```

Use an available CPU in place of CPU 0, or omit `taskset` on systems without it.
The recorded environment had the runtime shared object but not its development
link; that run linked `/usr/lib/x86_64-linux-gnu/libgfortran.so.5` directly instead
of `-lgfortran`. If GNU Fortran is available under another path, pass
`--fortran /path/to/gfortran` to the fetch script.

For an ablation using analytic initial guesses, compile with
`-DFASTLAMBERT_DISABLE_PREDICTOR` and write the results to a different JSON file.
Run performance measurements serially, with other heavy computation stopped.

## What is measured

The fixed-seed inputs cover three stated distributions, with 131,072 independent
problems per distribution in the recorded runs. All geometric planes receive
random three-dimensional rotations. The full-velocity comparison checks success
flags and velocity disagreement before measuring performance. It records
predictor coverage, correction counts, fallback frequency, and the reported
time-of-flight residual. Separate independent numerical validation lives in
`tests/validate.py`.

Each throughput method is warmed twice. Method order is randomized within every
trial. All six output velocity components contribute to a consumed checksum.
Wall time and thread CPU time are both retained, along with every raw trial.
Thread CPU time excludes descheduled intervals; it still reflects cache behavior,
memory stalls, and clock frequency. Paired speed ratios compare methods within
the same randomized trial. Reported trial p10/p90 values describe variation among
whole sweeps and **are not per-call latency percentiles**.

A separate measurement samples 8,192 random single calls per method and input
distribution. Full solves use noinline wrappers and compiler fences, with paired
method order randomized for every input. Raw median, p95, p99, minimum, and maximum
times include the wrapper and clock-reading overhead. An empty timing bracket is
measured separately; its cost is not subtracted from the reported percentiles.
Operating-system interruptions affect these tails, particularly on shared hosts.

These measurements establish performance on the stated workloads and hardware.
They do not establish an unrestricted world speed record or compare GPU batch
throughput, multirevolution solving, every published implementation, or every
accuracy target.

## Mathematical references

- D. Izzo, [Revisiting Lambert's problem](https://www.esa.int/gsp/ACT/doc/MAD/pub/ACT-RPR-MAD-2014-RevisitingLambertProblem.pdf), *Celestial Mechanics and Dynamical Astronomy* 121, 1–15 (2015), DOI 10.1007/s10569-014-9587-y.
- R. P. Russell, [On the Solution to Every Lambert Problem](https://doi.org/10.1007/s10569-019-9927-z), *Celestial Mechanics and Dynamical Astronomy* 131, 50 (2019).
- R. P. Russell, [Complete Lambert Solver Including Second-Order Sensitivities](https://doi.org/10.2514/1.G006089), *Journal of Guidance, Control, and Dynamics* 45(2), 196–212 (2022).
- The author's [Lambert code and paper page](https://sites.utexas.edu/russell/publications/code/lambert/) explains the interpolation approach used by ivLam2.
