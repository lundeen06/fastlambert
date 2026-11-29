# fastlambert-next

A fast, zero-revolution Lambert solver for large CPU batches. Cartesian endpoints and flight time go in; both terminal velocity vectors come out.

On one AMD EPYC 9V74 thread, the AVX-512 backend sustained **15.1–24.2 million full solves/second**: **3.6–5.8× faster than ivLam2's native batch API** and **6.5–11.8× faster than Gooding** in the measured workloads. Every accepted result still passes an analytical time-of-flight residual check.

**Fastlambert Next was the fastest implementation in this benchmark on all three workloads.**

![Single-thread throughput comparison](https://raw.githubusercontent.com/lundeen06/fastlambert-next/main/assets/throughput-comparison.svg)

These are steady-state batch-throughput results on one machine, not isolated-call latency or an all-hardware world record. The winning path requires x86-64 Linux, AVX-512, and glibc libmvec. See the [full report](REPORT.md) for the exact distributions, raw trials, compiler flags, limitations, and independent-seed repeat.

## Install

Install the portable Python package directly from GitHub:

```bash
pip install "fastlambert-next @ git+https://github.com/lundeen06/fastlambert-next.git"
```

Or, from a clone:

```bash
pip install .
```

The default pip build is portable. On a compatible x86-64 Linux machine, opt into the measured AVX-512 backend:

```bash
FASTLAMBERT2_NATIVE=1 pip install .
```

Native builds use `-march=native` and must remain on a compatible CPU. The package requires Python 3.9+, NumPy, and a C++17 compiler. Windows is not tested.

## Use

```python
import numpy as np
from fastlambert2 import solve_batch

solution = solve_batch(
    r1=[5000.0, 10000.0, 2100.0],
    r2=[-14600.0, 2500.0, 7000.0],
    tof=np.linspace(1800.0, 7200.0, 100_000),
    mu=398600.4418,
)

assert solution.failures == 0
print(solution.v1.shape, solution.backend)
```

`r1` and `r2` may be `(3,)` or `(N, 3)`; `tof` and `long_way` may be scalars or `(N,)`. Use one consistent unit system. Status codes are `0` success, `1` invalid input, `2` unspecified plane, and `3` nonconvergence. Failed rows contain NaNs.

Use `solve_batch`, not a Python loop, to reach the vector backend. Python conversion and allocation are not included in the native C++ timings.

## Comparison

Median nanoseconds per complete Cartesian solve, including geometry, residual verification, both terminal velocities, and output writes:

| Implementation | Mixed | Short elliptic | Broad time |
| --- | ---: | ---: | ---: |
| **Fastlambert Next AVX-512** | **64.4** | **41.3** | **66.0** |
| ivLam2 native batch | 235.1 | 239.6 | 240.3 |
| ivLam2 individual API | 235.8 | 237.4 | 241.5 |
| PyKEP assembled kernel | 288.3 | 320.2 | 295.4 |
| Fastlambert v1 scalar | 263.6 | 224.5 | 260.3 |
| Fastlambert Next scalar | 286.9 | 199.3 | 281.2 |
| Gooding, fixed-output FAT wrapper | 440.5 | 489.2 | 429.8 |

The primary run used 131,072 inputs per workload and 15 randomized rounds. A second seed reproduced the advantage; across both seeds Fastlambert Next won all **90/90 paired rounds** against ivLam2 native batch, with zero reported failures across 786,432 benchmark inputs.

The comparison uses the real ivLam2 v2.50 zero-revolution batch entry point, a pinned PyKEP/Izzo kernel, and pinned Gooding and Izzo implementations from the Fortran Astrodynamics Toolkit. PyKEP is an allocation-free assembled C++ kernel here, not its Python object constructor. FAT Izzo is included in the accuracy suite; the retained throughput run timed PyKEP's Izzo kernel instead. Competitors support features Fastlambert Next does not, including multiple revolutions and sensitivities.

## Accuracy

![High-precision accuracy and robustness comparison](https://raw.githubusercontent.com/lundeen06/fastlambert-next/main/assets/accuracy-comparison.svg)

An independent 80-decimal-digit oracle checked 10,436 cases, including deliberately adversarial near-collinear geometry:

| Implementation | Median error | p99 error | Maximum error | Failed/rejected |
| --- | ---: | ---: | ---: | ---: |
| **Fastlambert Next AVX-512** | 4.03e-16 | **2.35e-15** | **5.94e-15** | **0** |
| Fastlambert Next scalar | 3.39e-16 | 2.03e-15 | 6.08e-15 | 0 |
| ivLam2 v2.50 | **2.44e-16** | 8.09e-14 | 4.32e-2 | 155 |
| Fastlambert v1 | 3.83e-16 | 7.54e-9 | 2.38e-2 | 0 |
| Gooding, FAT | 3.63e-16 | 1.55e-4 | 2.10e6 | 0 |
| Izzo, FAT | 5.52e-16 | 1.67e-5 | 1.69 | 679 |

Error is the larger terminal-velocity norm error divided by the larger reference terminal speed. Failures are counted separately from percentiles. ivLam2 has the best median; Fastlambert Next's advantage is its much tighter error tail and zero failures in this adversarial suite. A separate 3,252-case heterogeneous SIMD test had zero failures and maximum error `1.64e-14`.

## How it works

1. Reduce the Cartesian problem to nondimensional geometry and time variables.
2. Predict the scalar root with an offline-fitted, 147 KiB polynomial residual expert.
3. Solve eight independent transfers together with AVX-512.
4. Verify the analytical time-of-flight residual and send difficult lanes to a corrected scalar fallback.
5. Reconstruct both velocity vectors with cancellation-resistant geometry.

This is learned function approximation, but it is not an MLP: training discovers compact polynomial coefficients, and runtime inference is ordinary arithmetic. The solver also carries a general 152 KiB warm-start table outside the expert domain.

## C++

The portable scalar solver is header-only:

```cpp
#include <fastlambert_v2/lambert.hpp>

auto result = fastlambert_v2::solve(
    {5000.0, 10000.0, 2100.0},
    {-14600.0, 2500.0, 7000.0},
    3600.0,
    398600.4418,
    false
);
```

```bash
make
c++ -O3 -std=c++17 -Iinclude examples/minimal.cpp -o minimal
./minimal
```

The C batch ABI is declared in [`include/fastlambert_v2/c_api.h`](include/fastlambert_v2/c_api.h). Do not compile with `-ffast-math`; input guards, compensated arithmetic, and residual checks depend on IEEE behavior.

## Reproduce

```bash
make test
python3 tools/plot_results.py
```

The full competitor benchmark additionally requires x86-64 Linux, AVX-512, GNU Fortran, SciPy, and mpmath:

```bash
make references
DATA=references/v1/bench/third_party/ivLam2/ivLamV2p50_739981p74401/fortranInterface/ivLamTree_20210202_160219_i2d8.bin
taskset -c 0 ./bench/compare "$DATA" results/my_benchmark.json 131072 15 202611011337
python3 tests/precision.py --n 10000 --out results/my_precision.json
python3 tests/precision_mixed.py
```

Raw timing rounds live in [`results/benchmark_final.json`](results/benchmark_final.json) and [`results/benchmark_repeat.json`](results/benchmark_repeat.json). The figures are generated from committed CSV/JSON by [`tools/plot_results.py`](tools/plot_results.py).

To build and validate the Python distribution:

```bash
python -m build
python -m twine check dist/*
```

## Scope

Fastlambert Next currently supports zero-revolution, unperturbed two-body transfers in binary64. It does not provide multi-revolution branches, perturbations, sensitivities, a GPU kernel, AVX2/NEON dispatch, an explicit plane for collinear inputs, interval-certified errors, or flight qualification. The portable scalar backend is included, but the headline speedup does not apply to it.

## References

The formulation and comparison build on the major modern Lambert solvers:

- R. H. Gooding, [“A Procedure for the Solution of Lambert's Orbital Boundary-Value Problem”](https://doi.org/10.1007/BF00049511), *Celestial Mechanics and Dynamical Astronomy* 48, 145–165 (1990).
- D. Izzo, [“Revisiting Lambert's Problem”](https://doi.org/10.1007/s10569-014-9587-y), *Celestial Mechanics and Dynamical Astronomy* 121, 1–15 (2015); [open manuscript](https://arxiv.org/abs/1403.2705).
- R. P. Russell, [“On the Solution to Every Lambert Problem”](https://doi.org/10.1007/s10569-019-9927-z), *Celestial Mechanics and Dynamical Astronomy* 131, 50 (2019).
- R. P. Russell, [“Complete Lambert Solver Including Second-Order Sensitivities”](https://doi.org/10.2514/1.G006089), *Journal of Guidance, Control, and Dynamics* 45(2), 196–212 (2022).

Compared software is pinned to [ivLam2 v2.50 on Zenodo](https://doi.org/10.5281/zenodo.18102116), [PyKEP commit `bb3ac32`](https://github.com/esa/pykep/tree/bb3ac329decb3a31b6cdc3ac308260b1005d9cbc), and [Fortran Astrodynamics Toolkit commit `3cf0a0a`](https://github.com/jacobwilliams/Fortran-Astrodynamics-Toolkit/tree/3cf0a0a8ba2abf8bc4995c6da5b6abae07b45a0a). Exact source hashes and wrapper changes are recorded under [`references/`](references/). BibTeX is available in [`REFERENCES.bib`](REFERENCES.bib), and project citation metadata is in [`CITATION.cff`](CITATION.cff).

## License

The Fastlambert core and Python package are MIT licensed. Third-party benchmark sources retain their original licenses. In particular, the comparison executable links GPL-3.0-or-later ivLam2; it is not part of the MIT runtime package.
