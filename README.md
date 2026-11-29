# Fastlambert Next — experimental v0.2

Zero-revolution, unperturbed two-body Lambert solving in binary64. Cartesian endpoints and flight time in; both terminal velocity vectors out. Short- and long-way arcs, elliptic/parabolic/hyperbolic solutions, explicit statuses and analytic time-of-flight residual verification.

**Measured result:** on one AMD EPYC 9V74 CPU thread, the AVX-512 batch backend achieved **41.34–66.03 ns per full solve** in the primary held-out throughput benchmark: **3.64–5.80×** faster than ivLam2 v2.50's native zero-revolution batch API. This is batch throughput, not isolated-call latency. Independent 80-digit tests found maximum normalized velocity errors of **5.94e-15** over 10,436 cases and **1.64e-14** over a separate 3,252-case heterogeneous batch test. See [REPORT.md](REPORT.md) for distributions, raw files, limitations and competing accuracy statistics.

The substantive changes are a physics-normalized, offline-fitted polynomial residual expert that often needs **no root correction**, an eight-lane vector kernel, and cancellation-resistant geometry. This is not an MLP or a claim of a worldwide record.

## Build

```bash
make
```

Requires a C++17 compiler and Python 3 for the build script. The runtime core has no Python dependency. On compatible x86-64 Linux, the build selects AVX-512 plus glibc libmvec. Other platforms select the portable scalar backend automatically. `make portable` explicitly disables the architecture-specific batch backend. Native binaries are compiled for the build host; rebuild rather than moving them to a less-capable CPU. There is no runtime CPU dispatch. Windows is not tested.

**Apple Silicon does not use this AVX-512 backend.** The portable C++ core is provided, but no Apple Silicon timing or cross-platform validation was performed. Do not extrapolate the CPU benchmark to a Mac or to a GPU.

Do not compile with `-ffast-math`: invalid-input guards, compensated arithmetic and residual checks depend on IEEE semantics. Normal masked floating-point exceptions are assumed; an invalid SIMD lane may execute irrelevant arithmetic before falling back.

## Python batches

Requires NumPy. Run with `PYTHONPATH=python`, or add this project's `python` directory to the import path.

```python
import numpy as np
from fastlambert2 import solve_batch

solutions = solve_batch(
    r1=[5000.0, 10000.0, 2100.0],
    r2=[-14600.0, 2500.0, 7000.0],
    tof=np.linspace(1800.0, 7200.0, 100_000),
    mu=398600.4418,
    long_way=False,
)
assert solutions.failures == 0
v1, v2 = solutions.v1, solutions.v2   # (100000, 3), km/s
print(solutions.backend)
```

Endpoints can each be `(3,)` or `(N,3)`; time and direction can be scalar or `(N,)`. One common gravitational parameter is used per call. Output status must be checked. Array conversion, Python overhead and output allocation are not part of the native C++ benchmark. Use `solve_batch`, not a Python loop of single calls, to access the vector backend.

Status codes: `0` success; `1` invalid/unrepresentable input; `2` coincident/collinear geometry with unspecified plane; `3` convergence failure. Failure velocities are NaNs. `raise_on_failure=True` raises after computing the batch.

## C++ scalar

```cpp
#include <fastlambert_v2/lambert.hpp>
auto s = fastlambert_v2::solve(
    {5000.0, 10000.0, 2100.0}, {-14600.0, 2500.0, 7000.0},
    3600.0, 398600.4418, false);
if (s.status != fastlambert_v2::Status::success) {
    // Handle invalid/degenerate geometry or nonconvergence.
}
```

```bash
c++ -O3 -std=c++17 -Iinclude examples/minimal.cpp -o minimal
./minimal
```

The portable scalar implementation is header-only and allocation-free. Cache `prepare(r1,r2,mu,long_way)` when only flight time changes. The headline batch speedups do **not** apply to this scalar API; on mixed/broad workloads its tighter checks cost time.

## Native batch API

`include/fastlambert_v2/c_api.h` declares `fl2_batch`. It takes nonoverlapping, caller-owned row-major `N×3` endpoint and output arrays, `N` flight times and integer directions, and one common `mu`. `status` must have N elements. Optional `residual` has N doubles. Optional `counts` has **three** `size_t` entries: vector successes, scalar calls (including the tail), failures. Returns the failure count. `fl2_backend()` describes the selected build-time backend.

The older `fl_solve` and `fl_solve_batch` interfaces remain for reference compatibility. The latter is **scalar**, not the new accelerated path.

## Tests and reproduction

Core tests:

```bash
make test
```

Full comparison needs Linux, AVX-512, GNU Fortran, NumPy, SciPy and mpmath. Pinned reference source archives and licenses are bundled. These commands compile reference programs but do not install packages:

```bash
make references
DATA=references/v1/bench/third_party/ivLam2/ivLamV2p50_739981p74401/fortranInterface/ivLamTree_20210202_160219_i2d8.bin
taskset -c 0 ./bench/compare "$DATA" results/my_benchmark.json 131072 15 202611011337
python3 tests/precision.py --n 10000 --out results/my_precision.json
python3 tests/precision_mixed.py
python3 references/v1/tests/validate.py --lib build/libfastlambert2.so --json results/my_conic_validation.json
```

Choose an allowed CPU instead of `0` when affinity differs. The two committed final benchmark seeds are `202611011337` and `202611011338`. Reference initialization and random input generation are outside timing; full input geometry and terminal velocity reconstruction are inside timing. The benchmark intentionally measures steady-state throughput.

To regenerate the selected 147,456-byte residual expert on x86-64 Linux with extended-precision `long double`:

```bash
python3 tools/train_selected.py
```

It runs a long-double bisection teacher, fits the local polynomials, exports the selected header and probes 103,000 held-out/boundary inputs. Regeneration reproduced the committed coefficient header byte for byte in this environment. The general warm-start table generator is `tools/generate_predictor_dyadic.py` (default degree 4); changing its grid or degree also requires updating the specialized SIMD indexing code. The selected coefficients are already supplied, so training is unnecessary for ordinary use.

## Limits

This is an experimental numerical implementation, not flight-qualified software. No multi-revolution branches, perturbations, sensitivities, GPU kernel, AVX2/NEON kernel, explicit plane for collinear inputs, certified interval bound, or proven universal convergence is supplied. Most short-arc lanes avoid root correction after prediction, but **every accepted result still passes a computed analytical residual check**. That residual is a floating-point convergence diagnostic, not a formal bound on Cartesian error. Degenerate inputs and unrepresentable scales may be rejected. Nearly collinear *input uncertainty* remains an issue even when arithmetic accurately solves the given binary64 data.

The fitted expert is a spectral polynomial approximation, not a neural network. No MLP training or neural inference benchmark was performed in this experiment. Stronger arbitrary-precision accuracy, all-hardware superiority and an unrestricted 'world's fastest' claim are not established.

## Licensing and references

Core sources under `include/` and `src/`, wrapper, training code and original tests: MIT, copyright 2026 Lundeen Cahilly. Third-party sources retain their licenses. The comparison executable links **GPL-3.0-or-later ivLam2**; treat that benchmark as GPL, not as part of the MIT runtime library. FAT source is BSD; the extracted PyKEP kernel is MPL-2.0. The core itself does not link any of those reference solvers.

Primary references and pinned-source provenance:

- Russell ivLam2 v2.50: https://zenodo.org/records/18102116 ; official code page https://sites.utexas.edu/russell/publications/code/lambert/
- Izzo, *Revisiting Lambert's problem*: https://arxiv.org/abs/1403.2705
- PyKEP source pin, hashes and extraction: `references/v1/bench/fetch_references.py`, `references/v1/bench/REFERENCES.md`.
- Fortran Astrodynamics Toolkit Gooding/Izzo pin and wrapper changes: `references/gooding/provenance.json`, `references/gooding/README.md`.
