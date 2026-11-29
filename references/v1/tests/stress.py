#!/usr/bin/env python3
"""Targeted floating-point conditioning and high-energy stress diagnostics.

This is intentionally separate from the ordinary accuracy suite: at angles
near 1e-14 radians, rounded endpoints contain too little information to recover
the original orbit accurately. A small scalar TOF residual cannot repair that
loss of input information. Report raw errors and their dependence on angle.

Run: python3 tests/stress.py --json results/stress.json
"""
import argparse
from collections import Counter
import json
import math
from pathlib import Path

import numpy as np

from validate import Solver, conic_case, random_rotation


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lib", default="build/libfastlambert.so")
    parser.add_argument("--json", default=None)
    args = parser.parse_args()
    solver, rng = Solver(args.lib), np.random.default_rng(789)
    rows = []

    def run(e, nu1, nu2, angle, kind, rotated):
        rotation = random_rotation(rng) if rotated else np.eye(3)
        case = conic_case(e, nu1, nu2, rotation=rotation)
        status, v1, v2, diagnostics = solver.solve(case)
        error = max(np.linalg.norm(v1-case["v1"]), np.linalg.norm(v2-case["v2"])) / max(1., e)
        sine = np.linalg.norm(np.cross(case["r1"], case["r2"])) / (
            np.linalg.norm(case["r1"])*np.linalg.norm(case["r2"]))
        # This envelope checks gross error amplification; it is not a claim of
        # uniform full-precision accuracy for nearly singular input geometry.
        envelope = max(5e-10, 32*np.finfo(float).eps/max(sine, 1e-16))
        rows.append(dict(kind=kind, e=e, angle_from_collinearity=angle,
                         rotated=rotated, status=status,
                         relative_characteristic_velocity_error=float(error),
                         conditioning_envelope=float(envelope), **diagnostics))

    for e in (0., .5, 1., 1.000001, 10., 1e4, 1e8):
        for angle in (1e-14, 1e-12, 1e-10, 1e-8, 1e-6, .01):
            for nu1 in (-.3, .1):
                for rotated in (False, True):
                    run(e, nu1, nu1+angle, angle, "small_transfer", rotated)
    for e in (0., .5, .99, 1., 1.000001):
        for epsilon in (1e-14, 1e-12, 1e-10, 1e-8, 1e-6):
            for side in (-1, 1):
                for rotated in (False, True):
                    run(e, -math.pi/2-epsilon*side/2, math.pi/2+epsilon*side/2,
                        epsilon, "near_antipodal", rotated)

    failures = [r for r in rows if r["status"] != 0
                or not np.isfinite(r["relative_characteristic_velocity_error"])
                or r["relative_characteristic_velocity_error"] > r["conditioning_envelope"]]
    degeneracy_checks = []
    for angle in (0., 1e-16, 1e-15, 5e-15, math.pi):
        case = dict(r1=np.array([1.,0.,0.]),
                    r2=np.array([math.cos(angle), math.sin(angle), 0.]),
                    dt=max(angle, 1.0), mu=1.0, long_way=False)
        status, _v1, _v2, _diagnostics = solver.solve(case)
        degeneracy_checks.append({"angle": angle, "status": status,
                                   "expected_status": 2})
        if status != 2:
            failures.append({"kind": "degeneracy_rejection", **degeneracy_checks[-1]})
    by_angle = {}
    for row in rows:
        key = f"{row['angle_from_collinearity']:.0e}"
        by_angle[key] = max(by_angle.get(key, 0), row["relative_characteristic_velocity_error"])
    worst = max(rows, key=lambda r: r["relative_characteristic_velocity_error"])
    report = {
        "cases": len(rows), "status_counts": dict(Counter(r["status"] for r in rows)),
        "failures_count": len(failures), "failures": failures,
        "velocity_error_normalization": "max(1,e) * sqrt(mu/p)",
        "worst_case": worst,
        "maximum_velocity_error_by_angle_from_collinearity_radians": by_angle,
        "degeneracy_threshold_on_norm_cross_unit_endpoints": float(32*np.finfo(float).eps),
        "degeneracy_checks": degeneracy_checks,
        "near_collinear_warning": "The production solver rejects unit-vector cross-product "
            "norm <= 32*epsilon (~7.1e-15). This avoids an unspecified transfer plane but "
            "is not a uniform accuracy threshold. Accepted angles near 1e-14 can have "
            "percent-level velocity error relative to an unrounded generating orbit.",
        "interpretation": "Large errors near collinearity are consistent with loss of information "
                          "in rounded endpoint coordinates; success certifies scalar TOF residual, "
                          "not uniform physical accuracy for ill-conditioned geometry.",
        "all_cases": rows,
    }
    if args.json:
        Path(args.json).parent.mkdir(parents=True, exist_ok=True)
        Path(args.json).write_text(json.dumps(report, indent=2)+"\n")
    print(json.dumps({k:v for k,v in report.items() if k != "all_cases"}, indent=2))
    return int(bool(failures))


if __name__ == "__main__":
    raise SystemExit(main())
