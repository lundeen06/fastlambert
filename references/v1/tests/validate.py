#!/usr/bin/env python3
"""Independent physical validation of fastlambert.

Reference trajectories are generated from conic orbital elements, independently
of Lambert's time-of-flight equation. Time comes from Kepler's equation (with
stable small-anomaly series) or Barker's equation. A subset is also propagated
by scipy's DOP853 integrator using only Newton's inverse-square acceleration.

Run from the project root: python3 tests/validate.py --library build/libfastlambert.so
"""
from __future__ import annotations

import argparse
import ctypes as ct
import json
import math
from pathlib import Path
import sys
import time

import numpy as np
from scipy.integrate import solve_ivp


def _x_minus_sin(x: np.longdouble) -> np.longdouble:
    if abs(x) >= np.longdouble("0.5"):
        return x - np.sin(x)
    term = x * x * x / 6
    result = term
    for k in range(2, 13):
        term *= -x * x / ((2 * k) * (2 * k + 1))
        result += term
    return result


def _sinh_minus_x(x: np.longdouble) -> np.longdouble:
    if abs(x) >= np.longdouble("0.5"):
        return np.sinh(x) - x
    term = x * x * x / 6
    result = term
    for k in range(2, 13):
        term *= x * x / ((2 * k) * (2 * k + 1))
        result += term
    return result


def conic_clock(eccentricity: float, anomaly: float) -> np.longdouble:
    """Time from periapsis with p=mu=1, retaining unwrapped elliptic angle."""
    e, nu = np.longdouble(eccentricity), np.longdouble(anomaly)
    if e == 1:
        d = np.tan(nu / 2)
        return (d + d * d * d / 3) / 2
    if e < 1:
        E = np.arctan2(np.sqrt((1 - e) * (1 + e)) * np.sin(nu), e + np.cos(nu))
        # atan2 returns [-pi, pi], while the transfer can cross that cut.
        pi_ld = np.arccos(np.longdouble(-1))
        turns = round(float((nu - E) / (2 * pi_ld)))
        mean = (1 - e) * E + e * _x_minus_sin(E)
        mean += turns * 2 * pi_ld
        return mean / ((1 - e) * (1 + e)) ** np.longdouble("1.5")
    H = 2 * np.arctanh(np.sqrt((e - 1) / (e + 1)) * np.tan(nu / 2))
    mean = (e - 1) * H + e * _sinh_minus_x(H)
    return mean / ((e - 1) * (e + 1)) ** np.longdouble("1.5")


def random_rotation(rng: np.random.Generator) -> np.ndarray:
    q = rng.normal(size=4)
    q /= np.linalg.norm(q)
    w, x, y, z = q
    return np.array([
        [1-2*(y*y+z*z), 2*(x*y-z*w), 2*(x*z+y*w)],
        [2*(x*y+z*w), 1-2*(x*x+z*z), 2*(y*z-x*w)],
        [2*(x*z-y*w), 2*(y*z+x*w), 1-2*(x*x+y*y)],
    ])


def conic_case(e: float, nu1: float, nu2: float, p: float = 1.0,
               mu: float = 1.0, rotation: np.ndarray | None = None,
               label: str = "") -> dict:
    if not 0 < nu2 - nu1 < 2 * math.pi:
        raise ValueError("Tests require a positive, less-than-one-revolution arc")
    rotation = np.eye(3) if rotation is None else rotation
    states = []
    for nu in (nu1, nu2):
        # Evaluate geometry in extended precision before rounding API inputs.
        nl, el, pl = np.longdouble(nu), np.longdouble(e), np.longdouble(p)
        c, s = np.cos(nl), np.sin(nl)
        radius = pl / (1 + el * c)
        if radius <= 0:
            raise ValueError("Anomaly outside the physical conic")
        r = np.array([radius*c, radius*s, 0], dtype=float)
        v = math.sqrt(mu/p) * np.array([-s, el+c, 0], dtype=float)
        states.append((rotation @ r, rotation @ v))
    dt = float((conic_clock(e, nu2) - conic_clock(e, nu1)) *
               np.longdouble(p) ** np.longdouble("1.5") / np.sqrt(np.longdouble(mu)))
    if not math.isfinite(dt) or dt <= 0:
        raise ValueError(f"Invalid independently constructed flight time: {dt}")
    return dict(label=label, e=e, p=p, mu=mu, dt=dt, nu1=nu1, nu2=nu2,
                r1=states[0][0], r2=states[1][0],
                v1=states[0][1], v2=states[1][1],
                long_way=nu2-nu1 > math.pi,
                prograde=float(rotation[2, 2]) >= 0,
                normal=rotation[:, 2])


def make_cases(random_count: int, seed: int) -> list[dict]:
    rng = np.random.default_rng(seed)
    cases = []
    for e in (0.0, 1e-8, 0.2, 0.7, 0.95, 0.999, 0.999999,
              1-1e-10, 1.0, 1+1e-10, 1.000001, 1.05, 1.5, 3.0, 20.0):
        if e < 1:
            arcs = [(-0.3, 0.8), (-2.0, 2.0), (0.2, 5.8),
                    (-0.01, 0.01), (0.1, 0.10001)]
            # Near apoapsis e~1 can imply enormous periods; this is intentional.
            if e <= 0.999:
                arcs += [(2.7, 3.5), (0.1, 0.1+math.pi-1e-7),
                         (0.1, 0.1+math.pi+1e-7)]
        else:
            lim = math.pi if e == 1 else math.acos(-1/e)
            arcs = [(-0.6*lim, 0.6*lim), (-0.2*lim, 0.35*lim),
                    (0.1, 0.10001), (-0.95*lim, 0.95*lim)]
        for i, (nu1, nu2) in enumerate(arcs):
            for rotated in (False, True):
                rotation = random_rotation(rng) if rotated else np.eye(3)
                cases.append(conic_case(e, nu1, nu2, rotation=rotation,
                                        label=f"grid/e={e:g}/arc={i}/rot={int(rotated)}"))
    # Unit/scale consistency spans many orders of magnitude in p and mu.
    for p in (1e-6, 1e-3, 1.0, 1e3, 1e6):
        for mu in (1e-9, 1.0, 398600.4418, 1e20):
            for e, nu1, nu2 in ((0.4, -0.7, 2.0), (0.5, -2.7, 2.7),
                                  (1.0, -1.0, 1.0), (2.0, -0.7, 1.0)):
                cases.append(conic_case(e, nu1, nu2, p, mu, random_rotation(rng),
                                        label=f"scale/p={p:g}/mu={mu:g}/e={e:g}"))
    for i in range(random_count):
        mode = i % 5
        if mode == 0:
            e = rng.uniform(0, 0.95)
        elif mode == 1:
            e = 1 - 10 ** rng.uniform(-8, -1)
        elif mode == 2:
            e = 1.0
        elif mode == 3:
            e = 1 + 10 ** rng.uniform(-8, 1)
        else:
            e = rng.uniform(1.1, 30)
        if e < 1:
            nu1 = rng.uniform(-math.pi, math.pi)
            span = rng.uniform(0.015, 2*math.pi-0.015)
            # Avoid a near-2pi jump in conic_clock when e almost 1.
            nu2 = nu1 + span
        else:
            limit = math.pi if e == 1 else math.acos(-1/e)
            nu1, nu2 = sorted(rng.uniform(-0.97*limit, 0.97*limit, 2))
            if nu2 - nu1 < 1e-5:
                nu2 = min(0.98*limit, nu1 + 1e-4)
        p, mu = 10**rng.uniform(-3, 4), 10**rng.uniform(-2, 6)
        cases.append(conic_case(e, nu1, nu2, p, mu, random_rotation(rng),
                                label=f"random/{i}/e={e:.12g}"))
    return cases


class Solver:
    """One small adapter keeps validation independent of implementation details."""
    def __init__(self, path: str):
        self.lib = ct.CDLL(str(Path(path).resolve()))
        self._bind()

    def _bind(self):
        ptr = ct.POINTER(ct.c_double)
        self.lib.fl_solve.argtypes = [ptr, ptr, ct.c_double, ct.c_double,
                                     ct.c_int, ptr, ptr, ptr]
        self.lib.fl_solve.restype = ct.c_int

    def solve(self, case: dict) -> tuple[int, np.ndarray, np.ndarray, dict]:
        ptr = ct.POINTER(ct.c_double)
        r1, r2 = (np.ascontiguousarray(case[key], dtype=np.float64) for key in ("r1", "r2"))
        v1, v2, diag = np.empty(3), np.empty(3), np.empty(4)
        status = self.lib.fl_solve(r1.ctypes.data_as(ptr), r2.ctypes.data_as(ptr),
                    case["dt"], case["mu"], int(case["long_way"]),
                    v1.ctypes.data_as(ptr), v2.ctypes.data_as(ptr), diag.ctypes.data_as(ptr))
        return status, v1, v2, {"relative_tof_residual": float(diag[0]),
                               "iterations": int(diag[1]) if np.isfinite(diag[1]) else None,
                               "fallback": bool(diag[2]) if np.isfinite(diag[2]) else None,
                               "x": float(diag[3])}


def propagate(case: dict, v1: np.ndarray) -> dict:
    p, mu = case["p"], case["mu"]
    speed = math.sqrt(mu/p)
    duration = case["dt"] * math.sqrt(mu/p**3)
    y0 = np.r_[case["r1"]/p, v1/speed]
    def dynamics(_t, y):
        r = y[:3]
        return np.r_[y[3:], -r / np.linalg.norm(r)**3]
    sol = solve_ivp(dynamics, (0.0, duration), y0, method="DOP853",
                    rtol=2.3e-13, atol=2.3e-14)
    if not sol.success:
        return {"success": False, "message": sol.message, "nfev": sol.nfev}
    expected = case["r2"]/p
    endpoint_error = np.linalg.norm(sol.y[:3, -1] - expected)
    relative = endpoint_error / max(1.0, np.linalg.norm(expected))
    velocity_error = np.linalg.norm(sol.y[3:, -1] - case["v2"]/speed)
    return {"success": True, "relative_position_error": float(relative),
            "velocity_error_in_conic_units": float(velocity_error), "nfev": sol.nfev}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--library", "--lib", dest="library", default="build/libfastlambert.so")
    parser.add_argument("--random", type=int, default=2000)
    parser.add_argument("--propagate", type=int, default=120)
    parser.add_argument("--seed", type=int, default=20261101)
    parser.add_argument("--json", default=None)
    args = parser.parse_args()
    start = time.perf_counter()
    cases = make_cases(args.random, args.seed)
    solver = Solver(args.library)
    failures, errors, propagation = [], [], []
    max_error = {"value": 0.0}
    eligible = [i for i, c in enumerate(cases)
                if (c["e"] <= .95 or c["e"] >= 1.0)
                and c["dt"]*math.sqrt(c["mu"]/c["p"]**3) < 200]
    # Evenly sample the eligible list rather than merely its first entries.
    prop_indices = set(np.array(eligible)[np.linspace(0, len(eligible)-1,
                       min(args.propagate, len(eligible)), dtype=int)]) if eligible else set()
    for i, case in enumerate(cases):
        status, v1, v2, info = solver.solve(case)
        if status != 0:
            failures.append({"label": case["label"], "kind": "solver_status", "status": status})
            continue
        speed = math.sqrt(case["mu"]/case["p"])
        # Normalize by the conic velocity scale, not by a vanishing endpoint speed.
        err = max(float(np.linalg.norm(v1-case["v1"])),
                  float(np.linalg.norm(v2-case["v2"]))) / speed
        errors.append(err)
        if err > max_error["value"]:
            max_error = {"value": err, "label": case["label"], "e": case["e"],
                         "span": case["nu2"]-case["nu1"], **info}
        # Near-collinear geometry is intrinsically ill-conditioned. A rotated
        # normal reconstructed from two float64 vectors loses ~eps/sin(theta).
        sine = np.linalg.norm(np.cross(case["r1"], case["r2"])) / (
            np.linalg.norm(case["r1"])*np.linalg.norm(case["r2"]))
        tolerance = max(3e-10, 20*np.finfo(float).eps/max(sine, 1e-16))
        if not math.isfinite(err) or err > tolerance:
            failures.append({"label": case["label"], "kind": "velocity",
                             "error": err, "tolerance": tolerance, **info})
        if i in prop_indices:
            result = propagate(case, v1)
            result["label"] = case["label"]
            propagation.append(result)
            if not result["success"] or result.get("relative_position_error", 1) > 3e-8:
                failures.append({"kind": "propagation", **result})
    report = {
        "method": "analytic conic states/Kepler-Barker time; independent DOP853 propagation",
        "seed": args.seed, "cases": len(cases), "solver_successes": len(errors),
        "failures_count": len(failures), "failures": failures,
        "velocity_error_units": "sqrt(mu / semilatus_rectum)",
        "velocity_error_max": max_error,
        "velocity_error_percentiles": dict(zip(["p50", "p95", "p99"],
            map(float, np.percentile(errors, [50,95,99])))) if errors else {},
        "propagations": len(propagation),
        "propagation_max_relative_position_error": max(
            (p.get("relative_position_error", math.inf) for p in propagation), default=None),
        "elapsed_seconds": time.perf_counter()-start,
    }
    def strict_json(value):
        if isinstance(value, dict):
            return {k: strict_json(v) for k, v in value.items()}
        if isinstance(value, (list, tuple)):
            return [strict_json(v) for v in value]
        if isinstance(value, float) and not math.isfinite(value):
            return str(value)
        return value
    payload = json.dumps(strict_json(report), indent=2, allow_nan=False)
    if args.json:
        Path(args.json).parent.mkdir(parents=True, exist_ok=True)
        Path(args.json).write_text(payload+"\n")
    print(payload)
    return int(bool(failures))


if __name__ == "__main__":
    sys.exit(main())
