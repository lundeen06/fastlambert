#!/usr/bin/env python3
"""Regression checks for Python shapes, errors, broadcasting, and batch results.

Run: PYTHONPATH=python python3 tests/test_python.py
"""
import math
import numpy as np

from fastlambert import LambertError, solve, solve_batch

checks = 0


def check(condition, message):
    global checks
    if not condition:
        raise AssertionError(message)
    checks += 1


def raises(error, function, *args, **kwargs):
    global checks
    try:
        function(*args, **kwargs)
    except error:
        checks += 1
    else:
        raise AssertionError(f"Expected {error.__name__} from {function.__name__}")


for long_way, angles in ((False, np.linspace(.01, 3.0, 100)),
                         (True, np.linspace(3.2, 6.2, 100))):
    # A noncontiguous input slice also exercises the contiguous-buffer adapter.
    padded = np.zeros((len(angles), 6))
    padded[:, 0] = np.cos(angles)
    padded[:, 2] = np.sin(angles)
    endpoints = padded[:, ::2]
    check(not endpoints.flags.c_contiguous, "test input should be strided")
    batch = solve_batch([1., 0., 0.], endpoints, angles, 1., long_way=long_way)
    check(np.all(batch.status == 0), "circular batch should succeed")
    check(np.max(np.abs(batch.v1-np.array([0., 1., 0.]))) < 2e-11,
          "circular departure velocity")
    for i, angle in enumerate(angles):
        one = solve([1., 0., 0.], endpoints[i], angle, 1., long_way=long_way)
        # Inlining the batch loop can contract floating-point operations
        # differently. Agreement within four eps at this unit velocity scale
        # is meaningful; bitwise equality of near-zero components is not.
        check(np.linalg.norm(one.v1-batch.v1[i]) <= 4*np.finfo(float).eps,
              "batch/scalar departure agreement")
        check(np.linalg.norm(one.v2-batch.v2[i]) <= 4*np.finfo(float).eps,
              "batch/scalar arrival agreement")

empty = solve_batch([1., 0., 0.], [0., 1., 0.], [], 1.)
check(empty.v1.shape == (0, 3), "empty batch endpoint shape")
check(empty.status.shape == (0,), "empty batch status shape")

partial = solve_batch([1., 0., 0.], [0., 1., 0.],
                      [math.pi/2, -1, 0, float("nan")], 1., raise_on_error=False)
check(np.array_equal(partial.status, [0, 1, 1, 1]), "mixed batch failure statuses")
check(np.all(np.isnan(partial.v1[1:])), "failed departure velocities should be NaN")
check(np.all(np.isnan(partial.v2[1:])), "failed arrival velocities should be NaN")
raises(LambertError, solve_batch, [1,0,0], [0,1,0], [1,-1], 1.)
raises(LambertError, solve, [1,0,0], [-1,0,0], 1., 1.)
raises(ValueError, solve, [1,0], [0,1,0], 1., 1.)
raises(ValueError, solve_batch, [1,0], [0,1,0], [1.,2.], 1.)
raises(ValueError, solve_batch, [1,0,0], [0,1,0], [[1.],[2.]], 1.)
raises(TypeError, solve, [1,0,0], [0,1,0], 1., 1., long_way=1)
raises(TypeError, solve_batch, [1,0,0], [0,1,0], [1.], 1., long_way="false")

# These shapes happen to be NumPy-broadcastable, but are not 3D positions.
# Silently accepting them would produce plausible answers for wrong inputs.
for malformed in (1.0, [1.0], [[1.0], [2.0]]):
    raises(ValueError, solve_batch, malformed, [0,1,0], [1.,2.], 1.)
    raises(ValueError, solve_batch, [1,0,0], malformed, [1.,2.], 1.)

print(f"python checks={checks} failures=0")
