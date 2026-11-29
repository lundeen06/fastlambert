"""NumPy interface to Fastlambert Next. Build with `make` before importing."""
from __future__ import annotations
import ctypes as ct
from dataclasses import dataclass
import os
from pathlib import Path
import sys
import numpy as np

@dataclass(frozen=True)
class Solution:
    v1: np.ndarray
    v2: np.ndarray
    status: np.ndarray
    relative_tof_error: np.ndarray
    backend: str
    vector_successes: int
    scalar_calls: int
    failures: int

_LIB = None

def _library():
    global _LIB
    if _LIB is None:
        suffix = 'dylib' if sys.platform == 'darwin' else 'so'
        path = Path(os.environ.get('FASTLAMBERT2_LIBRARY', str(Path(__file__).resolve().parents[1] / 'build' / f'libfastlambert2.{suffix}')))
        if not path.is_file():
            raise FileNotFoundError(f'{path} not found. Run make in the project directory first.')
        lib = ct.CDLL(str(path))
        p, ip, sp = ct.POINTER(ct.c_double), ct.POINTER(ct.c_int), ct.POINTER(ct.c_size_t)
        lib.fl2_batch.argtypes = [ct.c_size_t,p,p,p,ct.c_double,ip,p,p,ip,p,sp]
        lib.fl2_batch.restype = ct.c_size_t
        lib.fl2_backend.restype = ct.c_char_p
        _LIB = lib
    return _LIB

def solve_batch(r1, r2, tof, mu: float, long_way=False, *, raise_on_failure: bool=False) -> Solution:
    """Solve zero-revolution Lambert transfers using consistent length/time units.

    Endpoints have shape (3,) or (N,3); tof and long_way are scalars or (N,).
    Common mu must be finite and positive; long_way is 0/1 (short/long arc).
    Status: 0 success, 1 invalid input, 2 unspecified plane, 3 no convergence.
    Failing rows return NaN velocities. This is not a multi-revolution solver.
    Array conversion/allocation happens in Python, outside the native benchmark.
    """
    mu = float(mu)
    if not np.isfinite(mu) or mu <= 0:
        raise ValueError('mu must be finite and positive')
    a, b = np.asarray(r1,dtype=np.float64), np.asarray(r2,dtype=np.float64)
    for name, arr in [('r1',a),('r2',b)]:
        if arr.ndim not in (1,2) or arr.shape[-1] != 3:
            raise ValueError(f'{name} must have shape (3,) or (N,3)')
    t, lw = np.asarray(tof,dtype=np.float64), np.asarray(long_way)
    if t.ndim > 1 or lw.ndim > 1:
        raise ValueError('tof and long_way must be scalars or 1D arrays')
    if not np.all((lw == 0) | (lw == 1)):
        raise ValueError('long_way entries must be 0 or 1')
    # Broadcast only the row dimensions; this also supports an empty batch.
    shapes = [a.shape[:-1], b.shape[:-1], t.shape, lw.shape]
    shape = np.broadcast_shapes(*shapes)
    n = shape[0] if shape else 1
    a = np.ascontiguousarray(np.broadcast_to(a,(n,3)))
    b = np.ascontiguousarray(np.broadcast_to(b,(n,3)))
    t = np.ascontiguousarray(np.broadcast_to(t,(n,)))
    lw = np.ascontiguousarray(np.broadcast_to(lw,(n,)),dtype=np.int32)
    v1,v2 = np.empty((n,3)),np.empty((n,3))
    status,residual = np.empty(n,dtype=np.int32),np.empty(n)
    counts = (ct.c_size_t*3)()
    lib = _library(); p,ip = ct.POINTER(ct.c_double),ct.POINTER(ct.c_int)
    lib.fl2_batch(n,a.ctypes.data_as(p),b.ctypes.data_as(p),t.ctypes.data_as(p),mu,lw.ctypes.data_as(ip),v1.ctypes.data_as(p),v2.ctypes.data_as(p),status.ctypes.data_as(ip),residual.ctypes.data_as(p),counts)
    if raise_on_failure and counts[2]:
        idx = np.flatnonzero(status)
        raise RuntimeError(f'{counts[2]} Lambert solves failed; first indices: {idx[:10].tolist()}')
    return Solution(v1,v2,status,residual,lib.fl2_backend().decode(),*map(int,counts))
