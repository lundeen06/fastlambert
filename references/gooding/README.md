# FAT Gooding and Izzo comparison references

Pinned source: [Fortran Astrodynamics Toolkit](https://github.com/jacobwilliams/Fortran-Astrodynamics-Toolkit/tree/3cf0a0a8ba2abf8bc4995c6da5b6abae07b45a0a), BSD-3-Clause, Jacob Williams.

The original `lambert_module.f90`, kind/numbers/vector modules, and full license
are retained. `provenance.json` records original download URLs, SHA-256 hashes,
compiler flags, generated-file hashes, modifications, and smoke checks.

The reference adapter offers three complete Cartesian-input/Cartesian-velocity
solves, all with mu=1 and zero completed revolutions:

| C++ function | Implementation | Per-call allocation |
|---|---|---|
| `fat_reference::gooding` | Original FAT public Gooding routine | Original output allocations retained |
| `fat_reference::gooding_fixed` | Gooding with zero-rev fixed-output wrapper | No output heap allocation |
| `fat_reference::izzo` | Original FAT public Izzo routine | Original allocations retained |

All take `(r1,r2,tof,long_way,v1,v2)` and return 0 for success. `long_way=true`
selects the geometric transfer arc greater than pi, not an inertial-z definition
of retrograde. The fixed-output Gooding variant preserves the numerical
expressions and its three Halley updates, while specializing only the wrapper's
output storage and revolution count. Keep it separately labeled from the public
API result.

To rebuild with an installed GNU Fortran compiler:

```sh
python3 build.py --fortran gfortran
```

Link `fat_reference.o`, `-lgfortran`, and `-lquadmath` into the C++ comparison
executable. These are optional benchmark references; they are not dependencies of
the fastlambert production solver. The original module's unrelated embedded test
routine was removed only to avoid test-only module dependencies.
