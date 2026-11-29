/* SPDX-License-Identifier: MIT */
#ifndef FASTLAMBERT2_C_API_H
#define FASTLAMBERT2_C_API_H
#include <stddef.h>
#ifdef __cplusplus
extern "C" {
#endif
/* Status: 0 success, 1 invalid input, 2 unspecified plane, 3 no convergence.
 * long_way: 0 angle in (0,pi), 1 angle in (pi,2pi); zero revolutions only.
 * diagnostics (nullable): residual, correction count, fallback flag, x.
 * Use one consistent set of length/time units; mu has units length^3/time^2.
 * Output velocity arrays contain NaNs on failure. */
int fl_solve(const double*r1,const double*r2,double tof,double mu,int long_way,
             double*v1,double*v2,double*diagnostics);
/* Contiguous Nx3 row-major endpoints and outputs, N times, common mu/arc.
 * Returns the count of failed solves. n==0 performs no work. */
size_t fl_solve_batch(size_t n,const double*r1,const double*r2,const double*tof,
                     double mu,int long_way,double*v1,double*v2,int*status);
/* Preferred batch API: directions are N integers, each 0 or 1.
 * Buffers are non-overlapping, contiguous and caller-owned; endpoints/outputs
 * are Nx3 row-major. status has N entries; residual (nullable) has N entries.
 * counts (nullable) has THREE size_t entries: vector successes, scalar calls,
 * failures. Scalar calls include tail elements. n==0 permits null buffers.
 * Returns failures. Common mu; residual threshold is not a rigorous error bound.
 * Backend is fixed at build time; native builds must run on compatible CPUs. */
size_t fl2_batch(size_t n,const double*r1,const double*r2,const double*tof,
                 double mu,const int*long_way,double*v1,double*v2,int*status,
                 double*residual,size_t*counts);
const char* fl2_backend(void);
const char* fl_version(void);
#ifdef __cplusplus
}
#endif
#endif
