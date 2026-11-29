// SPDX-License-Identifier: MIT
#include "fastlambert_v2/batch.hpp"
extern "C" size_t fl2_batch(size_t n,const double*a,const double*b,const double*dt,double mu,
                           const int*lw,double*v1,double*v2,int*status,double*residual,size_t*counts){
    if(!n){if(counts)counts[0]=counts[1]=counts[2]=0;return 0;}
    if(!a||!b||!dt||!lw||!v1||!v2||!status)return n;
    const auto c=fastlambert_v2::simd::solve_batch(n,a,b,dt,mu,lw,v1,v2,status,residual);
    if(counts){counts[0]=c.vector_successes;counts[1]=c.scalar_fallbacks;counts[2]=c.failures;}
    return c.failures;
}
extern "C" const char* fl2_backend(){return "AVX-512 binary64 / glibc libmvec";}
