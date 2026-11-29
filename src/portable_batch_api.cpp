// SPDX-License-Identifier: MIT
#include "fastlambert_v2/lambert.hpp"
extern "C" const char* fl2_backend(){return "portable scalar C++17";}
extern "C" size_t fl2_batch(size_t n,const double*a,const double*b,const double*dt,double mu,
                           const int*lw,double*v1,double*v2,int*status,double*residual,size_t*counts){
    if(counts)counts[0]=counts[1]=counts[2]=0;
    if(!n)return 0;
    if(!a||!b||!dt||!lw||!v1||!v2||!status)return n;
    size_t failures=0;
    for(size_t i=0;i<n;i++){
        fastlambert_v2::Result r;
        if(lw[i]==0||lw[i]==1)r=fastlambert_v2::solve({a[3*i],a[3*i+1],a[3*i+2]},
                   {b[3*i],b[3*i+1],b[3*i+2]},dt[i],mu,lw[i]!=0);
        v1[3*i]=r.v1.x;v1[3*i+1]=r.v1.y;v1[3*i+2]=r.v1.z;
        v2[3*i]=r.v2.x;v2[3*i+1]=r.v2.y;v2[3*i+2]=r.v2.z;
        status[i]=int(r.status);if(residual)residual[i]=r.relative_tof_error;failures+=status[i]!=0;
    }
    if(counts){counts[1]=n;counts[2]=failures;}return failures;
}
