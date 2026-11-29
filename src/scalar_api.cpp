// SPDX-License-Identifier: MIT
#include "fastlambert_v2/lambert.hpp"
#include "fastlambert_v2/c_api.h"

extern "C" int fl_solve(const double*a,const double*b,double dt,double mu,int lw,
                        double*v1,double*v2,double*d) {
    using namespace fastlambert_v2;
    Result r;
    if(a&&b&&v1&&v2&&(lw==0||lw==1))
        r=solve({a[0],a[1],a[2]},{b[0],b[1],b[2]},dt,mu,lw!=0);
    if(v1) {v1[0]=r.v1.x;v1[1]=r.v1.y;v1[2]=r.v1.z;}
    if(v2) {v2[0]=r.v2.x;v2[1]=r.v2.y;v2[2]=r.v2.z;}
    if(d) {d[0]=r.relative_tof_error;d[1]=r.iterations;d[2]=r.used_fallback;d[3]=r.x;}
    return static_cast<int>(r.status);
}
template<bool LongWay>
static size_t batch_impl(size_t n,const double*a,const double*b,const double*dt,
                        double mu,double*v1,double*v2,int*status) {
    size_t failures=0;
    for(size_t i=0;i<n;++i) {
        const size_t k=3*i;
        const auto r=fastlambert_v2::solve({a[k],a[k+1],a[k+2]},
            {b[k],b[k+1],b[k+2]},dt[i],mu,LongWay);
        const int s=static_cast<int>(r.status);
        v1[k]=r.v1.x;v1[k+1]=r.v1.y;v1[k+2]=r.v1.z;
        v2[k]=r.v2.x;v2[k+1]=r.v2.y;v2[k+2]=r.v2.z;
        status[i]=s;failures+=s!=0;
    }
    return failures;
}
extern "C" size_t fl_solve_batch(size_t n,const double*a,const double*b,const double*dt,
                                  double mu,int lw,double*v1,double*v2,int*status) {
    if(!n)return 0;
    if(!a||!b||!dt||!v1||!v2||!status)return n;
    if(lw!=0&&lw!=1) {
        for(size_t i=0;i<n;++i) {
            status[i]=1;
            for(int k=0;k<3;++k)v1[3*i+k]=v2[3*i+k]=fastlambert_v2::nan;
        }
        return n;
    }
    return lw ? batch_impl<true>(n,a,b,dt,mu,v1,v2,status)
              : batch_impl<false>(n,a,b,dt,mu,v1,v2,status);
}
extern "C" const char* fl_version() {return "fastlambert 0.2.0-experimental (zero revolution)";}
