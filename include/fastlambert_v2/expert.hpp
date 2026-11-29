// SPDX-License-Identifier: MIT
#pragma once
#ifndef FL2_EXPERT_MODEL
#define FL2_EXPERT_MODEL "expert_16_32_5.hpp"
#endif
#include FL2_EXPERT_MODEL
#include <cmath>
namespace fastlambert_v2 { namespace detail {
inline bool expert_predict(double l,double q,double T,double &w) {
    if(!(l>0 && q>0 && q<=.4 && T>0))return false;
    const double tau=T/q,z=T*tau;
    if(!(z>=0 && z<=4))return false;
    const double uq=q*(expert_nq/.4),uz=z*(expert_nz/4.);
    const int iq=std::min(static_cast<int>(uq),expert_nq-1),iz=std::min(static_cast<int>(uz),expert_nz-1);
    const double a=2*(uq-iq)-1,b=2*(uz-iz)-1;
    const auto&c=expert_coeff[iq][iz];
    double rows[expert_degree+1];
    for(int i=0;i<=expert_degree;i++){
        double p=c[i][expert_degree];
        for(int j=expert_degree-1;j>=0;j--)p=std::fma(p,b,c[i][j]);
        rows[i]=p;
    }
    double R=rows[expert_degree];
    for(int i=expert_degree-1;i>=0;i--)R=std::fma(R,a,rows[i]);
    const double p=std::fma(q*z,R,std::fma(-.25,z,1.));
    w=1+p/tau;
    return w>0&&std::isfinite(w);
}
}}
