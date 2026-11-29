// Benchmark-only adapter to unmodified ivLam2 v2.50 (GPL-3.0-or-later).
// This header does not participate in fastlambert's public implementation.
#pragma once
#include <cstddef>
#include <cstring>
#include <cmath>

extern "C" {
void ivlam_initialize_(const int*, const char*, int*, std::size_t);
void ivlam_zerorev_(const double*,const double*,const double*,const int*,double*,double*,int*,int*);
void ivlam_zerorev_multipleinput_(const int*,const double*,const double*,const double*,const int*,double*,double*,int*,int*);
}

namespace ivlam_reference {
// Pass the complete path to ivLamTree_20210202_160219_i2d8.bin.
inline int initialize(const char* coefficient_file) {
    const int save_details=-1;
    int info=-99;
    ivlam_initialize_(&save_details,coefficient_file,&info,std::strlen(coefficient_file));
    return info;
}

// mu=1 canonical units, short-way=+1 and long-way=-1.
// Returns the original ivLam status; 0 or positive statuses are solutions,
// and negative statuses are errors. The half-revolution warning is independent.
inline int solve(const double* r1,const double* r2,double tof,int direction,
                 double* v1,double* v2,int* halfrev_warning=nullptr) {
    int info=-99,half=0;
    ivlam_zerorev_(r1,r2,&tof,&direction,v1,v2,&info,&half);
    if (halfrev_warning) *halfrev_warning=half;
    return info;
}

// Only time and output velocities need scaling to make mu=1 with unchanged r.
inline int solve_mu(const double* r1,const double* r2,double tof,double mu,int direction,
                    double* v1,double* v2,int* halfrev_warning=nullptr) {
    const double scale=std::sqrt(mu);
    const int info=solve(r1,r2,tof*scale,direction,v1,v2,halfrev_warning);
    for(int k=0;k<3;k++) {v1[k]*=scale;v2[k]*=scale;}
    return info;
}

// Native batch loop, intentionally compiled without OpenMP for serial comparisons.
inline void batch(int n,const double* r1,const double* r2,const double* tof,
                  const int* direction,double* v1,double* v2,int* info,int* half) {
    ivlam_zerorev_multipleinput_(&n,r1,r2,tof,direction,v1,v2,info,half);
}
} // namespace ivlam_reference
