// C++ adapter to pinned BSD-3-Clause Fortran Astrodynamics Toolkit solvers.
// mu=1, zero completed revolutions, long_way selects transfer angle > pi.
#pragma once
extern "C" {
int fat_gooding(const double*,const double*,double,int,double*,double*);
int fat_gooding_fixed(const double*,const double*,double,int,double*,double*);
int fat_izzo(const double*,const double*,double,int,double*,double*);
}
namespace fat_reference {
inline int gooding(const double*a,const double*b,double t,bool lw,double*v1,double*v2) {
 return fat_gooding(a,b,t,int(lw),v1,v2);
}
inline int gooding_fixed(const double*a,const double*b,double t,bool lw,double*v1,double*v2) {
 return fat_gooding_fixed(a,b,t,int(lw),v1,v2);
}
inline int izzo(const double*a,const double*b,double t,bool lw,double*v1,double*v2) {
 return fat_izzo(a,b,t,int(lw),v1,v2);
}
}
