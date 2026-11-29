#include "ivlam_reference.hpp"
#include <cstdio>
int main(int argc,char**argv) {
    if(argc!=2) return 2;
    if(ivlam_reference::initialize(argv[1])) return 3;
    const double a[3]={1,0,0},b[3]={0,1,0};
    double v1[3],v2[3]; int half;
    int code=ivlam_reference::solve(a,b,1.57079632679489661923,1,v1,v2,&half);
    std::printf("status=%d half=%d v1=(%.17g, %.17g, %.17g) v2=(%.17g, %.17g, %.17g)\n",code,half,v1[0],v1[1],v1[2],v2[0],v2[1],v2[2]);
    return (code<0 || std::abs(v1[1]-1)>1e-13 || std::abs(v2[0]+1)>1e-13);
}
