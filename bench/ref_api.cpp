#include "../references/v1/bench/ivlam_reference.hpp"
#include "../references/gooding/fat_reference.hpp"
extern "C" int ref_init(const char*p){return ivlam_reference::initialize(p);}
extern "C" int ref_solve(int mode,const double*a,const double*b,double dt,double mu,int lw,double*v1,double*v2){
 double scale=std::sqrt(mu);int rc;
 if(mode==0)rc=ivlam_reference::solve(a,b,dt*scale,lw?-1:1,v1,v2);
 else if(mode==1)rc=fat_reference::gooding_fixed(a,b,dt*scale,lw,v1,v2);
 else rc=fat_reference::izzo(a,b,dt*scale,lw,v1,v2);
 for(int j=0;j<3;j++){v1[j]*=scale;v2[j]*=scale;}return rc;
}
