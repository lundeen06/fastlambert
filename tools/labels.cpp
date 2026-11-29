// Offline long-double teacher; not part of runtime.
#include <cmath>
#include <cstddef>
static long double hyper(long double s){
 long double sum=1,t=1;
 for(int k=1;k<160;k++){t*=s*(k+2.L)/(k+1.5L);sum+=t;if(fabsl(t)<1e-22L*fabsl(sum))break;}
 return sum;
}
static long double tau_normal(long double p,long double q,long double z){
 long double l=sqrtl(1-q),root=sqrtl(z+(1-q)*p*p),D=root+l*p;
 if(p<0)D=z/(root-l*p);
 long double s=q*.5L*(1/(1+l)-p/D);
 if(s<.5L)return 2*l/D+(2.L/3)*q*z/(D*D*D)*hyper(s);
 long double tau=sqrtl(z/q),x=p/tau,y=sqrtl(q+(1-q)*x*x),u=1-x*x;
 long double eta=y-l*x;
 long double psi=u>0?atan2l(eta*sqrtl(u),x*y+l*u):asinhl(eta*sqrtl(-u));
 return ((psi/sqrtl(fabsl(u))-x+l*y)/u)/sqrtl(q*z);
}
extern "C" void teacher(size_t n,const double*Q,const double*Z,double*out){
 for(size_t i=0;i<n;i++){
  long double q=Q[i],z=Z[i],p0=1-z/4;
  long double lo=p0-q*z,hi=p0+q*z;
  for(int k=0;k<85;k++){
   long double m=(lo+hi)/2;
   if(tau_normal(m,q,z)>1)lo=m;else hi=m;
  }
  long double p=(lo+hi)/2;
  out[i]=double((p-p0)/(q*z));
 }
}
extern "C" void teacher_check(size_t n,const double*Q,const double*Z,const double*P,double*out){
 for(size_t i=0;i<n;i++)out[i]=double(tau_normal(P[i],Q[i],Z[i])-1);
}
