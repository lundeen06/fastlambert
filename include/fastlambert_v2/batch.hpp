// SPDX-License-Identifier: MIT
// Experimental 8-lane binary64 Lambert kernel. No fast-math required.
#pragma once
#include "lambert.hpp"
#include <immintrin.h>
#include <cstdint>
#include <cstring>

extern "C" __m512d _ZGVeN8vv_atan2(__m512d, __m512d);
extern "C" __m512d _ZGVeN8v_asinh(__m512d);
namespace fastlambert_v2 { namespace simd {
using M=__mmask8;
struct V {
    __m512d z;
    V():z(_mm512_setzero_pd()){}
    V(double a):z(_mm512_set1_pd(a)){}
    V(__m512d a):z(a){}
};
inline V operator+(V a,V b){return _mm512_add_pd(a.z,b.z);}
inline V operator-(V a,V b){return _mm512_sub_pd(a.z,b.z);}
inline V operator-(V a){return _mm512_sub_pd(_mm512_setzero_pd(),a.z);}
inline V operator*(V a,V b){return _mm512_mul_pd(a.z,b.z);}
inline V operator/(V a,V b){return _mm512_div_pd(a.z,b.z);}
inline M operator>(V a,V b){return _mm512_cmp_pd_mask(a.z,b.z,_CMP_GT_OQ);}
inline M operator<(V a,V b){return _mm512_cmp_pd_mask(a.z,b.z,_CMP_LT_OQ);}
inline M operator>=(V a,V b){return _mm512_cmp_pd_mask(a.z,b.z,_CMP_GE_OQ);}
inline M operator<=(V a,V b){return _mm512_cmp_pd_mask(a.z,b.z,_CMP_LE_OQ);}
inline V sel(M mask,V a,V b){return _mm512_mask_blend_pd(mask,b.z,a.z);}
inline V abs(V a){return _mm512_castsi512_pd(_mm512_and_si512(_mm512_castpd_si512(a.z),_mm512_set1_epi64(0x7fffffffffffffffULL)));}
inline V sqrt(V a){return _mm512_sqrt_pd(a.z);}
inline V fma(V a,V b,V c){return _mm512_fmadd_pd(a.z,b.z,c.z);}
inline M finite(V a){return abs(a)<V(std::numeric_limits<double>::infinity());}
inline V load(const double*p){return _mm512_loadu_pd(p);}
inline void store(double*p,V a){_mm512_storeu_pd(p,a.z);}
inline V max(V a,V b){return _mm512_max_pd(a.z,b.z);}
inline V gather(const double*p,__m512i idx){return _mm512_i64gather_pd(idx,p,8);}
inline void scatter(double*p,__m512i idx,V a){_mm512_i64scatter_pd(p,idx,a.z,8);}
inline const __m512i offsets3=_mm512_set_epi64(21,18,15,12,9,6,3,0);
struct W3{V x,y,z;};
inline W3 operator+(W3 a,W3 b){return {a.x+b.x,a.y+b.y,a.z+b.z};}
inline W3 operator-(W3 a,W3 b){return {a.x-b.x,a.y-b.y,a.z-b.z};}
inline W3 operator*(W3 a,V b){return {a.x*b,a.y*b,a.z*b};}
inline V dot(W3 a,W3 b){return fma(a.x,b.x,fma(a.y,b.y,a.z*b.z));}
inline W3 cross(W3 a,W3 b){return {fma(a.y,b.z,-a.z*b.y),fma(a.z,b.x,-a.x*b.z),fma(a.x,b.y,-a.y*b.x)};}
inline V dop(V a,V b,V c,V d){V cd=c*d;return fma(a,b,-cd)+fma(-c,d,cd);}
inline W3 cross_compensated(W3 a,W3 b){return {dop(a.y,b.z,a.z,b.y),dop(a.z,b.x,a.x,b.z),dop(a.x,b.y,a.y,b.x)};}
inline V norm(W3 a){return sqrt(dot(a,a));}
inline M finite(W3 a){return finite(a.x)&finite(a.y)&finite(a.z);}
inline W3 load3(const double*p){return {gather(p,offsets3),gather(p+1,offsets3),gather(p+2,offsets3)};}
inline void store3(double*p,W3 a){scatter(p,offsets3,a.x);scatter(p+1,offsets3,a.y);scatter(p+2,offsets3,a.z);}

struct G{W3 ir1,ir2,it1,it2; V l,q,rho,sigma,g1,g2,scale; M good;};
inline G prepare(W3 r1,W3 r2,V mu,M lw){
    G g;
    V a=norm(r1), b=norm(r2);W3 chord=r2-r1;
    V c=norm(chord),s=(a*.5+b*.5)+c*.5;
    V ia=V(1)/a,ib=V(1)/b,is=V(1)/s;
    g.ir1=r1*ia;g.ir2=r2*ib;
    W3 h=cross_compensated(r1,r2);V hn=norm(h),sine=hn*ia*ib;
    g.q=c*is;
    V l=sqrt(max(V(0),V(1)-g.q));
    const M anti=g.q>V(.99);
    if(anti)l=sel(anti,norm(g.ir1+g.ir2)*sqrt((a*is)*(b*is))*.5,l);
    g.l=sel(lw,-l,l);
    g.rho=-dot(r1*.5+r2*.5,chord)/((a*.5+b*.5)*c);
    g.sigma=sqrt(max(V(0),(V(1)-g.rho)*(V(1)+g.rho)));
    const M radial=abs(g.rho)>V(.95);
    if(radial)g.sigma=sel(radial,sqrt((a*is)*(b*is))*norm(g.ir1-g.ir2)/g.q,g.sigma);
    W3 ih=h*(sel(lw,V(-1),V(1))/hn);
    g.it1=cross(ih,g.ir1);g.it2=cross(ih,g.ir2);
    V gamma=sqrt((mu*.5)*s);
    g.g1=gamma*ia;g.g2=gamma*ib;g.scale=(2*gamma*is)*is;
    g.good=finite(r1)&finite(r2)&finite(mu)&(mu>V(0))&(a>V(0x1p-250))&(b>V(0x1p-250))
       &(a<V(0x1p250))&(b<V(0x1p250))&(c>V(0))&finite(s)&(sine>V(32*std::numeric_limits<double>::epsilon()))
       &finite(hn)&finite(g.g1)&finite(g.g2)&finite(g.scale)&(g.scale>V(0));
    return g;
}
struct E{V t,y,eta,u;};
inline E evaluate(V w,V l,V q){
    V x=w-1, u=w*(V(2)-w),y=sqrt(fma(l*l,x*x,q));
    V lx=l*x;
    V eta=sel(lx>V(0),q/(y+lx),y-lx);
    V oneml=sel(l>V(0),q/(V(1)+l),V(1)-l);
    V s=(oneml-x*eta)*.5;
    M battin=(x>V(0))&(abs(s)<V(.2));
    V t;
    if(battin){
        V ss=sel(battin,s,V(0));
        V h;
        if(!(battin & (abs(s)>=V(.005)))) {
            h=detail::hypergeom_coefficients[7];
            for(int k=6;k>=0;--k)h=fma(h,ss,V(detail::hypergeom_coefficients[k]));
        } else {
            V pn=-6.120022272936528e-7,qn=.03675685377125679;
            pn=fma(pn,ss,V(-.02758370538690905));qn=fma(qn,ss,V(-.46864988558352405));
            pn=fma(pn,ss,V(.3372859025032938));qn=fma(qn,ss,V(2.226086956521739));
            pn=fma(pn,ss,V(-1.4761076604554866));qn=fma(qn,ss,V(-5.194202898550724));
            pn=fma(pn,ss,V(2.9714285714285715));qn=fma(qn,ss,V(6.4));
            pn=fma(pn,ss,V(-2.8));qn=fma(qn,ss,V(-4.));
            pn=fma(pn,ss,V(1));qn=fma(qn,ss,V(1));
            h=pn/qn;
        }
        t=(eta*eta*eta)*(2./3.)*h+2*l*eta;
    }
    M other=~battin;
    if(other){
        V z=sqrt(abs(u)),psi;
        M elliptic=other&(u>V(0)),hyper=other&~elliptic;
        if(elliptic){
            V aa=sel(elliptic,eta*z,V(1));
            V bb=sel(elliptic,fma(x,y,l*u),V(1));
            psi=_ZGVeN8vv_atan2(aa.z,bb.z);
        }
        if(hyper){
            V aa=sel(hyper,eta*z,V(0));
            V ps=_ZGVeN8v_asinh(aa.z);
            psi=sel(hyper,ps,psi);
        }
        V to=(psi/z-x+l*y)/u;
        t=sel(other,to,t);
    }
    return {t,y,eta,u};
}
inline M predict(V l,V T,V& w){
    V al=abs(l), delta=V(1)-al;
    V beta=sqrt((V(1)-al)*(V(1)+al));
    V small=beta*fma(V(.42920367320510338077),al,V(1.57079632679489661923));
    V scale=sel(l>=V(0),small,V(3.14159265358979323846)-small);
    V ratio=T/scale;
    M good=(al<=V(.999))&(T>V(0))&finite(T)&(ratio>=V(0x1p-16))&(ratio<V(0x1p16));
    delta=sel(good,delta,V(.5)); ratio=sel(good,ratio,V(1));
    __m512i bits=_mm512_castpd_si512(delta.z);
    const auto mmask=_mm512_set1_epi64((1ULL<<52)-1), onebits=_mm512_set1_epi64(1023ULL<<52);
    __m512i ex=_mm512_sub_epi64(_mm512_srli_epi64(bits,52),_mm512_set1_epi64(1023));
    V mant=_mm512_castsi512_pd(_mm512_or_si512(_mm512_and_si512(bits,mmask),onebits));
    V lf=_mm512_cvtepi64_pd(ex);lf=lf+10+mant-1;
    __m512i li=_mm512_cvttpd_epi64(lf.z);
    li=_mm512_min_epi64(li,_mm512_set1_epi64(9));
    __m512i il=_mm512_mask_add_epi64(li,l>=V(0),li,_mm512_set1_epi64(10));
    bits=_mm512_castpd_si512(ratio.z);
    __m512i te=_mm512_sub_epi64(_mm512_srli_epi64(bits,52),_mm512_set1_epi64(1023));
    mant=_mm512_castsi512_pd(_mm512_or_si512(_mm512_and_si512(bits,mmask),onebits));
    V frac=mant-1;
    M low=_mm512_cmplt_epi64_mask(te,_mm512_set1_epi64(-1));
    M central=_mm512_cmpge_epi64_mask(te,_mm512_set1_epi64(-1))&_mm512_cmplt_epi64_mask(te,_mm512_set1_epi64(1));
    V cf=frac*4;
    __m512i sub=_mm512_cvttpd_epi64(cf.z);
    __m512i it=_mm512_add_epi64(te,_mm512_set1_epi64(22));
    it=_mm512_mask_add_epi64(it,low,te,_mm512_set1_epi64(16));
    __m512i ct=_mm512_add_epi64(sub,_mm512_mask_blend_epi64(_mm512_cmpeq_epi64_mask(te,_mm512_set1_epi64(-1)),_mm512_set1_epi64(19),_mm512_set1_epi64(15)));
    it=_mm512_mask_mov_epi64(it,central,ct);
    frac=sel(central,cf-V(_mm512_cvtepi64_pd(sub)),frac);
    V a=(lf-V(_mm512_cvtepi64_pd(li)))*2-1,b=frac*2-1;
    __m512i offset=_mm512_mullo_epi64(_mm512_add_epi64(_mm512_mullo_epi64(il,_mm512_set1_epi64(38)),it),_mm512_set1_epi64(25));
    const double* table=&detail::predictor_coeff[0][0][0][0];
    V ps[5];
    for(int i=0;i<5;i++){
        V p=gather(table+i*5+4,offset);
        for(int j=3;j>=0;j--)p=fma(p,b,gather(table+i*5+j,offset));
        ps[i]=p;
    }
    w=ps[4];for(int i=3;i>=0;i--)w=fma(w,a,ps[i]);
    return good&finite(w)&(w>V(0));
}
inline M expert_domain(const G& g,V T,V& z,V& tau) {
    tau=T/g.q;z=T*tau;
    return g.good&(g.l>V(0))&(g.q>V(0))&(g.q<=V(.4))&(z>=V(0))&(z<=V(4))&(T>V(0))&finite(T);
}
inline V expert_predict(V q,V z,V tau){
    constexpr int nq=detail::expert_nq,nz=detail::expert_nz,d=detail::expert_degree,n=d+1;
    V uq=q*(nq/.4),uz=z*(nz/4.);
    __m512i iq=_mm512_min_epi64(_mm512_cvttpd_epi64(uq.z),_mm512_set1_epi64(nq-1));
    __m512i iz=_mm512_min_epi64(_mm512_cvttpd_epi64(uz.z),_mm512_set1_epi64(nz-1));
    V a=(uq-V(_mm512_cvtepi64_pd(iq)))*2-1,b=(uz-V(_mm512_cvtepi64_pd(iz)))*2-1;
    __m512i offset=_mm512_mullo_epi64(_mm512_add_epi64(_mm512_mullo_epi64(iq,_mm512_set1_epi64(nz)),iz),_mm512_set1_epi64(n*n));
    const double*table=&detail::expert_coeff[0][0][0][0];
    V rows[n];
    for(int i=0;i<n;i++){
        V p=gather(table+i*n+d,offset);
        for(int j=d-1;j>=0;j--)p=fma(p,b,gather(table+i*n+j,offset));
        rows[i]=p;
    }
    V R=rows[d];for(int i=d-1;i>=0;i--)R=fma(R,a,rows[i]);
    V p=fma(q*z,R,fma(V(-.25),z,V(1)));
    return V(1)+p/tau;
}
inline V correct(V w,V l,V q,V T,const E&e){
    V x=w-1,l2=l*l,l3=l2*l,iy=V(1)/e.y,iy3=iy*iy*iy,iu=V(1)/e.u;
    V d1=(3*e.t*x-2+2*l3*x*iy)*iu;
    V d2=(3*e.t+5*x*d1+2*q*l3*iy3)*iu;
    V d3=(7*x*d2+8*d1-6*q*l3*l2*x*iy3*iy*iy)*iu;
    V f=e.t-T,id1=V(1)/d1;
    V a=f*id1,b=d2*id1,c=d3*id1;
    V step=a*(V(1)-.5*a*b)/(V(1)-a*b+a*a*c/6);
    return w-step;
}
struct BatchCounters{std::size_t vector_successes=0,scalar_fallbacks=0,failures=0,direct_expert=0;};
// Inputs are independent Cartesian endpoint pairs, not preprocessed geometry.
// lw is an int array (0 short-way; 1 long-way). Buffers must not overlap.
inline BatchCounters solve_batch(std::size_t n,const double*r1,const double*r2,const double*dt,
                          double mu,const int*lw,double*v1,double*v2,int*status,double*residual=nullptr){
    BatchCounters counts;
    std::size_t i=0;
    for(;i+8<=n;i+=8){
        const __m256i way=_mm256_loadu_si256(reinterpret_cast<const __m256i*>(lw+i));
        const M longway=_mm256_cmpneq_epi32_mask(way,_mm256_setzero_si256());
        const M valid_way=_mm256_cmpeq_epi32_mask(way,_mm256_setzero_si256())|_mm256_cmpeq_epi32_mask(way,_mm256_set1_epi32(1));
        G g=prepare(load3(r1+3*i),load3(r2+3*i),V(mu),longway);
        g.good&=valid_way;
        V tof=load(dt+i),T=tof*g.scale,w,z,tau,l,q;
        M good;E check;
        if (expert_domain(g,T,z,tau)==0xff) {
            l=g.l;q=g.q;
            w=expert_predict(q,z,tau);
            check=evaluate(w,l,q);
            good=0xff;counts.direct_expert+=8;
        } else {
            good=g.good&(tof>V(0))&finite(tof)&predict(g.l,T,w);
            // Substitute harmless values before vector transcendental evaluation.
            l=sel(good,g.l,V(0));q=sel(good,g.q,V(1));T=sel(good,T,V(1));w=sel(good,w,V(1));
            E e=evaluate(w,l,q);
            w=correct(w,l,q,T,e);
            check=evaluate(w,l,q);
        }
        V error=abs(check.t-T)/T;
        good&=(w>V(0))&finite(w)&(error<=V(2e-15));
        V x=w-1,y=check.y,lx=l*x;
        V eta=sel(lx>V(0),q/(y+lx),y-lx);
        V zeta=sel(lx<V(0),q/(y-lx),y+lx);
        V a=sel(lx>V(0),l*eta-q*x,l*y-x);
        V b=sel(lx<V(0),l*zeta+q*x,l*y+x);
        V vt=g.sigma*zeta;
        V radial1=a-g.rho*b,radial2=a+g.rho*b;
        const M radial=abs(g.rho)>V(.95);
        if(radial){
            V rm=1-g.rho,rp=1+g.rho;
            rm=sel(g.rho>V(0),g.sigma*g.sigma/rp,rm);
            rp=sel(g.rho<V(0),g.sigma*g.sigma/rm,rp);
            radial1=sel(radial,fma(rm*l,y,-rp*x),radial1);
            radial2=sel(radial,fma(rp*l,y,-rm*x),radial2);
        }
        W3 out1=g.ir1*(g.g1*radial1)+g.it1*(g.g1*vt);
        W3 out2=g.ir2*(-g.g2*radial2)+g.it2*(g.g2*vt);
        good&=finite(out1)&finite(out2);
        store3(v1+3*i,out1);store3(v2+3*i,out2);
        if(residual)store(residual+i,error);
        for(int j=0;j<8;j++){
            if((good>>j)&1){status[i+j]=0;counts.vector_successes++;}
            else{
                const auto k=i+j;
                auto out=(lw[k]==0||lw[k]==1)?fastlambert_v2::solve({r1[3*k],r1[3*k+1],r1[3*k+2]},
                    {r2[3*k],r2[3*k+1],r2[3*k+2]},dt[k],mu,lw[k]!=0):fastlambert_v2::Result{};
                status[k]=static_cast<int>(out.status);
                v1[3*k]=out.v1.x;v1[3*k+1]=out.v1.y;v1[3*k+2]=out.v1.z;
                v2[3*k]=out.v2.x;v2[3*k+1]=out.v2.y;v2[3*k+2]=out.v2.z;
                if(residual)residual[k]=out.relative_tof_error;
                counts.scalar_fallbacks++;counts.failures+=status[k]!=0;
            }
        }
    }
    for(;i<n;i++){
        const auto out=(lw[i]==0||lw[i]==1)?fastlambert_v2::solve({r1[3*i],r1[3*i+1],r1[3*i+2]},
                    {r2[3*i],r2[3*i+1],r2[3*i+2]},dt[i],mu,lw[i]!=0):fastlambert_v2::Result{};
        v1[3*i]=out.v1.x;v1[3*i+1]=out.v1.y;v1[3*i+2]=out.v1.z;
        v2[3*i]=out.v2.x;v2[3*i+1]=out.v2.y;v2[3*i+2]=out.v2.z;
        status[i]=static_cast<int>(out.status);
        if(residual)residual[i]=out.relative_tof_error;
        counts.scalar_fallbacks++;counts.failures+=status[i]!=0;
    }
    return counts;
}
}} // namespace fastlambert_v2::simd
