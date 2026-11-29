// SPDX-License-Identifier: MIT
// Zero-revolution, unperturbed two-body Lambert solver. C++17, IEEE binary64.
// Mathematics: Lancaster & Blanchard (1969), Gooding (1990), Izzo (2015).
#pragma once
#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <limits>
#include "expert.hpp"

#ifndef FASTLAMBERT2_PREDICTOR_HEADER
#define FASTLAMBERT2_PREDICTOR_HEADER "predictor.hpp"
#endif
#if !defined(FASTLAMBERT2_DISABLE_PREDICTOR) && __has_include(FASTLAMBERT2_PREDICTOR_HEADER)
#include FASTLAMBERT2_PREDICTOR_HEADER
#define FASTLAMBERT2_HAS_PREDICTOR 1
#endif

namespace fastlambert_v2 {

struct Vec3 { double x, y, z; };
inline Vec3 operator+(Vec3 a, Vec3 b) { return {a.x+b.x,a.y+b.y,a.z+b.z}; }
inline Vec3 operator-(Vec3 a, Vec3 b) { return {a.x-b.x,a.y-b.y,a.z-b.z}; }
inline Vec3 operator*(Vec3 a, double b) { return {a.x*b,a.y*b,a.z*b}; }
inline double dot(Vec3 a, Vec3 b) { return a.x*b.x+a.y*b.y+a.z*b.z; }
inline Vec3 cross(Vec3 a, Vec3 b) {
    return {a.y*b.z-a.z*b.y,a.z*b.x-a.x*b.z,a.x*b.y-a.y*b.x};
}
inline bool finite(Vec3 a) {
    return std::isfinite(a.x)&&std::isfinite(a.y)&&std::isfinite(a.z);
}
inline double norm(Vec3 a) {
    const double d=dot(a,a);
    return d>std::numeric_limits<double>::min() && std::isfinite(d)
        ? std::sqrt(d) : std::hypot(a.x,a.y,a.z);
}

enum class Status : int { success=0, invalid_input=1, degenerate_geometry=2, no_convergence=3 };
inline const char* status_message(Status s) {
    switch(s) {
    case Status::success:return "success";
    case Status::invalid_input:return "invalid or unrepresentable input";
    case Status::degenerate_geometry:return "collinear or coincident endpoints: plane unspecified";
    default:return "requested residual was not reached";
    }
}
inline constexpr double nan=std::numeric_limits<double>::quiet_NaN();
struct Result {
    Vec3 v1{nan,nan,nan},v2{nan,nan,nan};
    Status status=Status::invalid_input;
    double relative_tof_error=nan;
    int iterations=0;
    bool used_fallback=false;
    double x=nan;
    bool used_predictor=false;
};

// Cache this object when only time of flight changes. No dynamic allocation.
struct Geometry {
    Vec3 ir1{},ir2{},it1{},it2{};
    double lambda=0,q=0,rho=0,sigma=0,g1=0,g2=0,time_scale=0;
    Status status=Status::invalid_input;
};

inline Geometry prepare(Vec3 r1,Vec3 r2,double mu,bool long_way=false) {
    Geometry g;
    if(!finite(r1)||!finite(r2)||!(mu>0)||!std::isfinite(mu))return g;
    const double a=norm(r1),b=norm(r2);
    if(!(a>0)||!(b>0)||!std::isfinite(a)||!std::isfinite(b))return g;
    g.ir1=r1*(1/a);g.ir2=r2*(1/b);
    const auto dop=[](double a,double b,double c,double d) {
        const double cd=c*d;
        return std::fma(a,b,-cd)+std::fma(-c,d,cd);
    };
    Vec3 u=r1,v=r2;
    double aa=a,bb=b;
    if (!(std::max(a,b)<0x1p250 && std::min(a,b)>0x1p-250)) {
        int exponent=0; std::frexp(std::max(a,b),&exponent);
        u={std::scalbn(r1.x,-exponent),std::scalbn(r1.y,-exponent),std::scalbn(r1.z,-exponent)};
        v={std::scalbn(r2.x,-exponent),std::scalbn(r2.y,-exponent),std::scalbn(r2.z,-exponent)};
        aa=std::scalbn(a,-exponent);bb=std::scalbn(b,-exponent);
    }
    const Vec3 h{dop(u.y,v.z,u.z,v.y),dop(u.z,v.x,u.x,v.z),dop(u.x,v.y,u.y,v.x)};
    const double hn=norm(h),sine=(hn/aa)/bb;
    if (!(sine>32*std::numeric_limits<double>::epsilon())) {
        g.status=Status::degenerate_geometry;return g;
    }
    const double c=norm(r2-r1),s=a*.5+b*.5+c*.5;
    if(!(c>0)||!(s>0)||!std::isfinite(s))return g;
    const double ar=a/s,br=b/s;
    g.q=c/s;
    // The usual sqrt(1-c/s) loses the near-antipodal geometry.
    double l=g.q<.99 ? std::sqrt(std::max(0.,1-g.q))
        : .5*norm(g.ir1+g.ir2)*std::sqrt(ar*br);
    g.lambda=long_way ? -l:l;
    // a-b = (|r1|^2-|r2|^2)/(a+b). Using the chord avoids catastrophic
    // cancellation of separately rounded radii on short arcs.
    const Vec3 ec=(r2-r1)*(1/c);
    const double invsum=1/(a*.5+b*.5);
    const Vec3 midpoint=r1*.5+r2*.5;
    g.rho=-dot(midpoint*invsum,ec);
    g.sigma=std::abs(g.rho)<.95 ? std::sqrt(std::max(0.,(1-g.rho)*(1+g.rho)))
        : std::sqrt(ar*br)*norm(g.ir1-g.ir2)/g.q;
    const Vec3 ih=h*((long_way ? -1.:1.)/hn);
    g.it1=cross(ih,g.ir1);g.it2=cross(ih,g.ir2);
    const double vscale=std::sqrt(mu/s);
    g.g1=(vscale*.70710678118654752440)/ar;
    g.g2=(vscale*.70710678118654752440)/br;
    g.time_scale=(vscale*1.4142135623730950488)/s;
    if(!std::isfinite(g.g1)||!std::isfinite(g.g2)||!(g.time_scale>0)
       ||!std::isfinite(g.time_scale))return g;
    g.status=Status::success;return g;
}

namespace detail {
inline constexpr double pi=3.141592653589793238462643383279502884;
inline constexpr std::array<double,32> hypergeom_coefficients=[] {
    std::array<double,32> a{};a[0]=1;
    for(int k=1;k<32;++k)a[k]=a[k-1]*(k+2.)/(k+1.5);
    return a;
}();
inline int series_degree(double s) {
    const double a=std::abs(s);
    return a<.005 ? 7 : (a<.05 ? 14 : 26);
}
inline double hypergeom(double s) {
    const int n=series_degree(s);double h=hypergeom_coefficients[n];
    for(int k=n-1;k>=0;--k)h=h*s+hypergeom_coefficients[k];
    return h;
}
struct Evaluation { double t,y,eta,u,s,h;bool battin; };

// Iterate in w=1+x, retaining small positive w for long elliptic flights.
// Forming 1-x*x from a rounded x would lose those flights' time accuracy.
inline Evaluation evaluate(double w,double l,double q) {
    const double x=w-1,u=w*(2-w),l2=l*l;
    const double y=std::sqrt(q+l2*x*x);
    const double eta=l*x>0 ? q/(y+l*x) : y-l*x;
    const double oneml=l>0 ? q/(1+l) : 1-l;
    const double s=.5*(oneml-x*eta);
    if(x>0 && std::abs(s)<.2) {
        const double h=hypergeom(s);
        return {(2./3.)*eta*eta*eta*h+2*l*eta,y,eta,u,s,h,true};
    }
    const double z=std::sqrt(std::abs(u));
    const double psi=u>0 ? std::atan2(eta*z,x*y+l*u)
        : std::asinh(eta*z);
    return {(psi/z-x+l*y)/u,y,eta,u,s,0,false};
}

inline void derivatives(const Evaluation& e,double w,double l,double q,
                        double& d1,double& d2,double& d3) {
    const double x=w-1,l2=l*l,l3=l2*l,y=e.y,y2=y*y;
    if(e.battin && (std::abs(e.u)<.1 || q<1e-5)) {
        // Differentiate Battin's convergent polynomial analytically. This
        // avoids the 0/0 derivative recurrences at the parabolic boundary.
        const int n=series_degree(e.s);
        double h=hypergeom_coefficients[n],h1=0,h2=0,h3=0;
        for(int k=n-1;k>=0;--k) {
            h3=h3*e.s+3*h2;h2=h2*e.s+2*h1;
            h1=h1*e.s+h;h=h*e.s+hypergeom_coefficients[k];
        }
        const double a=e.eta,ap=-l*a/y,app=l2*q/(y*y2);
        const double appp=-3*l2*l2*q*x/(y*y2*y2);
        const double sp=-.5*(a+x*ap),spp=-ap-.5*x*app;
        const double sppp=-1.5*app-.5*x*appp;
        const double hp=h1*sp,hpp=h2*sp*sp+h1*spp;
        const double hppp=h3*sp*sp*sp+3*h2*sp*spp+h1*sppp;
        const double b=a*a*a,bp=3*a*a*ap;
        const double bpp=6*a*ap*ap+3*a*a*app;
        const double bppp=6*ap*ap*ap+18*a*ap*app+3*a*a*appp;
        d1=(2./3.)*(bp*h+b*hp)+2*l*ap;
        d2=(2./3.)*(bpp*h+2*bp*hp+b*hpp)+2*l*app;
        d3=(2./3.)*(bppp*h+3*bpp*hp+3*bp*hpp+b*hppp)+2*l*appp;
        return;
    }
    const double iu=1/e.u;
    d1=(3*e.t*x-2+2*l3*x/y)*iu;
    d2=(3*e.t+5*x*d1+2*q*l3/(y*y2))*iu;
    d3=(7*x*d2+8*d1-6*q*l3*l2*x/(y*y2*y2))*iu;
}

inline double analytic_seed(double l,double q,double T) {
    const double sq=std::sqrt(q);
    const double T0=std::atan2(sq,l)+l*sq;
    const double oneml=l>0 ? q/(1+l) : 1-l;
    const double d3=oneml*(1+l+l*l),T1=(2./3.)*d3;
    if(T>=T0)return std::pow(T0/T,2./3.);
    if(T<=T1) {
        const double d5=d3+l*l*l*q;
        return 2+2.5*(T1/T)*(T1-T)/d5;
    }
    return std::pow(T0/T,.69314718055994530942/std::log(T0/T1));
}
struct Root {
    double w=nan,error=nan;int iterations=0;bool success=false,fallback=false,predictor=false;
};

inline Root invert(double l,double q,double T) {
    Root r;
    if(!(T>0)||!std::isfinite(T))return r;
    double w=0;
    if (expert_predict(l,q,T,w)) { r.predictor=true; }
    else
#ifdef FASTLAMBERT2_HAS_PREDICTOR
    if(predict_w(l,T,w)) { r.predictor=true; }
    else
#endif
    w=analytic_seed(l,q,T);
    if(!(w>0)||!std::isfinite(w))return r;
    constexpr double tolerance=2e-15;
    double best_w=nan,best_error=std::numeric_limits<double>::infinity();
    double lo=0,hi=std::numeric_limits<double>::infinity();
    for(int k=0;k<20;++k) {
        const Evaluation e=evaluate(w,l,q);
        const double f=e.t-T;
        r.w=w;r.error=std::abs(f)/T;r.iterations=k;
        if(r.error<best_error){best_error=r.error;best_w=w;}
        if(std::isfinite(e.t)&&r.error<=tolerance) {r.success=true;return r;}
        if(!std::isfinite(e.t)||!(e.t>0))break;
        if(f>0)lo=w;else hi=w;
        double d1,d2,d3;derivatives(e,w,l,q,d1,d2,d3);
        // Ratio form avoids overflow from squaring derivatives on extreme arcs.
        const double a=f/d1,b=d2/d1,c=d3/d1;
        const double step=a*(1-.5*a*b)/(1-a*b+a*a*c/6);
        double wn=w-step;
        if(!(wn>lo&&wn<hi)||!std::isfinite(wn)) {
            r.fallback=true;
            wn=std::isfinite(hi) ? .5*(lo+hi) : 2*w;
        }
        if(wn==w)break;
        w=wn;
    }
    if(best_error<=8e-15){r.w=best_w;r.error=best_error;r.success=true;return r;}
    // Deterministic bracketed fallback; never label an unchecked value success.
    r.fallback=true;
    if(!std::isfinite(hi)) {
        hi=std::max(2.,2*w);
        for(int k=0;k<128;++k) {
            const auto e=evaluate(hi,l,q);
            if(e.t<=T&&e.t>0)break;
            lo=hi;hi*=2;
            if(!std::isfinite(hi))return r;
        }
    }
    for(int k=0;k<100;++k) {
        w=lo>0&&hi>4*lo ? std::sqrt(lo)*std::sqrt(hi) : .5*(lo+hi);
        const auto e=evaluate(w,l,q);
        r.w=w;r.error=std::abs(e.t-T)/T;++r.iterations;
        if(r.error<best_error){best_error=r.error;best_w=w;}
        if(std::isfinite(e.t)&&r.error<=tolerance) {r.success=true;return r;}
        if(!std::isfinite(e.t)||!(e.t>0))return r;
        if(e.t>T)lo=w;else hi=w;
        if(w==lo&&std::nextafter(lo,hi)>=hi)break;
    }
    if(best_error<=8e-15){r.w=best_w;r.error=best_error;r.success=true;}
    return r;
}
} // namespace detail

inline Result solve(const Geometry& g,double tof) {
    Result out;out.status=g.status;
    if(g.status!=Status::success)return out;
    if(!(tof>0)||!std::isfinite(tof)) {out.status=Status::invalid_input;return out;}
    const double T=tof*g.time_scale;
    if(!(T>0)||!std::isfinite(T)) {out.status=Status::invalid_input;return out;}
    const auto r=detail::invert(g.lambda,g.q,T);
    out.relative_tof_error=r.error;out.iterations=r.iterations;
    out.used_fallback=r.fallback;out.used_predictor=r.predictor;out.x=r.w-1;
    if(!r.success) {out.status=Status::no_convergence;return out;}
    const double x=r.w-1,l=g.lambda,y=std::sqrt(g.q+l*l*x*x);
    const double eta=l*x>0 ? g.q/(y+l*x) : y-l*x;
    const double zeta=l*x<0 ? g.q/(y-l*x) : y+l*x;
    const double a=l*x>0 ? l*eta-g.q*x : l*y-x;
    const double b=l*x<0 ? l*zeta+g.q*x : l*y+x;
    const double vt=g.sigma*zeta;
    double radial1=a-g.rho*b,radial2=a+g.rho*b;
    if (std::abs(g.rho)>.95) {
        double rm=1-g.rho,rp=1+g.rho;
        if(g.rho>0)rm=g.sigma*g.sigma/rp;else rp=g.sigma*g.sigma/rm;
        radial1=std::fma(rm*l,y,-rp*x);
        radial2=std::fma(rp*l,y,-rm*x);
    }
    const double vr1=g.g1*radial1,vr2=-g.g2*radial2;
    out.v1=g.ir1*vr1+g.it1*(g.g1*vt);
    out.v2=g.ir2*vr2+g.it2*(g.g2*vt);
    if(!finite(out.v1)||!finite(out.v2)) {
        out.v1=out.v2={nan,nan,nan};out.status=Status::no_convergence;return out;
    }
    out.status=Status::success;return out;
}
inline Result solve(Vec3 r1,Vec3 r2,double tof,double mu,bool long_way=false) {
    return solve(prepare(r1,r2,mu,long_way),tof);
}
} // namespace fastlambert_v2
