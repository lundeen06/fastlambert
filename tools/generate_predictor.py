#!/usr/bin/env python3
"""Generate the deterministic inverse-TOF warm starter.

The generated table approximates the zero-revolution Lambert inverse map. It is
only an initial guess; the solver must refine it and verify the physical time.
Labels use bounded bisection of the analytic TOF equation, independent of the
production solver. A held-out RNG stream plus boundary samples measures error.

Reference: D. Izzo, Revisiting Lambert's problem (2015),
https://arxiv.org/abs/1403.2705 (equations 18, 20 and 21).

Usage: python3 tools/generate_predictor.py
Requires numpy/scipy only during offline generation; runtime needs neither.
"""
from pathlib import Path
import argparse
import json
import numpy as np
from scipy.special import hyp2f1

ROOT = Path(__file__).resolve().parents[1]
LAM_MAX = 0.999
EXP_MIN, EXP_MAX = -10, 0
U_MIN, U_MAX = -8.0, 8.0
# The difficult x≈0 region is centered close to u=0 by a cheap approximation
# of T(x=0). Fine time bins there avoid a much larger uniform table.
TIME_EDGES = np.unique(np.r_[np.arange(-8.,-2.,1.), np.arange(-2.,-.5,.25),
                            np.arange(-.5,.5,.0625),np.arange(.5,2.,.25),
                            np.arange(2.,9.,1.)])


def tof(x, lam):
    """Stable dimensionless zero-revolution time (numpy broadcasting)."""
    x, lam = np.broadcast_arrays(np.asarray(x, float), np.asarray(lam, float))
    d = (1.0-x)*(1.0+x)
    y = np.sqrt((1.0-lam)*(1.0+lam)+(lam*x)**2)
    eta = y-lam*x
    pos = lam*x > 0
    eta[pos] = ((1.0-lam[pos])*(1.0+lam[pos]))/(y[pos]+lam[pos]*x[pos])
    out = np.empty_like(x)
    near = (x > 0.6) & (x < 1.4)
    if np.any(near):
        ss = (1.0-lam[near]-x[near]*eta[near])*0.5
        q = (4.0/3.0)*hyp2f1(3.0,1.0,2.5,ss)
        out[near] = (eta[near]**3*q+4.0*lam[near]*eta[near])*0.5
    elliptic = (x < 1.0) & ~near
    if np.any(elliptic):
        arg = x[elliptic]*y[elliptic]+lam[elliptic]*d[elliptic]
        psi = np.arccos(np.clip(arg,-1.0,1.0))
        out[elliptic] = (psi/np.sqrt(d[elliptic])-x[elliptic]+lam[elliptic]*y[elliptic])/d[elliptic]
    hyperbolic = (x > 1.0) & ~near
    if np.any(hyperbolic):
        root = np.sqrt(-d[hyperbolic])
        psi = np.arcsinh(eta[hyperbolic]*root)
        out[hyperbolic] = (psi/root-x[hyperbolic]+lam[hyperbolic]*y[hyperbolic])/d[hyperbolic]
    return out


def time_scale(lam):
    """Cheap smooth-per-sign approximation of T(0); not used as physics."""
    a=np.abs(lam)
    small=np.sqrt((1-a)*(1+a))*(np.pi/2+(2-np.pi/2)*a)
    return np.where(lam>=0,small,np.pi-small)


def inverse_z(lam,u):
    """Solve log1p(x) by independent bounded monotonic bisection."""
    lam,u=np.broadcast_arrays(lam,u)
    target=time_scale(lam)*np.exp(u)
    lo=np.full_like(target,-16.)
    hi=np.full_like(target,20.)
    for _ in range(59):
        mid=(lo+hi)*.5
        high_time=tof(np.expm1(mid),lam)>target
        lo=np.where(high_time,mid,lo)
        hi=np.where(high_time,hi,mid)
    return (lo+hi)*.5


def fit(subdivisions,degree):
    """Tensor Chebyshev fit, with dyadic geometry bins near both endpoints."""
    n=degree+1
    half_nl=(EXP_MAX-EXP_MIN)*subdivisions
    nl=2*half_nl
    theta=np.pi*(np.arange(n)+.5)/n
    nodes=np.cos(theta)
    li=np.arange(nl)[:,None,None,None]
    exponents=EXP_MIN+(li%half_nl)//subdivisions
    fractions=li%subdivisions
    delta=np.exp2(exponents)*(1+(fractions+(nodes[None,None,:,None]+1)*.5)/subdivisions)
    lam=np.where(li<half_nl,-1.,1.)*(1-delta)
    u=TIME_EDGES[:-1][None,:,None,None]+np.diff(TIME_EDGES)[None,:,None,None]*(nodes[None,None,None,:]+1)*.5
    values=inverse_z(lam,u)
    transform=np.cos(np.arange(n)[:,None]*theta[None,:])*(2/n)
    transform[0,:]*=.5
    return np.einsum('ak,ijkl,bl->ijab',transform,values,transform)


def evaluate(coeff,lam,u):
    nl,nt,n,_=coeff.shape
    subdivisions=nl//(2*(EXP_MAX-EXP_MIN))
    half_nl=nl//2
    m,e=np.frexp(1-np.abs(lam))
    lf=(e-1-EXP_MIN)*subdivisions+(2*m-1)*subdivisions
    local_i=np.minimum(np.floor(lf).astype(int),half_nl-1)
    li=local_i+(lam>=0)*half_nl
    a=2*(lf-local_i)-1
    ti=np.clip(np.searchsorted(TIME_EDGES,u,side='right')-1,0,nt-1)
    b=2*(u-TIME_EDGES[ti])/(TIME_EDGES[ti+1]-TIME_EDGES[ti])-1
    return np.einsum('ni,nij,nj->n',np.polynomial.chebyshev.chebvander(a,n-1),
                     coeff[li,ti],np.polynomial.chebyshev.chebvander(b,n-1))


def statistics(coeff,lam,u,truth):
    pred=evaluate(coeff,lam,u)
    xtrue=np.expm1(truth)
    xpred=np.expm1(pred)
    err=np.abs(xpred-xtrue)/(1+np.abs(xtrue))
    residual=np.abs(tof(xpred,lam)/(time_scale(lam)*np.exp(u))-1)
    return {'table_bytes':int(coeff.nbytes),'max_scaled_x_error':float(np.max(err)),
            'p99_scaled_x_error':float(np.quantile(err,.99)),
            'max_relative_tof_error_before_correction':float(np.max(residual)),
            'p99_relative_tof_error_before_correction':float(np.quantile(residual,.99))}


def write_header(coeff,output):
    nl,nt,n,_=coeff.shape
    subdivisions=nl//(2*(EXP_MAX-EXP_MIN))
    half_nl=nl//2
    output.parent.mkdir(parents=True,exist_ok=True)
    # Offline Chebyshev-to-monomial conversion enables nested Horner at runtime.
    poly=np.zeros_like(coeff)
    for i in range(nl):
        for j in range(nt):
            tmp=np.zeros((n,n))
            for a in range(n):
                p=np.polynomial.chebyshev.cheb2poly(coeff[i,j,a,:]);tmp[a,:len(p)]=p
            for b in range(n):
                p=np.polynomial.chebyshev.cheb2poly(tmp[:,b]);poly[i,j,:len(p),b]=p
    with output.open('w') as f:
        f.write('// Generated by tools/generate_predictor.py; do not edit coefficients by hand.\n')
        f.write('// Warm start only: root correction and residual verification are required.\n')
        f.write('#pragma once\n#include <cmath>\n#include <cstdint>\n#include <cstring>\n#include <limits>\n\n')
        f.write('namespace fastlambert { namespace detail {\n')
        f.write(f'inline constexpr int predictor_nl={nl}, predictor_nt={nt};\n')
        f.write(f'alignas(64) inline constexpr double predictor_coeff[{nl}][{nt}][{n}][{n}] = {{\n')
        for i in range(nl):
            f.write('  {\n')
            for j in range(nt):
                f.write('    {')
                for a in range(n):
                    if a:f.write(',')
                    f.write('{'+','.join(format(v,'.17g') for v in poly[i,j,a])+'}')
                f.write('},\n')
            f.write('  },\n')
        f.write('};\n\n')
        f.write('inline bool predict_w(double lambda,double T,double &w) noexcept {\n')
        f.write('    static_assert(sizeof(double)==8 && std::numeric_limits<double>::is_iec559,"requires IEEE binary64");\n')
        f.write(f'    if (!(lambda>={-LAM_MAX:.17g} && lambda<={LAM_MAX:.17g}) || !(T>0.0)) return false;\n')
        f.write('    const double a_lambda=std::abs(lambda);\n')
        f.write('    const double beta=std::sqrt((1.0-a_lambda)*(1.0+a_lambda));\n')
        f.write('    const double small=beta*(1.57079632679489661923+0.42920367320510338077*a_lambda);\n')
        f.write('    const double scale=lambda>=0.0 ? small : 3.14159265358979323846-small;\n')
        f.write('    const double u=std::log(T/scale);\n')
        f.write('    if (!(u>=-8.0 && u<8.0)) return false;\n')
        f.write('    const double delta=1.0-a_lambda;\n')
        f.write('    std::uint64_t bits; std::memcpy(&bits,&delta,sizeof bits);\n')
        f.write('    const int exponent=static_cast<int>((bits>>52)&0x7ff)-1023;\n')
        f.write('    const std::uint64_t mbits=(bits&((std::uint64_t(1)<<52)-1))|(std::uint64_t(1023)<<52);\n')
        f.write('    double mantissa; std::memcpy(&mantissa,&mbits,sizeof mantissa);\n')
        f.write(f'    const double lf=(exponent-({EXP_MIN})+mantissa-1.0)*{subdivisions};\n')
        f.write(f'    const int local_i=static_cast<int>(lf)<{half_nl} ? static_cast<int>(lf) : {half_nl-1};\n')
        f.write(f'    const int il=local_i+(lambda>=0.0 ? {half_nl} : 0);\n')
        f.write('    double tf;\n')
        f.write('    if (u<-2.0) tf=u+8.0;\n')
        f.write('    else if (u<-.5) tf=6.0+(u+2.0)*4.0;\n')
        f.write('    else if (u<.5) tf=12.0+(u+.5)*16.0;\n')
        f.write('    else if (u<2.0) tf=28.0+(u-.5)*4.0;\n')
        f.write('    else tf=34.0+(u-2.0);\n')
        f.write(f'    const int it=static_cast<int>(tf)<{nt} ? static_cast<int>(tf) : {nt-1};\n')
        f.write('    const double a=2.0*(lf-local_i)-1.0,b=2.0*(tf-it)-1.0;\n')
        f.write('    const auto &c=predictor_coeff[il][it];\n')
        for a in range(n):
            expr=f'c[{a}][{n-1}]'
            for b in range(n-2,-1,-1):expr=f'({expr}*b+c[{a}][{b}])'
            f.write(f'    const double p{a}={expr};\n')
        expr=f'p{n-1}'
        for a in range(n-2,-1,-1):expr=f'({expr}*a+p{a})'
        f.write(f'    const double z={expr};\n')
        f.write('    w=std::exp(z);\n    return std::isfinite(w) && w>0.0;\n}\n')
        f.write('inline bool predict_x(double lambda,double T,double &x) noexcept {double w;if(!predict_w(lambda,T,w))return false;x=w-1.0;return true;}\n')
        f.write('}} // namespace fastlambert::detail\n')


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--subdivisions',type=int,default=2)
    ap.add_argument('--degree',type=int,default=3)
    ap.add_argument('--samples',type=int,default=50000)
    ap.add_argument('--explore',action='store_true')
    ap.add_argument('--output',type=Path,default=ROOT/'tools/experiments/predictor_log.hpp')
    args=ap.parse_args()
    rng=np.random.default_rng(20261031)
    lam=rng.uniform(-LAM_MAX,LAM_MAX,args.samples)
    u=rng.uniform(U_MIN,U_MAX,args.samples)
    nb=max(1000,args.samples//10)
    lam=np.r_[lam,np.full(nb,-LAM_MAX),np.full(nb,LAM_MAX),np.linspace(-LAM_MAX,LAM_MAX,nb)]
    u=np.r_[u,np.linspace(U_MIN,U_MAX,nb),np.linspace(U_MIN,U_MAX,nb),np.zeros(nb)]
    truth=inverse_z(lam,u)
    configs=[(args.subdivisions,args.degree)]
    if args.explore:configs=[(1,3),(2,3),(4,3),(1,4),(2,4),(1,5)]
    records=[]
    for subdivisions,degree in configs:
        coeff=fit(subdivisions,degree)
        record={'geometry_subdivisions_per_octave':subdivisions,'grid':list(coeff.shape[:2]),
                'degree':degree,'lambda_domain':[-LAM_MAX,LAM_MAX],'log_time_ratio_domain':[U_MIN,U_MAX],
                'validation_samples':int(len(lam)),**statistics(coeff,lam,u,truth)}
        records.append(record)
        print(json.dumps(record),flush=True)
        if not args.explore:
            write_header(coeff,args.output)
            (ROOT/'results/predictor_log.json').write_text(json.dumps(record,indent=2)+'\n')
    if args.explore:
        (ROOT/'results/predictor_exploration.json').write_text(json.dumps(records,indent=2)+'\n')

if __name__=='__main__':main()
