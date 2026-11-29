#include "fastlambert_v2/lambert.hpp"

#include <array>
#include <cmath>
#include <cstdlib>
#include <iostream>
#include <limits>

extern "C" int fl_solve(const double*, const double*, double, double, int,
                        double*, double*, double*);

namespace {
int failures = 0;
int checks = 0;
void check(bool condition, const char* message) {
    ++checks;
    if (!condition) {
        ++failures;
        std::cerr << "FAIL: " << message << '\n';
    }
}
double norm(fastlambert_v2::Vec3 a) {
    return std::hypot(std::hypot(a.x,a.y),a.z);
}
double distance(fastlambert_v2::Vec3 a, fastlambert_v2::Vec3 b) {
    return norm({a.x-b.x,a.y-b.y,a.z-b.z});
}
fastlambert_v2::Vec3 neg(fastlambert_v2::Vec3 a) {return {-a.x,-a.y,-a.z};}
}

int main() {
    using fastlambert_v2::Vec3;
    using fastlambert_v2::solve;
    const double pi = std::acos(-1.0);
    // Closed-form circular arcs exercise both transfer directions independently
    // of any Lambert or universal-variable implementation.
    for (double radius : {1e-4, 1.0, 7000.0, 1e8}) {
        for (double mu : {1e-6, 1.0, 398600.4418, 1e20}) {
            for (double theta : {1e-5, .01, .4, pi-.001, pi+.001, 5.0, 2*pi-.001}) {
                const double speed=std::sqrt(mu/radius);
                const double dt=theta*std::sqrt(radius/mu)*radius;
                const Vec3 r1{radius,0,0};
                const Vec3 r2{radius*std::cos(theta),radius*std::sin(theta),0};
                const auto result=solve(r1,r2,dt,mu,theta>pi);
                check(static_cast<int>(result.status)==0,"circular solve succeeded");
                check(distance(result.v1,{0,speed,0})/speed < 2e-9,
                      "circular departure velocity");
                check(distance(result.v2,{-speed*std::sin(theta),speed*std::cos(theta),0})/speed<2e-9,
                      "circular arrival velocity");
                const auto reverse=solve(r2,r1,dt,mu,theta>pi);
                check(static_cast<int>(reverse.status)==0,"time reversal succeeded");
                check(distance(reverse.v1,neg(result.v2))/speed<2e-11,
                      "time reversal departure velocity");
                check(distance(reverse.v2,neg(result.v1))/speed<2e-11,
                      "time reversal arrival velocity");
            }
        }
    }
    const Vec3 r1{1,0,0}, r2{0,1,0};
    check(static_cast<int>(solve(r1,r2,0,1).status)!=0,"zero time rejected");
    check(static_cast<int>(solve(r1,r2,-1,1).status)!=0,"negative time rejected");
    check(static_cast<int>(solve(r1,r2,1,0).status)!=0,"zero mu rejected");
    check(static_cast<int>(solve(r1,r2,1,-1).status)!=0,"negative mu rejected");
    check(static_cast<int>(solve({0,0,0},r2,1,1).status)!=0,"zero position rejected");
    check(static_cast<int>(solve(r1,{2,0,0},1,1).status)==2,"collinear endpoints rejected");
    check(static_cast<int>(solve(r1,{-1,0,0},pi,1).status)==2,"antipodal undefined plane rejected");
    const double nan=std::numeric_limits<double>::quiet_NaN();
    const double inf=std::numeric_limits<double>::infinity();
    check(static_cast<int>(solve({nan,0,0},r2,1,1).status)!=0,"NaN position rejected");
    check(static_cast<int>(solve(r1,r2,nan,1).status)!=0,"NaN time rejected");
    check(static_cast<int>(solve(r1,r2,inf,1).status)!=0,"infinite time rejected");
    check(static_cast<int>(solve(r1,r2,1,inf).status)!=0,"infinite mu rejected");
    const double a[3]={1,0,0}, b[3]={0,1,0};
    double va[3],vb[3],diagnostics[4];
    int code=fl_solve(a,b,pi/2,1,0,va,vb,diagnostics);
    check(code==0,"C API success");
    check(std::abs(va[0])<1e-11 && std::abs(va[1]-1)<1e-11,"C API correct velocity");
    code=fl_solve(a,b,1,1,2,va,vb,diagnostics);
    check(code!=0,"C API invalid branch flag rejected");
    check(std::isnan(va[0]) && std::isnan(vb[0]),"C API invalid output marked NaN");
    code=fl_solve(a,b,-1,1,0,va,vb,diagnostics);
    check(code!=0,"C API negative time rejected");
    check(std::isnan(va[0]) && std::isnan(vb[0]),"C API failure output marked NaN");
#ifdef FASTLAMBERT_HAS_PREDICTOR
    // Index-boundary coverage is especially useful under ASan/UBSan. Physical
    // accuracy is checked independently by tests/validate.py; these assertions
    // test the lookup's declared input domain and positive finite output.
    for (double lambda : {-.98,-.5,-0.,0.,.5,.98}) {
        const double al=std::abs(lambda);
        const double small=std::sqrt((1-al)*(1+al))*(1.57079632679489661923+
                                                   0.42920367320510338077*al);
        const double scale=lambda>=0 ? small : pi-small;
        for (int exponent : {-12,-2,-1,0,1,11}) {
            for (double mantissa : {1.,1.25,1.5,1.75,1.99999}) {
                double w=nan;
                const bool accepted=fastlambert_v2::detail::predict_w(
                    lambda,scale*std::ldexp(mantissa,exponent),w);
                check(accepted,"predictor admits in-domain table boundaries");
                check(std::isfinite(w)&&w>0,"predictor boundary output finite and positive");
            }
        }
        double w=nan;
        check(!fastlambert_v2::detail::predict_w(lambda,scale*0x1p12,w),
              "predictor excludes upper time boundary");
    }
    double predicted=nan;
    for (double lambda : {-1.,1.,nan,inf})
        check(!fastlambert_v2::detail::predict_w(lambda,1.,predicted),
              "predictor rejects out-of-domain geometry");
    for (double time : {0.,-1.,nan,inf})
        check(!fastlambert_v2::detail::predict_w(0.,time,predicted),
              "predictor rejects invalid time");
#endif
    std::cout<<"native checks="<<checks<<" failures="<<failures<<'\n';
    return failures ? EXIT_FAILURE : EXIT_SUCCESS;
}
