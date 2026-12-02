// SPDX-License-Identifier: GPL-3.0-or-later
// Extended comparison; includes the original reproducible data generator.
// Does not change any production solver or original benchmark result.
#define main original_benchmark_main
#define fastlambert fastlambert_v1
#include "../references/v1/bench/benchmark.cpp"
#undef fastlambert
#undef main
#ifdef ENABLE_GOODING
#include "../references/gooding/fat_reference.hpp"
#endif

using FullFunction=int(*)(const Case&,double*);
struct FullMethod {const char* name;const char* implementation;FullFunction fn;};

// Assembled adapter: exact pinned PyKEP root kernel, with shared allocation-free
// geometry and terminal-velocity reconstruction. NOT the full PyKEP constructor.
FL_BENCH_NOINLINE int full_izzo_adapter(const Case& c,double* out) {
    const auto g=fl::prepare(c.r1,c.r2,1.,c.long_way);
    if(g.status!=fl::Status::success)return -1;
    const auto root=pykep_reference::solve_root(g.lambda,c.tof*g.time_scale);
    const double x=root.x,l=g.lambda;
    if(!std::isfinite(x)||!(x>-1))return -1;
    const double y=std::sqrt(g.q+l*l*x*x);
    const double eta=l*x>0 ? g.q/(y+l*x) : y-l*x;
    const double zeta=l*x<0 ? g.q/(y-l*x) : y+l*x;
    const double a=l*x>0 ? l*eta-g.q*x : l*y-x;
    const double b=l*x<0 ? l*zeta+g.q*x : l*y+x;
    const double vt=g.sigma*zeta;
    const auto v1=g.ir1*(g.g1*(a-g.rho*b))+g.it1*(g.g1*vt);
    const auto v2=g.ir2*(-g.g2*(a+g.rho*b))+g.it2*(g.g2*vt);
    out[0]=v1.x;out[1]=v1.y;out[2]=v1.z;
    out[3]=v2.x;out[4]=v2.y;out[5]=v2.z;
    return fl::finite(v1)&&fl::finite(v2)?0:-1;
}

#ifdef ENABLE_GOODING
FL_BENCH_NOINLINE int full_gooding(const Case& c,double* out) {
    const double a[3]={c.r1.x,c.r1.y,c.r1.z},b[3]={c.r2.x,c.r2.y,c.r2.z};
    return fat_reference::gooding(a,b,c.tof,c.long_way,out,out+3);
}
FL_BENCH_NOINLINE int full_gooding_fixed(const Case& c,double* out) {
    const double a[3]={c.r1.x,c.r1.y,c.r1.z},b[3]={c.r2.x,c.r2.y,c.r2.z};
    return fat_reference::gooding_fixed(a,b,c.tof,c.long_way,out,out+3);
}
#ifdef ENABLE_FAT_IZZO
FL_BENCH_NOINLINE int full_fat_izzo(const Case& c,double* out) {
    const double a[3]={c.r1.x,c.r1.y,c.r1.z},b[3]={c.r2.x,c.r2.y,c.r2.z};
    return fat_reference::izzo(a,b,c.tof,c.long_way,out,out+3);
}
#endif
#endif

double run_full_method(const std::vector<Case>& data,FullFunction fn) {
    double sum=0;double out[6];
    for(const auto& c:data) {
        const int info=fn(c,out);
        sum+=info>=0 ? checksum({out[0],out[1],out[2]},{out[3],out[4],out[5]}) : -1000;
    }
    return sum;
}

struct DistributionStats {
    std::size_t n=0;
    double mean=0,m2=0;
    void add(double x) {++n;const double d=x-mean;mean+=d/n;m2+=d*(x-mean);}
    double variance()const{return n>1?m2/(n-1):0;}
};
void write_numbers(std::ostream& o,const std::vector<double>& values) {
    o<<'[';for(std::size_t i=0;i<values.size();i++){if(i)o<<',';o<<values[i];}o<<']';
}
void write_stats(std::ostream& o,const std::vector<double>& v,bool raw=false) {
    DistributionStats s;for(double x:v)s.add(x);
    const double sd=std::sqrt(s.variance());
    o<<"{\"n\":"<<v.size()<<",\"mean\":"<<s.mean
     <<",\"sample_sd\":"<<sd<<",\"sample_variance\":"<<s.variance()
     <<",\"cv_percent\":"<<(s.mean==0?0:100*sd/s.mean)
     <<",\"min\":"<<quantile(v,0)<<",\"p01\":"<<quantile(v,.01)
     <<",\"p05\":"<<quantile(v,.05)<<",\"p10\":"<<quantile(v,.1)
     <<",\"median\":"<<quantile(v,.5)<<",\"p90\":"<<quantile(v,.9)
     <<",\"p95\":"<<quantile(v,.95)<<",\"p99\":"<<quantile(v,.99)
     <<",\"max\":"<<quantile(v,1);
    if(raw){o<<",\"raw\":";write_numbers(o,v);}
    o<<'}';
}
struct MethodValidation {
    std::size_t failures=0,warnings=0,compared=0;
    std::vector<double> errors;
};
std::vector<MethodValidation> validate_methods(const std::vector<Case>& data,
                                              const std::vector<FullMethod>& methods) {
    std::vector<MethodValidation> all(methods.size());
    for(const auto& c:data) {
        double ref[6];const int rc=latency_ivlam(c,ref);
        for(std::size_t i=0;i<methods.size();i++) {
            double output[6];const int code=methods[i].fn(c,output);
            auto& v=all[i];v.warnings+=code>0;
            bool good=code>=0;
            for(double x:output)good=good&&std::isfinite(x);
            if(!good){v.failures++;continue;}
            if(rc>=0) {
                const fl::Vec3 r1{ref[0],ref[1],ref[2]},r2{ref[3],ref[4],ref[5]};
                const fl::Vec3 a{output[0],output[1],output[2]},b{output[3],output[4],output[5]};
                const double error=std::max(fl::norm(a-r1),fl::norm(b-r2))/std::max(fl::norm(r1),fl::norm(r2));
                if(std::isfinite(error)){v.errors.push_back(error);v.compared++;}
                else v.failures++;
            }
        }
    }
    return all;
}

struct ExtendedLatency {std::vector<std::vector<double>> methods;std::vector<double> empty;};
ExtendedLatency measure_full_latencies(const std::vector<Case>& data,
                                        const std::vector<FullMethod>& methods,int scenario) {
    ExtendedLatency result;result.methods.resize(methods.size());
    const std::size_t n=std::min<std::size_t>(8192,data.size());
    for(auto& v:result.methods)v.reserve(n);result.empty.reserve(n);
    std::mt19937_64 rng(seed+800+scenario);
    std::vector<int> order(methods.size());std::iota(order.begin(),order.end(),0);
    for(std::size_t i=0;i<n;i++) {
        const auto& c=data[rng()%data.size()];double output[6];
        const auto b=Clock::now();
        std::atomic_signal_fence(std::memory_order_seq_cst);
        std::atomic_signal_fence(std::memory_order_seq_cst);
        const auto e=Clock::now();
        result.empty.push_back(std::chrono::duration<double,std::nano>(e-b).count());
        std::shuffle(order.begin(),order.end(),rng);
        for(int j:order) {
            const auto begin=Clock::now();
            std::atomic_signal_fence(std::memory_order_seq_cst);
            const int status=methods[j].fn(c,output);
            std::atomic_signal_fence(std::memory_order_seq_cst);
            const auto end=Clock::now();
            consumed_checksum=status>=0?checksum({output[0],output[1],output[2]},
                                                 {output[3],output[4],output[5]}):-1000;
            result.methods[j].push_back(std::chrono::duration<double,std::nano>(end-begin).count());
        }
    }
    return result;
}

