// SPDX-License-Identifier: GPL-3.0-or-later
// This benchmark links ivLam2 (GPLv3+). fastlambert's core remains MIT licensed.
// Timings are steady-state, single-thread, amortized ns/solve, not call tails.
#ifdef FASTLAMBERT_PREDICTOR_HEADER
#define FL_BENCH_CUSTOM_PREDICTOR 1
#endif
#include <fastlambert/lambert.hpp>
#include "ivlam_reference.hpp"
#include "pykep_kernel.hpp"
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <ctime>
#include <fstream>
#include <functional>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <random>
#include <sstream>
#include <string>
#include <vector>
#ifdef __linux__
#include <sched.h>
#endif

namespace fl=fastlambert;
using Clock=std::chrono::steady_clock;
constexpr unsigned long long seed=0x2c5cf2319d13ULL;
volatile double consumed_checksum=0;

double thread_cpu_ns() {
#ifdef CLOCK_THREAD_CPUTIME_ID
    timespec t{};
    clock_gettime(CLOCK_THREAD_CPUTIME_ID,&t);
    return double(t.tv_sec)*1e9+double(t.tv_nsec);
#else
    return double(std::clock())*(1e9/CLOCKS_PER_SEC);
#endif
}

struct Case {
    fl::Vec3 r1,r2;
    double tof,T;
    bool long_way;
    fl::Geometry g;
};

double uniform(std::mt19937_64& r) {
    // Defined mapping so inputs do not depend on std::uniform_real_distribution.
    return static_cast<double>(r()>>11)*0x1.0p-53;
}
double loguniform(std::mt19937_64& r,double lo,double hi) {
    return std::exp(std::log(lo)+uniform(r)*std::log(hi/lo));
}

std::vector<Case> make_cases(int scenario,std::size_t n) {
    std::mt19937_64 rng(seed+scenario);
    std::vector<Case> out;out.reserve(n);
    constexpr double pi=fl::detail::pi;
    for(std::size_t i=0;i<n;++i) {
        const double rad1=scenario==1 ? .8+.4*uniform(rng) : loguniform(rng,.5,2.);
        const double rad2=scenario==1 ? rad1*(.95+.1*uniform(rng)) : loguniform(rng,.5,2.);
        const double angle=scenario==1 ? .01+.39*uniform(rng) : .015+(pi-.030)*uniform(rng);
        const bool long_way=scenario!=1 && uniform(rng)<.5;
        // Uniform sphere direction and uniform rotation about this direction.
        const double z=2*uniform(rng)-1,az=2*pi*uniform(rng),rot=2*pi*uniform(rng);
        const double xy=std::sqrt((1-z)*(1+z));
        const fl::Vec3 er{xy*std::cos(az),xy*std::sin(az),z};
        fl::Vec3 et=fl::cross(er,std::abs(z)<.9 ? fl::Vec3{0,0,1}:fl::Vec3{1,0,0});
        et=et*(1/fl::norm(et));
        const fl::Vec3 ez=fl::cross(er,et);
        const fl::Vec3 tangent=et*std::cos(rot)+ez*std::sin(rot);
        Case c;
        c.r1=er*rad1;
        c.r2=(er*std::cos(angle)+tangent*std::sin(angle))*rad2;
        c.long_way=long_way;
        c.g=fl::prepare(c.r1,c.r2,1.,long_way);
        const double l=c.g.lambda;
        const double parabolic=(2./3.)*(1-l)*(1+l+l*l);
        double target;
        if(scenario==0) target=loguniform(rng,.03,30.);
        else if(scenario==1) target=parabolic*loguniform(rng,1.05,3.);
        else target=parabolic*loguniform(rng,.002,1e4);
        c.tof=target/c.g.time_scale;
        c.T=c.tof*c.g.time_scale;
        out.push_back(c);
    }
    return out;
}

inline double checksum(const fl::Vec3& a,const fl::Vec3& b) {
    return a.x+.7*a.y+.3*a.z+.11*b.x+.13*b.y+.17*b.z;
}
double run_full(const std::vector<Case>& data) {
    double s=0;
    for(const auto& c:data) {
        const auto v=fl::solve(c.r1,c.r2,c.tof,1.,c.long_way);
        s+=v.status==fl::Status::success ? checksum(v.v1,v.v2) : -1000;
    }
    return s;
}
double run_prepared(const std::vector<Case>& data) {
    double s=0;
    for(const auto& c:data) {
        const auto v=fl::solve(c.g,c.tof);
        s+=v.status==fl::Status::success ? checksum(v.v1,v.v2) : -1000;
    }
    return s;
}
double run_ivlam(const std::vector<Case>& data) {
    double s=0;
    for(const auto& c:data) {
        const double a[3]={c.r1.x,c.r1.y,c.r1.z},b[3]={c.r2.x,c.r2.y,c.r2.z};
        double v1[3],v2[3];
        const int info=ivlam_reference::solve(a,b,c.tof,c.long_way?-1:1,v1,v2);
        s+=info>=0 ? checksum({v1[0],v1[1],v1[2]},{v2[0],v2[1],v2[2]}) : -1000;
    }
    return s;
}
double run_root(const std::vector<Case>& data) {
    double s=0;
    for(const auto& c:data) {
        const auto root=fl::detail::invert(c.g.lambda,c.g.q,c.T);
        s+=root.success ? root.w : -1000;
    }
    return s;
}
double run_pykep(const std::vector<Case>& data) {
    double s=0;
    for(const auto& c:data) {
        const auto root=pykep_reference::solve_root(c.g.lambda,c.T);
        s+=std::isfinite(root.x) ? 1+root.x : -1000;
    }
    return s;
}

#if defined(_MSC_VER)
#define FL_BENCH_NOINLINE __declspec(noinline)
#else
#define FL_BENCH_NOINLINE __attribute__((noinline))
#endif
FL_BENCH_NOINLINE int latency_fastlambert(const Case& c,double* out) {
    const auto r=fl::solve(c.r1,c.r2,c.tof,1.,c.long_way);
    out[0]=r.v1.x;out[1]=r.v1.y;out[2]=r.v1.z;
    out[3]=r.v2.x;out[4]=r.v2.y;out[5]=r.v2.z;
    return r.status==fl::Status::success?0:-1;
}
FL_BENCH_NOINLINE int latency_ivlam(const Case& c,double* out) {
    const double a[3]={c.r1.x,c.r1.y,c.r1.z},b[3]={c.r2.x,c.r2.y,c.r2.z};
    return ivlam_reference::solve(a,b,c.tof,c.long_way?-1:1,out,out+3);
}
struct Latency {std::vector<double> ours,ivlam,empty_timer;};
Latency measure_latency(const std::vector<Case>& data,int scenario) {
    std::mt19937_64 rng(seed+500+scenario);
    Latency l;const std::size_t n=std::min<std::size_t>(8192,data.size());
    l.ours.reserve(n);l.ivlam.reserve(n);l.empty_timer.reserve(n);
    for(std::size_t i=0;i<n;i++) {
        const auto& c=data[rng()%data.size()];double out[6];
        const auto b=Clock::now();
        std::atomic_signal_fence(std::memory_order_seq_cst);
        std::atomic_signal_fence(std::memory_order_seq_cst);
        const auto e=Clock::now();
        l.empty_timer.push_back(std::chrono::duration<double,std::nano>(e-b).count());
        const int first=static_cast<int>(rng()&1);
        for(int j=0;j<2;j++) {
            const int method=(first+j)&1;
            const auto begin=Clock::now();
            std::atomic_signal_fence(std::memory_order_seq_cst);
            const int info=method?latency_ivlam(c,out):latency_fastlambert(c,out);
            std::atomic_signal_fence(std::memory_order_seq_cst);
            const auto end=Clock::now();
            consumed_checksum=info>=0?checksum({out[0],out[1],out[2]},{out[3],out[4],out[5]}):-1000;
            (method?l.ivlam:l.ours).push_back(std::chrono::duration<double,std::nano>(end-begin).count());
        }
    }
    return l;
}

std::string json_string(const std::string& s) {
    std::string r="\"";
    for(unsigned char ch:s) {
        if(ch=='\\'||ch=='\"') {r+='\\';r+=char(ch);}
        else if(ch=='\n') r+="\\n";
        else if(ch=='\r') r+="\\r";
        else if(ch=='\t') r+="\\t";
        else if(ch>=32) r+=char(ch);
    }
    return r+'\"';
}
std::string cpu_model() {
    std::ifstream f("/proc/cpuinfo");std::string line;
    while(std::getline(f,line)) if(line.rfind("model name",0)==0) {
        return line.substr(line.find(':')+2);
    }
    return "unknown";
}
std::string cpu_affinity() {
#ifdef __linux__
    cpu_set_t set;CPU_ZERO(&set);
    if(sched_getaffinity(0,sizeof(set),&set)==0) {
        std::ostringstream o;bool first=true;
        for(int i=0;i<CPU_SETSIZE;i++) if(CPU_ISSET(i,&set)) {
            if(!first)o<<',';o<<i;first=false;
        }
        return o.str();
    }
#endif
    return "unknown";
}
double quantile(std::vector<double> v,double p) {
    if(v.empty())return 0;
    std::sort(v.begin(),v.end());
    const double i=p*(v.size()-1);const std::size_t a=static_cast<std::size_t>(i);
    return v[a]+(i-a)*(v[std::min(a+1,v.size()-1)]-v[a]);
}

struct Validation {
    std::size_t ours_failed=0,ivlam_failed=0,ivlam_warning=0,half_warning=0,compared=0;
    std::size_t predictor=0,fallback=0,pykep_nonfinite=0;
    double relative_tof_max=0,updates_sum=0,pykep_updates_sum=0,root_scaled_error_max=0;
    std::vector<double> relative_velocity_errors;
};
Validation validate(const std::vector<Case>& data) {
    Validation o;
    for(std::size_t i=0;i<data.size();i++) {
        const auto& c=data[i];
        const auto v=fl::solve(c.r1,c.r2,c.tof,1.,c.long_way);
        o.ours_failed+=v.status!=fl::Status::success;
        o.predictor+=v.used_predictor;o.fallback+=v.used_fallback;
        o.updates_sum+=v.iterations;
        if(std::isfinite(v.relative_tof_error))o.relative_tof_max=std::max(o.relative_tof_max,v.relative_tof_error);
        const double a[3]={c.r1.x,c.r1.y,c.r1.z},b[3]={c.r2.x,c.r2.y,c.r2.z};
        double ref1[3],ref2[3];int half=0;
        const int code=ivlam_reference::solve(a,b,c.tof,c.long_way?-1:1,ref1,ref2,&half);
        o.ivlam_failed+=code<0;o.ivlam_warning+=code>0;o.half_warning+=half!=0;
        if(code>=0&&v.status==fl::Status::success) {
            const fl::Vec3 u1{ref1[0],ref1[1],ref1[2]},u2{ref2[0],ref2[1],ref2[2]};
            const double err=std::max(fl::norm(v.v1-u1),fl::norm(v.v2-u2))/std::max(fl::norm(u1),fl::norm(u2));
            if(std::isfinite(err)) {
                o.relative_velocity_errors.push_back(err);o.compared++;
            } else o.ivlam_failed++;
        }
        const auto root=pykep_reference::solve_root(c.g.lambda,c.T);
        o.pykep_updates_sum+=root.iterations;
        if(!std::isfinite(root.x))o.pykep_nonfinite++;
        else if(std::isfinite(v.x))o.root_scaled_error_max=std::max(o.root_scaled_error_max,std::abs(root.x-v.x)/std::max(1.,std::abs(v.x)));
    }
    return o;
}

int main(int argc,char**argv) {
    if(argc<2) {
        std::cerr<<"usage: benchmark COEFFICIENT_FILE [N=131072] [ROUNDS=11] [OUTPUT=results/benchmark.json]\n";
        return 2;
    }
    const std::size_t n=argc>2?std::stoull(argv[2]):131072;
    const int rounds=argc>3?std::stoi(argv[3]):11;
    const char* output=argc>4?argv[4]:"results/benchmark.json";
    if(n<1||rounds<3)return 2;
    if(ivlam_reference::initialize(argv[1])!=0)return 3;
    std::ofstream out(output);if(!out)return 4;
    out<<std::setprecision(17);
    out<<"{\n  \"benchmark_kind\": \"steady-state single-thread amortized nanoseconds per solve\",\n";
    out<<"  \"trial_percentiles_are_not_per_call_latency_percentiles\": true,\n";
#ifdef CLOCK_THREAD_CPUTIME_ID
    out<<"  \"cpu_time_source\": \"CLOCK_THREAD_CPUTIME_ID\",\n";
#else
    out<<"  \"cpu_time_source\": \"std::clock process CPU time fallback\",\n";
#endif
    out<<"  \"cpu_time_interpretation\": \"excludes descheduled time; still affected by frequency, cache and memory behavior; wall time retained separately\",\n";
    out<<"  \"cpu\": "<<json_string(cpu_model())<<",\n  \"cpu_affinity\": "<<json_string(cpu_affinity())<<",\n";
    std::string flags="-std=c++17 -O3 -march=native";
#ifdef FL_BENCH_CUSTOM_PREDICTOR
    flags+=" -DFASTLAMBERT_PREDICTOR_HEADER=\"";
    flags+=FASTLAMBERT_PREDICTOR_HEADER;
    flags+='\"';
#endif
#ifdef FASTLAMBERT_DISABLE_PREDICTOR
    flags+=" -DFASTLAMBERT_DISABLE_PREDICTOR";
    out<<"  \"predictor_compiled\": false,\n";
#else
    out<<"  \"predictor_compiled\": true,\n";
#endif
    out<<"  \"compiler\": "<<json_string(__VERSION__)<<",\n  \"cxx_flags\": "<<json_string(flags)<<",\n";
#ifdef FASTLAMBERT_PREDICTOR_HEADER
    out<<"  \"predictor_header\": "<<json_string(FASTLAMBERT_PREDICTOR_HEADER)<<",\n";
#endif
    out<<"  \"fortran_flags\": \"-O3 -march=native -ffree-line-length-none\",\n";
    out<<"  \"fast_math\": false, \"openmp\": false, \"mu\": 1,\n";
    out<<"  \"seed\": "<<seed<<", \"n_per_distribution\": "<<n<<", \"rounds\": "<<rounds<<",\n";
    out<<"  \"initialization_and_input_generation_timed\": false,\n";
    out<<"  \"order\": \"randomized method order in each trial, two warmup sweeps per method\",\n";
    out<<"  \"primary_comparison\": \"fastlambert_full vs ivLam2_full: both compute both terminal velocities from the same Cartesian inputs\",\n";
    out<<"  \"root_comparison\": \"PyKEP extracted scalar root kernel, NOT its full constructor; common lambda and normalized time inputs\",\n";
    out<<"  \"cached_geometry_is_separate_workload\": true,\n  \"distributions\": [\n";
    const char* names[]={"mixed_zero_rev","short_elliptic","broad_logtime"};
    const char* descriptions[]={
      "radius norms independently log-uniform [0.5,2]; angle uniform [0.015,pi-0.015]; normalized T log-uniform [0.03,30]; 50% long way; random 3D rotations",
      "r1 radius uniform [0.8,1.2], r2/r1 uniform [0.95,1.05]; angle uniform [0.01,0.4]; T/T_parabolic log-uniform [1.05,3]; short way; random 3D rotations",
      "radius norms independently log-uniform [0.5,2]; angle uniform [0.015,pi-0.015]; T/T_parabolic log-uniform [0.002,10000]; 50% long way; random 3D rotations"};
    for(int scenario=0;scenario<3;scenario++) {
        const auto data=make_cases(scenario,n);
        const auto validation=validate(data);
        const std::vector<std::string> method_names={"fastlambert_full","ivLam2_full","fastlambert_prepared_geometry","fastlambert_root","pykep_extracted_root"};
        const std::vector<std::function<double()>> methods={
            [&]{return run_full(data);},[&]{return run_ivlam(data);},[&]{return run_prepared(data);},
            [&]{return run_root(data);},[&]{return run_pykep(data);}};
        std::vector<std::vector<double>> timings(methods.size());
        std::vector<std::vector<double>> cpu_timings(methods.size());
        std::vector<double> checksums(methods.size());
        for(int warm=0;warm<2;warm++)for(const auto& fn:methods)consumed_checksum=fn();
        std::mt19937_64 order_rng(seed+100+scenario);
        std::vector<int> order(methods.size());std::iota(order.begin(),order.end(),0);
        for(int trial=0;trial<rounds;trial++) {
            std::shuffle(order.begin(),order.end(),order_rng);
            for(int j:order) {
                const double cpu_begin=thread_cpu_ns();
                const auto begin=Clock::now();
                const double sum=methods[j]();
                const auto end=Clock::now();
                const double cpu_end=thread_cpu_ns();
                consumed_checksum=sum;checksums[j]=sum;
                timings[j].push_back(std::chrono::duration<double,std::nano>(end-begin).count()/n);
                cpu_timings[j].push_back((cpu_end-cpu_begin)/n);
            }
        }
        const auto latency=measure_latency(data,scenario);
        if(scenario)out<<",\n";
        out<<"    {\"name\": "<<json_string(names[scenario])<<", \"input_distribution\": "<<json_string(descriptions[scenario])<<",\n";
        out<<"     \"validation\": {\"fastlambert_failures\": "<<validation.ours_failed<<", \"ivLam2_failures\": "<<validation.ivlam_failed<<", \"ivLam2_warnings\": "<<validation.ivlam_warning<<", \"ivLam2_halfrev_warnings\": "<<validation.half_warning<<",\n";
        out<<"       \"velocity_pairs_compared\": "<<validation.compared<<", \"relative_velocity_error_p50\": "<<quantile(validation.relative_velocity_errors,.5)<<", \"relative_velocity_error_p99\": "<<quantile(validation.relative_velocity_errors,.99)<<", \"relative_velocity_error_max\": "<<quantile(validation.relative_velocity_errors,1.)<<",\n";
        out<<"       \"relative_velocity_error_definition\": \"max(norm(delta_v1),norm(delta_v2))/max(norm(ref_v1),norm(ref_v2))\",\n";
        out<<"       \"reported_relative_tof_residual_max\": "<<validation.relative_tof_max<<", \"predictor_fraction\": "<<double(validation.predictor)/n<<", \"fallback_fraction\": "<<double(validation.fallback)/n<<", \"mean_fastlambert_updates\": "<<validation.updates_sum/n<<",\n";
        out<<"       \"pykep_root_nonfinite\": "<<validation.pykep_nonfinite<<", \"mean_pykep_updates\": "<<validation.pykep_updates_sum/n<<", \"pykep_vs_fastlambert_scaled_root_error_max\": "<<validation.root_scaled_error_max<<"},\n";
        std::vector<double> paired_wall,paired_cpu;
        for(int trial=0;trial<rounds;trial++) {
            paired_wall.push_back(timings[1][trial]/timings[0][trial]);
            paired_cpu.push_back(cpu_timings[1][trial]/cpu_timings[0][trial]);
        }
        out<<"     \"paired_full_solve_speedup\": {\"definition\": \"ivLam2 time divided by fastlambert time within the same randomized trial\", \"median_wall_ratio\": "<<quantile(paired_wall,.5)<<", \"median_thread_cpu_ratio\": "<<quantile(paired_cpu,.5)<<", \"wall_ratios\": [";
        for(int trial=0;trial<rounds;trial++){if(trial)out<<',';out<<paired_wall[trial];}
        out<<"], \"thread_cpu_ratios\": [";
        for(int trial=0;trial<rounds;trial++){if(trial)out<<',';out<<paired_cpu[trial];}
        out<<"]},\n";
        out<<"     \"timings\": [\n";
        for(std::size_t j=0;j<methods.size();j++) {
            if(j)out<<",\n";
            const double med=quantile(timings[j],.5);
            out<<"       {\"method\": "<<json_string(method_names[j])<<", \"median_ns_per_solve\": "<<med<<", \"p10_trial_ns_per_solve\": "<<quantile(timings[j],.1)<<", \"p90_trial_ns_per_solve\": "<<quantile(timings[j],.9)<<", \"million_solves_per_second\": "<<1000/med<<", \"checksum\": "<<checksums[j]<<", \"trials_ns_per_solve\": [";
            for(std::size_t k=0;k<timings[j].size();k++){if(k)out<<',';out<<timings[j][k];}
            out<<"], \"median_thread_cpu_ns_per_solve\": "<<quantile(cpu_timings[j],.5)<<", \"p10_trial_thread_cpu_ns_per_solve\": "<<quantile(cpu_timings[j],.1)<<", \"p90_trial_thread_cpu_ns_per_solve\": "<<quantile(cpu_timings[j],.9)<<", \"trials_thread_cpu_ns_per_solve\": [";
            for(std::size_t k=0;k<cpu_timings[j].size();k++){if(k)out<<',';out<<cpu_timings[j][k];}
            out<<"]}";
        }
        out<<"\n     ],\n     \"single_call_latency\": {\"samples_per_method\": "<<latency.ours.size()<<",\n";
        out<<"       \"measurement\": \"raw steady_clock timings around a noinline full-solve wrapper, compiler fences, random inputs and randomized paired method order; timer and wrapper costs included; OS interruptions affect tails\",\n";
        out<<"       \"overhead_subtracted\": false, \"methods\": [\n";
        const std::vector<std::pair<std::string,const std::vector<double>*>> latency_sets={
            {"fastlambert_full",&latency.ours},{"ivLam2_full",&latency.ivlam},{"empty_timer",&latency.empty_timer}};
        for(std::size_t j=0;j<latency_sets.size();j++) {
            if(j)out<<",\n";
            const auto& a=*latency_sets[j].second;
            out<<"         {\"method\": "<<json_string(latency_sets[j].first)<<", \"median_ns\": "<<quantile(a,.5)<<", \"p95_ns\": "<<quantile(a,.95)<<", \"p99_ns\": "<<quantile(a,.99)<<", \"min_ns\": "<<quantile(a,0)<<", \"max_ns\": "<<quantile(a,1)<<"}";
        }
        out<<"\n       ]}}";
        std::cerr<<names[scenario]<<": fastlambert "<<quantile(timings[0],.5)<<" ns, ivLam2 "<<quantile(timings[1],.5)<<" ns; failures "<<validation.ours_failed<<'/'<<validation.ivlam_failed<<"\n";
    }
    out<<"\n  ]\n}\n";
    return 0;
}
