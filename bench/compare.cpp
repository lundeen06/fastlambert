// SPDX-License-Identifier: GPL-3.0-or-later (benchmark links GPL ivLam2)
#include "common.hpp"
#include "fastlambert_v2/batch.hpp"
std::vector<Case> make_holdout_cases(int scenario,std::size_t n,unsigned long long holdout_seed) {
    std::mt19937_64 rng(holdout_seed+scenario);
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


struct IO {
 std::vector<double>a,b,t,v1,v2,err;std::vector<int>lw,status,direction,halfrev;
 IO(const std::vector<Case>&cases){auto n=cases.size();a.resize(3*n);b.resize(3*n);t.resize(n);lw.resize(n);v1.resize(3*n);v2.resize(3*n);err.resize(n);status.resize(n);direction.resize(n);halfrev.resize(n);
 for(size_t i=0;i<n;i++){auto&c=cases[i];a[3*i]=c.r1.x;a[3*i+1]=c.r1.y;a[3*i+2]=c.r1.z;b[3*i]=c.r2.x;b[3*i+1]=c.r2.y;b[3*i+2]=c.r2.z;t[i]=c.tof;lw[i]=c.long_way;direction[i]=c.long_way?-1:1;}}
};
__attribute__((noinline)) void run(int m,IO&x){
 auto n=x.t.size();
 if(m==6){ivlam_reference::batch(int(n),x.a.data(),x.b.data(),x.t.data(),x.direction.data(),x.v1.data(),x.v2.data(),x.status.data(),x.halfrev.data());for(auto&c:x.status)c=c<0;return;}
 if(m==2){fastlambert_v2::simd::solve_batch(n,x.a.data(),x.b.data(),x.t.data(),1.,x.lw.data(),x.v1.data(),x.v2.data(),x.status.data(),x.err.data());return;}
 for(size_t i=0;i<n;i++){
  const double*a=x.a.data()+3*i,*b=x.b.data()+3*i;double*out1=x.v1.data()+3*i,*out2=x.v2.data()+3*i;
  if(m==0){auto r=fastlambert::solve({a[0],a[1],a[2]},{b[0],b[1],b[2]},x.t[i],1.,x.lw[i]);
   out1[0]=r.v1.x;out1[1]=r.v1.y;out1[2]=r.v1.z;out2[0]=r.v2.x;out2[1]=r.v2.y;out2[2]=r.v2.z;x.status[i]=int(r.status);x.err[i]=r.relative_tof_error;}
  if(m==1){auto r=fastlambert_v2::solve({a[0],a[1],a[2]},{b[0],b[1],b[2]},x.t[i],1.,x.lw[i]);
   out1[0]=r.v1.x;out1[1]=r.v1.y;out1[2]=r.v1.z;out2[0]=r.v2.x;out2[1]=r.v2.y;out2[2]=r.v2.z;x.status[i]=int(r.status);x.err[i]=r.relative_tof_error;}
  if(m==3){int code=ivlam_reference::solve(a,b,x.t[i],x.lw[i]?-1:1,out1,out2);x.status[i]=code<0;}
  if(m==4){x.status[i]=fat_reference::gooding_fixed(a,b,x.t[i],x.lw[i],out1,out2)!=0;}
  if(m==5){Case c;c.r1={a[0],a[1],a[2]};c.r2={b[0],b[1],b[2]};c.tof=x.t[i];c.long_way=x.lw[i];double out[6];x.status[i]=full_izzo_adapter(c,out)<0;std::copy(out,out+3,out1);std::copy(out+3,out+6,out2);}
 }
}
int main(int argc,char**argv){
 if(argc<3)return 2;
 const char*names[]={"v1_scalar","v2_scalar","v2_avx512_batch","ivLam2","Gooding_fixed","PyKEP_assembled","ivLam2_native_batch"};
 if(ivlam_reference::initialize(argv[1]))return 3;
 size_t n=argc>3?std::stoull(argv[3]):131072;int rounds=argc>4?std::stoi(argv[4]):15;
 unsigned long long holdout_seed=argc>5?std::stoull(argv[5]):202611011337ULL;
 if(!n||rounds<3)return 2;
 std::ofstream o(argv[2]);o<<std::setprecision(17)<<"{\"cpu\":"<<json_string(cpu_model())<<",\"compiler\":"<<json_string(__VERSION__)<<",\"n\":"<<n<<",\"rounds\":"<<rounds<<",\"seed\":"<<holdout_seed<<",\"fast_math\":false,\"openmp\":false,\"flags\":\"-O3 -march=native -std=c++17\",\"distributions\":[";
 for(int scenario=0;scenario<3;scenario++){
  auto cases=make_holdout_cases(scenario,n,holdout_seed);IO x(cases);run(3,x);auto ref1=x.v1,ref2=x.v2;
  std::vector<double>errs[7],time[7],cputime[7],residuals[7];size_t fails[7]{};
  for(int m=0;m<7;m++){
   run(m,x);for(size_t i=0;i<n;i++){
    if(x.status[i]||!std::isfinite(x.v1[3*i])||!std::isfinite(x.v1[3*i+1])||!std::isfinite(x.v1[3*i+2])||!std::isfinite(x.v2[3*i])||!std::isfinite(x.v2[3*i+1])||!std::isfinite(x.v2[3*i+2])){fails[m]++;continue;}double a2=0,b2=0,na=0,nb=0;for(int k=0;k<3;k++){auto j=3*i+k;a2+=std::pow(x.v1[j]-ref1[j],2);b2+=std::pow(x.v2[j]-ref2[j],2);na+=ref1[j]*ref1[j];nb+=ref2[j]*ref2[j];}
    errs[m].push_back(std::sqrt(std::max(a2,b2)/std::max(na,nb)));if(m<3)residuals[m].push_back(x.err[i]);
   }
  }
  auto counters=fastlambert_v2::simd::solve_batch(n,x.a.data(),x.b.data(),x.t.data(),1.,x.lw.data(),x.v1.data(),x.v2.data(),x.status.data(),x.err.data());
  for(int warm=0;warm<2;warm++)for(int m=0;m<7;m++)run(m,x);
  std::vector<int>order{0,1,2,3,4,5,6};std::mt19937_64 rng(82829+scenario);
  for(int j=0;j<rounds;j++){
   std::shuffle(order.begin(),order.end(),rng);
   for(int m:order){double cb=thread_cpu_ns();auto tb=Clock::now();run(m,x);auto te=Clock::now();double ce=thread_cpu_ns();
    time[m].push_back(std::chrono::duration<double,std::nano>(te-tb).count()/n);cputime[m].push_back((ce-cb)/n);
    double sum=0;for(double v:x.v1)sum+=v;consumed_checksum=sum;
   }
  }
  if(scenario)o<<',';o<<"{\"scenario\":"<<scenario<<",\"simd_successes\":"<<counters.vector_successes<<",\"scalar_fallbacks\":"<<counters.scalar_fallbacks<<",\"direct_expert\":"<<counters.direct_expert<<",\"methods\":[";
  for(int m=0;m<7;m++){if(m)o<<',';o<<"{\"name\":"<<json_string(names[m])<<",\"failures\":"<<fails[m]<<",\"time_ns\":";write_stats(o,time[m],true);o<<",\"thread_cpu_ns\":";write_stats(o,cputime[m],true);o<<",\"relative_velocity_vs_ivLam2\":";write_stats(o,errs[m]);if(m<3){o<<",\"tof_residual\":";write_stats(o,residuals[m]);}o<<'}';}
  o<<"]}";o.flush();std::cerr<<scenario<<" fallback="<<counters.scalar_fallbacks<<'/'<<n;
  for(int m=0;m<7;m++)std::cerr<<" | "<<names[m]<<' '<<quantile(time[m],.5)<<" ns fail="<<fails[m]<<" err="<<quantile(errs[m],1);std::cerr<<'\n';
 }
 o<<"]}\n";
}
