#include <fastlambert_v2/batch.hpp>
#include <vector>
#include <iostream>
#include <limits>
#include <cmath>
int main(){
 size_t checks=0,failures=0;
 auto check=[&](bool v){++checks;if(!v)++failures;};
 for(size_t n: {size_t(0),size_t(1),size_t(7),size_t(8),size_t(9),size_t(31),size_t(32),size_t(1025)}){
  std::vector<double>a(3*n),b(3*n),t(n),v1(3*n),v2(3*n),res(n);std::vector<int>lw(n),status(n);
  for(size_t i=0;i<n;++i){double q=.001+6.25*(i+.5)/(n+1);a[3*i]=1;b[3*i]=std::cos(q);b[3*i+1]=std::sin(q);t[i]=q;lw[i]=q>3.141592653589793;}
  auto c=fastlambert_v2::simd::solve_batch(n,a.data(),b.data(),t.data(),1,lw.data(),v1.data(),v2.data(),status.data(),res.data());
  check(c.failures==0);check(c.scalar_fallbacks+c.vector_successes==n);
  for(size_t i=0;i<n;++i){check(status[i]==0);check(std::abs(v1[3*i])<1e-12);check(std::abs(v1[3*i+1]-1)<1e-12);check(res[i]<8.1e-15);}
  if(n){t[0]=-1;lw[n-1]=3;c=fastlambert_v2::simd::solve_batch(n,a.data(),b.data(),t.data(),1,lw.data(),v1.data(),v2.data(),status.data(),res.data());check(c.failures==(n==1?1:2));check(std::isnan(v1[0]));check(status[n-1]!=0);}
 }
 std::cout<<"batch checks="<<checks<<" failures="<<failures<<'\n';return failures?1:0;
}
