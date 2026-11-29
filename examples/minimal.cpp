#include <fastlambert_v2/lambert.hpp>
#include <iostream>
int main(){
 const auto s=fastlambert_v2::solve({5000,10000,2100},{-14600,2500,7000},3600,398600.4418);
 if(s.status!=fastlambert_v2::Status::success){std::cerr<<fastlambert_v2::status_message(s.status)<<'\n';return 1;}
 std::cout.precision(16);
 std::cout<<"v1 [km/s]: "<<s.v1.x<<' '<<s.v1.y<<' '<<s.v1.z<<'\n';
 std::cout<<"v2 [km/s]: "<<s.v2.x<<' '<<s.v2.y<<' '<<s.v2.z<<'\n';
}
