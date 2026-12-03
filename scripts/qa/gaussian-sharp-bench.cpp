// Shared fixture and error checks for both native codec candidates.
#ifdef QUALIFY_SPZ
#include "load-spz.h"
#else
#include "LGSCEncoder.h"
#include "LGSCDecoder.h"
#endif
#include <chrono>
#include <cmath>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <vector>
#include <array>
#include <algorithm>
#include <sys/resource.h>
using Clock=std::chrono::steady_clock;
int main(int argc,char**argv) {
 if(argc!=3)return 2;
 const int level=std::stoi(argv[2]), n=100000;
 std::ifstream in(argv[1],std::ios::binary); std::string line;
 while(std::getline(in,line)&&line!="end_header"){}
 std::vector<float> p(n*3),q(n*4),s(n*3),o(n),c(n*3),h;
 for(int i=0;i<n;i++){
  std::array<float,14> a; if(!in.read((char*)a.data(),sizeof(a)))throw std::runtime_error("truncated fixture");
  std::copy_n(a.begin(),3,p.begin()+i*3);std::copy_n(a.begin()+3,3,c.begin()+i*3);o[i]=a[6];
  std::copy_n(a.begin()+7,3,s.begin()+i*3);std::copy_n(a.begin()+10,4,q.begin()+i*4);
 }
#ifdef QUALIFY_SPZ
 if(level!=3&&level!=4)throw std::runtime_error("unsupported SPZ version");
 spz::GaussianCloud input;
 input.numPoints=n; input.shDegree=0; input.positions=p; input.scales=s;
 input.colors=c; input.alphas=o; input.rotations.resize(n*4);
 for(int i=0;i<n;i++)for(int k=0;k<4;k++)input.rotations[i*4+k]=q[i*4+(k+1)%4];
 spz::PackOptions pack; pack.version=level; pack.from=spz::CoordinateSystem::RDF;
 spz::UnpackOptions unpack; unpack.to=spz::CoordinateSystem::RDF;
 std::vector<uint8_t> compressed;
 auto t=Clock::now(); if(!spz::saveSpz(input,pack,&compressed))throw std::runtime_error("encode");
 auto u=Clock::now(); auto output=spz::loadSpz(compressed,unpack);auto v=Clock::now();
 int m=output.numPoints;
 auto& pp=output.positions;auto& ss=output.scales;auto& oo=output.alphas;auto& cc=output.colors;
 auto& qq=output.rotations;
 if(m!=n||qq.size()!=q.size()||output.shDegree!=0||!output.sh.empty())throw std::runtime_error("SPZ shape mismatch");
 for(int i=0;i<m;i++)std::rotate(qq.begin()+i*4,qq.begin()+i*4+3,qq.begin()+i*4+4);
 const char* codec="spz_version";
#else
 if(level<0||level>2)throw std::runtime_error("unsupported L-GSC level");
 std::vector<char> compressed;
 auto t=Clock::now(); compressFrame(n,p,q,s,o,c,h,0,level,compressed);
 auto u=Clock::now();
 int m=0;std::vector<float> pp,qq,ss,oo,cc,hh;
 decompressFrame(compressed,m,pp,qq,ss,oo,cc,hh);auto v=Clock::now();
 const char* codec="lgsc_level";
#endif
 if(m!=n||pp.size()!=p.size()||qq.size()!=q.size()||ss.size()!=s.size()||oo.size()!=o.size()||cc.size()!=c.size())throw std::runtime_error("shape mismatch");
 double ep=0,es=0,eo=0,ec=0,er=0;std::vector<bool> seen(n);
 for(int i=0;i<m;i++){
  if(!std::isfinite(pp[i*3])||!std::isfinite(pp[i*3+1])||
     std::abs(pp[i*3])>3||std::abs(pp[i*3+1])>2)throw std::runtime_error("invalid center");
  int x=std::lround(pp[i*3]*100)+200,y=std::lround(pp[i*3+1]*100)+125;
  if(x<0||x>=400||y<0||y>=250||seen[y*400+x])throw std::runtime_error("position match");
  int j=y*400+x;seen[j]=true;
  double dot=0, norm=0;
  for(int k=0;k<3;k++){
   if(!std::isfinite(pp[i*3+k])||!std::isfinite(ss[i*3+k])||!std::isfinite(cc[i*3+k]))throw std::runtime_error("nonfinite");
   ep=std::max(ep,std::abs(double(pp[i*3+k]-p[j*3+k])));
   es=std::max(es,std::abs(std::exp(double(ss[i*3+k]-s[j*3+k]))-1));
   ec=std::max(ec,std::abs(double(cc[i*3+k]-c[j*3+k]))*.28209479177);
  }
  if(!std::isfinite(oo[i]))throw std::runtime_error("nonfinite opacity");
  eo=std::max(eo,std::abs(1/(1+std::exp(-double(oo[i])))-1/(1+std::exp(-double(o[j])))));
  for(int k=0;k<4;k++){dot+=double(qq[i*4+k])*q[j*4+k];norm+=double(qq[i*4+k])*qq[i*4+k];}
  if(!std::isfinite(norm)||!std::isfinite(dot)||norm<.5)throw std::runtime_error("quaternion");
  er=std::max(er,2*std::acos(std::min(1.,std::abs(dot)/std::sqrt(norm)))*180/3.141592653589793);
 }
 if(ep>.005||es>.1||eo>.05||ec>.05||er>10)throw std::runtime_error("error budget");
 rusage r{};getrusage(RUSAGE_SELF,&r);
 std::cout<<"RESULT "<<codec<<"="<<level<<" count="<<m<<" bytes="<<compressed.size()<<" encode_ms="<<std::chrono::duration<double,std::milli>(u-t).count()<<" decode_ms="<<std::chrono::duration<double,std::milli>(v-u).count()<<" peak_kib="<<r.ru_maxrss<<" max_position_error="<<ep<<" max_relative_scale_error="<<es<<" max_opacity_error="<<eo<<" max_srgb_error="<<ec<<" max_rotation_degrees="<<er<<"\n";
}
