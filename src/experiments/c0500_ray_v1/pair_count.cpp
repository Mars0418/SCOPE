#include <cstdint>
extern "C" void count_pairs(const int64_t* p,int64_t n,const double* t,double margin,int64_t rank,int64_t* count){
 for(int64_t i=0;i<n;++i){auto a=p[2*i],b=p[2*i+1];
  if(count[a]<rank && t[a]>t[b]+margin) ++count[a];
  if(count[b]<rank && t[b]>t[a]+margin) ++count[b];
 }
}
