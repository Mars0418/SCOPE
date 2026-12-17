#include <cstdint>
#include <limits>
extern "C" void zmin(const int64_t* indices,const float* z,int64_t n,float* dst,int64_t size) {
    for(int64_t i=0;i<size;i++) dst[i]=std::numeric_limits<float>::infinity();
    for(int64_t i=0;i<n;i++) {
        const int64_t p=indices[i];
        if(p>=0 && p<size && z[i]<dst[p]) dst[p]=z[i];
    }
}
