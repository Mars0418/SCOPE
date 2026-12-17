// Variable-radius extension through the upstream cyCodeBase weight callback.
// Original 3D coordinates remain unchanged; density is an engineering prior.
#include "cyVector.h"
#include "cySampleElim.h"
#include <vector>
#include <cmath>
#include <algorithm>
struct Sample : public cy::Vec3d {
    double radius=1; int index=-1;
    Sample() : cy::Vec3d(0.0) {}
    Sample(double v) : cy::Vec3d(v) {}
    Sample(const cy::Vec3d &v) : cy::Vec3d(v) {}
};
extern "C" int angular_wse(const double* xyz,const double* rho,int n,int m,
                           double weighted_area,int* ids,double* max_radius) {
    if(n<=m || m<=0 || weighted_area<=0 || !std::isfinite(weighted_area)) return -1;
    try {
        cy::WeightedSampleElimination<Sample,double,3,int> wse;
        double base=2*wse.GetMaxPoissonDiskRadius(2,m,weighted_area);
        std::vector<Sample> in(n),out(m);double maximum=0;
        for(int i=0;i<n;++i) {
            if(!std::isfinite(rho[i]) || rho[i]<=0) return -2;
            for(int j=0;j<3;++j){in[i][j]=xyz[3*i+j];if(!std::isfinite(in[i][j]))return -3;}
            in[i].radius=base/std::sqrt(rho[i]);in[i].index=i;
            maximum=std::max(maximum,in[i].radius);
        }
        double limit=.65*(1-std::pow(double(m)/n,1.5));
        wse.Eliminate(in.data(),n,out.data(),m,false,maximum,2,
            [limit](const Sample &a,const Sample &b,double d2,double) {
                double radius=.5*(a.radius+b.radius);
                double t=std::max(std::sqrt(d2)/radius,limit);
                return t>=1 ? 0. : std::pow(1-t,8.);
            });
        for(int i=0;i<m;++i)ids[i]=out[i].index;
        *max_radius=maximum;return 0;
    }catch(...){return -4;}
}
