// Thin C ABI around Cem Yuksel's MIT cyCodeBase WeightedSampleElimination.
// The upstream algorithm is unmodified; 3D coordinates, 2D surface domain.
#include "cyVector.h"
#include "cySampleElim.h"
#include <vector>
#include <cmath>
#include <exception>
extern "C" int wse_surface(const double* xyz,int n,int m,double area,double* output,double* dmax) {
    if (!xyz || !output || !dmax || n<=m || m<=0 || !std::isfinite(area) || area<=0) return -1;
    try {
        std::vector<cy::Vec3d> input(n),out(m);
        for(int i=0;i<n;++i) for(int j=0;j<3;++j) {
            double v=xyz[3*i+j];if(!std::isfinite(v)) return -2; input[i][j]=v;
        }
        cy::WeightedSampleElimination<cy::Vec3d,double,3,int> wse;
        *dmax=2*wse.GetMaxPoissonDiskRadius(2,m,area);
        wse.Eliminate(input.data(),n,out.data(),m,false,*dmax,2);
        for(int i=0;i<m;++i) for(int j=0;j<3;++j) output[3*i+j]=out[i][j];
        return 0;
    } catch(const std::exception&) {return -3;} catch(...) {return -4;}
}

