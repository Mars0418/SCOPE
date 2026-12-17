// Exact continuous depth triangles, accelerated nearest intersections for nine rays.
// No surface interpolation across invalid pixels; no learned geometry or gaze GT.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>

struct V { double x,y,z; };
static V sub(V a,V b){return {a.x-b.x,a.y-b.y,a.z-b.z};}
static V cross(V a,V b){return {a.y*b.z-a.z*b.y,a.z*b.x-a.x*b.z,a.x*b.y-a.y*b.x};}
static double dot(V a,V b){return a.x*b.x+a.y*b.y+a.z*b.z;}
static V at(const float* p,int i){return {p[3*i],p[3*i+1],p[3*i+2]};}

extern "C" int64_t intersect_depth_mesh(const float* p,const uint8_t* valid,
    int height,int width,const double* origin,const double* directions,int nrays,
    double maxedge,double near_t,double far_t,double* distances) {
    V o{origin[0],origin[1],origin[2]};
    for(int r=0;r<nrays;r++)distances[r]=std::numeric_limits<double>::infinity();
    int64_t nfaces=0;
    auto triangle=[&](int ia,int ib,int ic){
        if(!valid[ia]||!valid[ib]||!valid[ic])return;
        V a=at(p,ia),b=at(p,ib),c=at(p,ic);
        V e1=sub(b,a),e2=sub(c,a),e3=sub(c,b);
        // Historical geometry computed these norms in float32.
        auto edge_ok=[&](V e){float x=e.x,y=e.y,z=e.z;return std::sqrt(x*x+y*y+z*z)<=float(maxedge);};
        if(!edge_ok(e1)||!edge_ok(e2)||!edge_ok(e3))return;
        nfaces++;
        double lo[3]={std::min({a.x,b.x,c.x})-1e-6,std::min({a.y,b.y,c.y})-1e-6,std::min({a.z,b.z,c.z})-1e-6};
        double hi[3]={std::max({a.x,b.x,c.x})+1e-6,std::max({a.y,b.y,c.y})+1e-6,std::max({a.z,b.z,c.z})+1e-6};
        V s=sub(o,a),q=cross(s,e1);
        for(int r=0;r<nrays;r++){
            const double* dr=directions+3*r;
            double t0=near_t,t1=std::min(far_t,distances[r]);bool possible=true;
            for(int j=0;j<3;j++){
                if(std::abs(dr[j])<1e-15){if(origin[j]<lo[j]||origin[j]>hi[j]){possible=false;break;}}
                else {
                    double u=(lo[j]-origin[j])/dr[j],v=(hi[j]-origin[j])/dr[j];
                    if(u>v)std::swap(u,v);t0=std::max(t0,u);t1=std::min(t1,v);
                    if(t0>t1){possible=false;break;}
                }
            }
            if(!possible)continue;
            V d{dr[0],dr[1],dr[2]},h=cross(d,e2);double det=dot(e1,h);
            if(std::abs(det)<=1e-10)continue;
            double f=1./det,u=f*dot(s,h),v=f*dot(q,d),t=f*dot(q,e2);
            if(u>=-1e-7&&v>=-1e-7&&u+v<=1.+1e-7&&t>=near_t&&t<=far_t)
                distances[r]=std::min(distances[r],t);
        }
    };
    for(int y=0;y<height-1;y++)for(int x=0;x<width-1;x++){
        int i=y*width+x;triangle(i,i+1,i+width);triangle(i+1,i+width+1,i+width);
    }
    return nfaces;
}
