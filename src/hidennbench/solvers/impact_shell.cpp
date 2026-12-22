// Experimental rotation-free C-HiDeNN shell. Units kg, mm, ms, kN, GPa.
// Surface gradients come from shell_patch.py. Bending uses discrete dihedrals.
// Membrane and bending plasticity are uncoupled approximations.
#include <algorithm>
#include <cmath>
#include <vector>
#include <map>
#include <utility>
#include <stdexcept>
using namespace std;
struct V {
    double x=0,y=0,z=0;
    V operator+(V a) const{return {x+a.x,y+a.y,z+a.z};}
    V operator-(V a) const{return {x-a.x,y-a.y,z-a.z};}
    V operator*(double c) const{return {x*c,y*c,z*c};}
    void operator+=(V a){*this=*this+a;}
    void operator-=(V a){*this=*this-a;}
};
inline double dot(V a,V b){return a.x*b.x+a.y*b.y+a.z*b.z;}
inline V cross(V a,V b){return {a.y*b.z-a.z*b.y,a.z*b.x-a.x*b.z,a.x*b.y-a.y*b.x};}
inline double len(V x){return sqrt(dot(x,x));}
#ifdef HIDENN_OBJECTIVE_HOURGLASS
#include "objective_hourglass.hpp"
#endif
struct State {double px=0,py=0,pg=0,ep=0;};
struct Flow {
    double rho,E,nu,K,G;
    const double *eps,*ys;
    Flow(const double *m):rho(m[0]),E(m[1]),nu(m[2]),K(E/(1-nu*nu)),G(E/(2*(1+nu))),eps(m+3),ys(m+11){}
    double yield(double e,double &H) const {
        int i=0; while(i<6 && e>eps[i+1]) i++;
        H=(ys[i+1]-ys[i])/(eps[i+1]-eps[i]);
        return ys[i]+(e-eps[i])*H;
    }
    // Plane-stress associated von Mises flow. Correct along the updated normal.
    V update(State &s,double x,double y,double g,double &diss,double &elastic) const {
        x-=s.px; y-=s.py; g-=s.pg;
        for(int i=0;i<24;i++){
            double a=K*(x+nu*y),b=K*(y+nu*x),c=G*g;
            double H,Y=yield(s.ep,H),q2=a*a+b*b-a*b+3*c*c;
            if(q2<=Y*Y*1.0000001){
                elastic=.5*(a*x+b*y+c*g);
                return {a,b,c};
            }
            double q=sqrt(q2),nx=(a-.5*b)/q,ny=(b-.5*a)/q,ng=3*c/q;
            double dp=(q-Y)/(H+K*(nx*nx+ny*ny+2*nu*nx*ny)+G*ng*ng);
            s.ep+=dp; diss+=dp*(Y+.5*H*dp);
            s.px+=nx*dp;s.py+=ny*dp;s.pg+=ng*dp;
            x-=nx*dp;y-=ny*dp;g-=ng*dp;
        }
        throw runtime_error("return mapping");
    }
};
#ifdef HIDENN_LAYER_SECTION
#include "section_five.hpp"
#endif
struct Hinge {
    int i,j,a,b,c,d;
    double ref=0,k=0,scale=0,limit=0,plastic=0,ep=0;
    V refnormal;
#ifdef HIDENN_LAYER_SECTION
    FivePointBending layer;
#endif
};
struct Shape {
    int n,m;
    const V *X;
    const int *Q,*ptr,*idx,*fixed;
    const double *grad,*area,*th;
    Flow mat;
    vector<double> mass,gauge;
    vector<State> state;
    vector<Hinge> hinges;
#ifdef HIDENN_OBJECTIVE_HOURGLASS
    vector<HourglassMode> warp;
#else
    vector<V> warp;
#endif
    vector<int> active;
    double dissip=0,elastic=0,peak_ep=0;
    Shape(int n_,int m_,const V* x_,const int* q,const int* p,const int* id,const int* bc,
          const double* g,const double* A,const double* h,const double* material):
        n(n_),m(m_),X(x_),Q(q),ptr(p),idx(id),fixed(bc),grad(g),area(A),th(h),mat(material),
        mass(n),gauge(n),state(m),warp(m) {
        map<pair<int,int>,Hinge> edges;
        for(int e=0;e<m;e++){
            const int *v=Q+4*e;
#ifdef HIDENN_OBJECTIVE_HOURGLASS
            warp[e].prepare(X,v);
#else
            warp[e]=X[v[0]]-X[v[1]]+X[v[2]]-X[v[3]];
#endif
#ifdef HIDENN_TRIANGLE_INERTIA
            // In a three-node cell the empty fourth slot is not a physical
            // vertex. Split inertia by interior angle / pi, invariant to
            // relabelling (OpenCourant Starter, C3INMAS). The opposite
            // point of each edge is the third vertex, never a padding slot.
            const int corners=(v[2]==v[3]?3:4);
            for(int l=0;l<corners;l++){
                int i=v[l],j=v[(l+1)%corners],a=v[(l+2)%corners];
                int b=corners==3?a:v[(l+3)%corners];
                double fraction=.25;
                if(corners==3){
                    V s=X[j]-X[i],r=X[a]-X[i];
                    fraction=atan2(len(cross(s,r)),dot(s,r))/M_PI;
                    if(!(fraction>0 && fraction<1))throw runtime_error("triangle angle");
                }
                mass[i]+=fraction*mat.rho*area[e]*h[e];
                gauge[i]=h[e];
#else
            for(int l=0;l<4;l++){
                int i=v[l],j=v[(l+1)%4],a=v[(l+2)%4],b=v[(l+3)%4];
                mass[i]+=.25*mat.rho*area[e]*h[e];gauge[i]=h[e];
                // A triangle repeats its last corner in the four-slot shell format.
                // Keep its lumped mass, but never pair or clamp a padding edge.
                if (i == j) continue;
#endif
                auto key=minmax(i,j);
                auto it=edges.find(key);
                if(it==edges.end()) edges.emplace(key,Hinge{i,j,a,b,-1,-1,0,0,0,0,0,0,{}});
                else {
                    Hinge u=it->second;
                    u.c=a;u.d=b;
                    hinges.push_back(u);
                    edges.erase(it);
                }
            }
        }
        for(auto &kv:edges){
            auto u=kv.second;
            if(fixed[u.i] && fixed[u.j]) hinges.push_back(u);
        }
        for(int i=0;i<n;i++) if(mass[i]>0)active.push_back(i);
        for(auto &u:hinges){
            V e=X[u.j]-X[u.i],a=(X[u.a]+X[u.b])*.5-X[u.i];
            double L=len(e),height=len(cross(e,a))/L;
            e=e*(1/L);
            V na=cross(e,a)*(1/height),nb=na;
            u.refnormal=na;
            if(u.c>=0){
                V b=(X[u.c]+X[u.d])*.5-X[u.i];
                nb=cross(b,e);
                double hb=len(nb);
                nb=nb*(1/hb);
                height=.5*(height+hb);
            } else height*=.5;
            u.ref=atan2(dot(e,cross(na,nb)),dot(na,nb));
            double t=gauge[u.i];
            u.k=mat.K*t*t*t/12*L/height;
            u.limit=L*t*t/4;
            u.scale=.5*t/height;
        }
    }
    void forces(const V *x,const V *v,V *f,double dt){
        elastic=0;
        for(int e=0;e<m;e++){
            V A,B;
            for(int j=ptr[e];j<ptr[e+1];j++){
                V p=x[idx[j]];
                A+=p*grad[2*j];B+=p*grad[2*j+1];
            }
            double de=0,en=0,vol=area[e]*th[e];
            auto &s=state[e];
            V sig=mat.update(s,.5*(dot(A,A)-1),.5*(dot(B,B)-1),dot(A,B),de,en);
            dissip+=de*vol; elastic+=en*vol;peak_ep=max(peak_ep,s.ep);
            V p=(A*sig.x+B*sig.z)*vol,r=(B*sig.y+A*sig.z)*vol;
            for(int j=ptr[e];j<ptr[e+1];j++)
                f[idx[j]]-=p*grad[2*j]+r*grad[2*j+1];
            const int *u=Q+4*e;
#ifdef HIDENN_OBJECTIVE_HOURGLASS
            double kh=.006*mat.G*th[e],cv=.025*sqrt(kh*mat.rho*vol);
            warp[e].apply(u,x,v,f,kh,cv,dt,elastic,dissip);
#else
            // Small reduced-integration stabilization, zero for affine flat fields.
            V h=x[u[0]]-x[u[1]]+x[u[2]]-x[u[3]]-warp[e];
            V dh=v[u[0]]-v[u[1]]+v[u[2]]-v[u[3]];
            double kh=.006*mat.G*th[e],cv=.025*sqrt(kh*mat.rho*vol);
            V hg=h*kh+dh*cv;
            elastic+=.5*kh*dot(h,h);dissip+=dt*cv*dot(dh,dh);
            f[u[0]]-=hg;f[u[1]]+=hg;f[u[2]]-=hg;f[u[3]]+=hg;
#endif
        }
        for(auto &u:hinges){
            V e=x[u.j]-x[u.i];
            double il=1/len(e);
            e=e*il;
            V a=(x[u.a]+x[u.b])*.5-x[u.i],na=cross(e,a);
            double ia=1/len(na);
            na=na*ia;
            V b,nb=u.refnormal;
            double ib=0;
            if(u.c>=0){
                b=(x[u.c]+x[u.d])*.5-x[u.i];
                nb=cross(b,e);ib=1/len(nb);nb=nb*ib;
            }
            double angle=atan2(dot(e,cross(na,nb)),dot(na,nb))-u.ref-u.plastic;
            if(angle>M_PI)angle-=2*M_PI;
            if(angle< -M_PI)angle+=2*M_PI;
#ifdef HIDENN_LAYER_SECTION
            double moment=u.layer.moment(mat,angle,u.k,u.scale,u.limit,elastic,dissip);
#else
            double moment=u.k*angle,H,My=mat.yield(u.ep,H)*u.limit;
            if(abs(moment)>My){
                double dp=(abs(moment)-My)/(u.k+H*u.limit*u.scale);
                u.ep+=dp*u.scale;
                u.plastic+=copysign(dp,moment);
                moment-=copysign(dp*u.k,moment);
                dissip+=dp*(My+.5*H*u.limit*dp*u.scale);
            }
            elastic+=.5*moment*moment/u.k;
#endif
            V fa=na*(moment*ia),fb=nb*(moment*ib);
            V fj=fa*(dot(e,a)*il)+fb*(dot(e,b)*il);
            f[u.i]+=fj-fa-fb;f[u.j]-=fj;
            f[u.a]+=fa*.5;f[u.b]+=fa*.5;
            if(u.c>=0){f[u.c]+=fb*.5;f[u.d]+=fb*.5;}
        }
    }
};
struct Tool {
    double type,cx,cy,cz,radius,half_t,friction,moving;
};
inline V contact(V n,V dv,double penetration,double k,double m,double friction){
    double vn=dot(dv,n);
    V vt=dv-n*vn;
    double pressure=max(0.,k*penetration-.25*sqrt(k*m)*vn);
    return (n-vt*(friction/sqrt(.0001+dot(vt,vt))))*pressure;
}
double tool_force(const Shape &model,const Tool &tool,const V *x,const V *v,V *f,
                  double z,double vz,double &max_depth,double &elastic){
    V centre{tool.cx,tool.cy,tool.cz+tool.moving*z};
    V vel{0,0,tool.moving*vz};
    double reaction=0;
    for(int i:model.active){
        V d=x[i]-centre;
        double gap=tool.half_t+.5*model.gauge[i],depth;
        V normal;
        if(tool.type==0){
            normal={sin(tool.radius),0,-cos(tool.radius)};
            depth=gap-dot(d,normal);
        }else{
            if(tool.type==2)d.y=0;
            double r=tool.radius+gap;
            if(dot(d,d)>=r*r)continue;
            double l=len(d);
            depth=r-l;normal=d*(1/l);
        }
        if(depth<=0)continue;
        double k=.4*model.mat.E*model.gauge[i];
        V force=contact(normal,v[i]-vel,depth,k,model.mass[i],tool.friction);
        f[i]+=force;reaction-=force.z;
        elastic+=.5*k*depth*depth;
        max_depth=max(max_depth,depth);
    }
    return reaction*tool.moving;
}

extern "C" int simulate(int n,int m,int nt,int ntools,const V *X,const int *Q,
 const int *ptr,const int *idx,const int *bc,const int *moving,const double *grad,
 const double *area,const double *th,const double *material,const Tool *tools,
 const double *times,double mass,double speed,double step,V *out,double *diag){
 try {
    Shape model(n,m,X,Q,ptr,idx,bc,grad,area,th,material);
    vector<V> x(X,X+n),v(n),f(n);
    double z=0,vz=-speed,t=0,peak=0,dtprev=0,initial=.5*mass*speed*speed;
    int cycles=0;
    for(int frame=1;frame<nt;frame++){
        int steps=ceil((times[frame]-t)/step);
        double dt=(times[frame]-t)/steps;
        for(int s=0;s<steps;s++){
            fill(f.begin(),f.end(),V{});
            model.forces(x.data(),v.data(),f.data(),dt);
            double reaction=0;
            for(int k=0;k<ntools;k++)
                reaction+=tool_force(model,tools[k],x.data(),v.data(),f.data(),z,vz,peak,model.elastic);
            double kick=.5*(dtprev+dt);
            for(int i:model.active){
                if(bc[i])continue;
                v[i]+=f[i]*(kick/model.mass[i]);
                x[i]+=v[i]*dt;
            }
            vz+=reaction*kick/mass;
            z+=vz*dt;
            if((cycles%40)==0){
                double energy=model.elastic+model.dissip+.5*mass*vz*vz;
                for(int i:model.active)energy+=.5*model.mass[i]*dot(v[i],v[i]);
                if(!isfinite(energy)||energy>1.25*initial||peak>2.)return -100-frame;
            }
            dtprev=dt;
            cycles++;
        }
        t=times[frame];
        double ke=.5*mass*vz*vz;
        for(int i:model.active)ke+=.5*model.mass[i]*dot(v[i],v[i]);
        for(int i=0;i<n;i++)out[n*frame+i]=moving[i]?V{0,0,z}:x[i]-X[i];
        double *d=diag+frame*9;
        d[0]=cycles;d[1]=z;d[2]=vz;d[3]=ke;d[4]=model.elastic;d[5]=model.dissip;
        d[6]=peak;d[7]=model.peak_ep;d[8]=(ke+model.elastic+model.dissip)/initial;
    }
    return 0;
 } catch(const std::exception&){return -2;}
}
