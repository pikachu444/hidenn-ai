// Extension of the E04 shell benchmark to finite platens, self-contact and welds.
#include "impact_shell.cpp"
#include <array>
#include <limits>
#ifdef HIDENN_WELD_SPIN
#include "weld_spin.hpp"
#endif
struct Projection {V p; double a,b,c;};
// Closest point on a triangle, including Voronoi edge and corner regions.
static inline Projection closest(V p,V a,V b,V c) {
    V ab=b-a,ac=c-a,ap=p-a;
    double d1=dot(ab,ap),d2=dot(ac,ap);
    if(d1<=0 && d2<=0)return {a,1,0,0};
    V bp=p-b;double d3=dot(ab,bp),d4=dot(ac,bp);
    if(d3>=0 && d4<=d3)return {b,0,1,0};
    double vc=d1*d4-d3*d2;
    if(vc<=0 && d1>=0 && d3<=0){
        double t=d1/(d1-d3);return {a+ab*t,1-t,t,0};
    }
    V cp=p-c;double d5=dot(ab,cp),d6=dot(ac,cp);
    if(d6>=0 && d5<=d6)return {c,0,0,1};
    double vb=d5*d2-d1*d6;
    if(vb<=0 && d2>=0 && d6<=0){
        double t=d2/(d2-d6);return {a+ac*t,1-t,0,t};
    }
    double va=d3*d6-d5*d4;
    if(va<=0 && d4>=d3 && d5>=d6){
        double t=(d4-d3)/(d4-d3+d5-d6);return {b+(c-b)*t,0,1-t,t};
    }
    double v=vb/(va+vb+vc),w=vc/(va+vb+vc);
    return {a+ab*v+ac*w,1-v-w,v,w};
}
static inline V lower(V a,V b){return {min(a.x,b.x),min(a.y,b.y),min(a.z,b.z)};}
static inline V upper(V a,V b){return {max(a.x,b.x),max(a.y,b.y),max(a.z,b.z)};}

struct ContactList {
    struct Pair {int i,a,b,c; double gap;};
    struct Stop {int i,a,b,c; V normal; double ai,aa,ab,ac,inv,wa,wb,wc;};
    vector<Stop> stops;
    const Shape &model;
    vector<int> next,head,weld;
    vector<V> last;
    vector<Pair> pairs;
    double pad=.75,h=6.,largest;
    int iter=0;
    ContactList(const Shape &s,const int *link,int nw):model(s),next(s.n),weld(s.n,-1),last(s.n) {
        largest=*max_element(s.gauge.begin(),s.gauge.end());
        for(int j=0;j<nw;j++){
            int a=link[2*j],b=link[2*j+1];weld[a]=b;weld[b]=a;
        }
    }
    void build(const V *x){
        pairs.clear();
        V lo=x[model.active[0]],hi=lo;
        for(int i:model.active){
            lo=lower(lo,x[i]);hi=upper(hi,x[i]);last[i]=x[i];
        }
        V b{largest+pad+1,largest+pad+1,largest+pad+1};
        lo-=b;hi+=b;
        V span=(hi-lo)*(1/h);
        if(!(span.x<500 && span.y<500 && span.z<500))throw runtime_error("extent");
        int nx=int(span.x)+1,ny=int(span.y)+1,nz=int(span.z)+1;
        head.assign(nx*ny*nz,-1);
        for(int i:model.active){
            V u=(x[i]-lo)*(1/h);
            int bin=int(u.x)+nx*(int(u.y)+ny*int(u.z));
            next[i]=head[bin];head[bin]=i;
        }
        for(int e=0;e<model.m;e++){
            auto q=model.Q+4*e;
            V a=x[q[0]],b=x[q[1]],c=x[q[2]],d=x[q[3]];
            double reach=.5*(largest+model.th[e])+pad;
            V ext{reach,reach,reach};
            V bot=lower(lower(a,b),lower(c,d))-ext,top=upper(upper(a,b),upper(c,d))+ext;
            V u=(bot-lo)*(1/h),v=(top-lo)*(1/h);
            for(int k=int(u.z);k<=int(v.z);k++)
             for(int j=int(u.y);j<=int(v.y);j++)
              for(int r=int(u.x);r<=int(v.x);r++){
                for(int i=head[r+nx*(j+ny*k)];i>=0;i=next[i]){
                    V p=x[i];
                    if(p.x<bot.x||p.x>top.x||p.y<bot.y||p.y>top.y||p.z<bot.z||p.z>top.z)continue;
                    if(i==q[0]||i==q[1]||i==q[2]||i==q[3])continue;
                    int w=weld[i];if(w>=0 && (w==q[0]||w==q[1]||w==q[2]||w==q[3]))continue;
                    double gap=.5*(model.gauge[i]+model.th[e]);
                    for(int t=1;t<=2;t++){
                        // A padded shell has one triangle. Its other fan face is
                        // a segment with no area or well-defined barycentric map.
                        if(q[0]==q[t] || q[t]==q[t+1] || q[t+1]==q[0]) continue;
                        V off=p-closest(p,a,x[q[t]],x[q[t+1]]).p;
                        if(dot(off,off)<(gap+pad)*(gap+pad))
                            pairs.push_back({i,q[0],q[t],q[t+1],gap});
                    }
                }
            }
        }
    }
    void detect(const V *x,double &peak,const V *v=nullptr,V *f=nullptr,
                double mu=0,double *elastic=nullptr){
        bool update=iter++==0;
        for(int i:model.active){
            V dx=x[i]-last[i];
            if(!isfinite(dot(dx,dx)))throw runtime_error("nonfinite");
            if(dot(dx,dx)>.24*pad*pad){update=true;break;}
        }
        if(update)build(x);
        stops.clear();
        for(const auto &p:pairs){
            auto q=closest(x[p.i],x[p.a],x[p.b],x[p.c]);
            V off=x[p.i]-q.p;
            double rr=dot(off,off);
            if(rr>=p.gap*p.gap)continue;
            double r=sqrt(rr);
            if(r<1e-10)throw runtime_error("collapsed gap");
            peak=max(peak,(p.gap-r)/p.gap);
            if(f){
                // Smooth quartic normal potential for compacting shells. Its
                // derivative is used in the force and its value in the energy.
                double d=p.gap-r,scale=8*d*d/(p.gap*p.gap);
                double k=.20*model.mat.E*p.gap;
                V dv=v[p.i]-v[p.a]*q.a-v[p.b]*q.b-v[p.c]*q.c;
                V push=contact(off*(1/r),dv,d,k*(1+scale),model.mass[p.i]*.25,mu);
                f[p.i]+=push;f[p.a]-=push*q.a;f[p.b]-=push*q.b;f[p.c]-=push*q.c;
                *elastic+=.5*k*d*d*(1+.5*scale);
                continue;
            }
            // Complementarity at contact. Do not apply a second penalty spring.
            {
                auto invmass=[&](int i){return model.fixed[i]?0.:1./model.mass[i];};
                double ai=invmass(p.i),aa=q.a*invmass(p.a),ab=q.b*invmass(p.b),ac=q.c*invmass(p.c);
                double den=ai+aa*q.a+ab*q.b+ac*q.c;
                if(den>0) stops.push_back({p.i,p.a,p.b,p.c,off*(1/r),ai,aa,ab,ac,1./den,q.a,q.b,q.c});
            }
        }
    }
    double project(V *v,double mu,const V *before) const {
        double lost=0;
        for(int sweep=0;sweep<8;sweep++){
            double closing=0;
            for(const auto &p:stops){
                V dv=v[p.i]-v[p.a]*p.wa-v[p.b]*p.wb-v[p.c]*p.wc;
                double vn=dot(dv,p.normal);
                if(vn>=0)continue;
                closing=max(closing,-vn);
                V slip=dv-p.normal*vn;
                double beta=min(1.,-mu*vn/max(1.e-12,len(slip)));
                V impulse=(p.normal*(-vn)-slip*beta)*p.inv;
                v[p.i]+=impulse*p.ai;v[p.a]-=impulse*p.aa;
                v[p.b]-=impulse*p.ab;v[p.c]-=impulse*p.ac;
                // Measure impulse work with velocities before the force kick.
                // A static support impulse does no work.
                V old=before[p.i]-before[p.a]*p.wa-before[p.b]*p.wb-before[p.c]*p.wc;
                V after=dv+impulse*(1/p.inv);
                lost-=.5*dot(old+after,impulse);
            }
            if(closing<1e-6)break;
        }
        return lost;
    }
};

struct Platen {
    V centre,axis,normal;
    double halfwidth,halfheight,half_t,friction;
};
static double barrier(const Shape &s,const Platen &plate,const V *x,const V *v,V *f,
                      double z,double vz,double &peak,double &energy, double face_mass=0){
    double reaction=0;
    V origin=plate.centre+V{0,0,z};
    for(int i:s.active){
        V offset=x[i]-origin;
        double gap=plate.half_t+.5*s.gauge[i],sep=dot(offset,plate.normal);
        // C3. Finite two-sided plate. Far nodes behind it must not receive a front impulse.
        if(abs(sep)>=gap)continue;
        double du=dot(offset,plate.axis);
        V normal=sep>=0 ? plate.normal : plate.normal*(-1);
        sep=abs(sep);
        if(abs(du)>plate.halfwidth || abs(offset.y)>plate.halfheight){
            V closest=origin+plate.axis*clamp(du,-plate.halfwidth,plate.halfwidth)
                      +V{0,clamp(offset.y,-plate.halfheight,plate.halfheight),0};
            V d=x[i]-closest;sep=len(d);
            if(sep>=gap)continue;
            normal=d*(1/sep);
        }
        double k=.32*s.mat.E*s.gauge[i];
#ifdef HIDENN_PLATE_VISCOSITY
        // OpenCourant TYPE25, IVIS2=1. A finite analytic rigid platen has no
        // face nodes here. Its mean nodal mass approximates the weighted mass.
        if(!(face_mass>0))throw runtime_error("missing platen mass");
        const double reduced=s.mass[i]*face_mass/(s.mass[i]+face_mass);
        V dv=v[i]-V{0,0,vz};
        double vn=dot(dv,normal);
        V slip=dv-normal*vn;
        double dashpot=.05*sqrt(2*k*reduced);
        double pressure=max(0.,k*(gap-sep)-dashpot*vn);
        V push=(normal-slip*(plate.friction/sqrt(.0001+dot(slip,slip))))*pressure;
#else
        V push=contact(normal,v[i]-V{0,0,vz},gap-sep,k,s.mass[i],plate.friction);
#endif
        reaction-=push.z;f[i]+=push;
        peak=max(peak,gap-sep);energy+=.5*k*(gap-sep)*(gap-sep);
    }
    return reaction;
}

extern "C" int assembly(int n,int m,int nt,int ntools,int nw,const V *X,const int *Q,
 const int *ptr,const int *idx,const int *bc,const int *moving,const int *links,
 const double *grad,const double *area,const double *th,const double *material,const Tool *tools,
 const Platen *plate,const double *times,double mass,double speed,double step,double friction,
 V *out,double *diag){
 try {
    Shape model(n,m,X,Q,ptr,idx,bc,grad,area,th,material);
    ContactList contact_list(model,links,nw);
    vector<V> x(X,X+n),v(n),f(n),before(n);
    vector<double> lengths(nw);
#ifdef HIDENN_WELD_SPIN
    vector<WeldSpin> joints;
    for(int l=0;l<nw;l++)joints.emplace_back(model,links[2*l],links[2*l+1]);
#endif
    for(int l=0;l<nw;l++)lengths[l]=len(X[links[2*l]]-X[links[2*l+1]]);
    double z=0,vz=-speed,t=0,peak=0,self_peak=0,dtprev=0,initial=.5*mass*speed*speed;
    double face_mass=0;
#ifdef HIDENN_PLATE_VISCOSITY
    if(ntools==0){
        int count_moving=count(moving,moving+n,1);
        if(!count_moving)throw runtime_error("empty platen");
        face_mass=mass/count_moving;
    }
#endif
    int cycles=0;
    for(int frame=1;frame<nt;frame++){
        int steps=ceil((times[frame]-t)/step);
        double dt=(times[frame]-t)/steps;
        for(int s=0;s<steps;s++){
            fill(f.begin(),f.end(),V{});
            model.forces(x.data(),v.data(),f.data(),dt);
            double reaction=0;
            if(ntools==0)reaction=barrier(model,*plate,x.data(),v.data(),f.data(),z,vz,peak,model.elastic,face_mass);
            for(int k=0;k<ntools;k++)
                reaction+=tool_force(model,tools[k],x.data(),v.data(),f.data(),z,vz,peak,model.elastic);
            contact_list.detect(x.data(),self_peak,v.data(),f.data(),friction,&model.elastic);
            double kick=.5*(dtprev+dt);
            for(int i:model.active){
                if(bc[i])continue;
                v[i]+=f[i]*(kick/model.mass[i]);
            }
#ifdef HIDENN_WELD_SPIN
            for(auto &joint:joints)joint.project(x.data(),v.data());
#endif
            for(int i:model.active) if(!bc[i]) x[i]+=v[i]*dt;
            // Enforce finite length after the drift, preserving pair centre of mass.
            for(int l=0;l<nw;l++){
                int i=links[2*l],j=links[2*l+1];
                V line=x[i]-x[j];
                V delta=line*(lengths[l]/len(line)-1);
                double a=model.mass[j]/(model.mass[i]+model.mass[j]);
                x[i]+=delta*a;x[j]-=delta*(1-a);
                v[i]+=delta*(a/dt);v[j]-=delta*((1-a)/dt);
            }
            vz+=reaction*kick/mass;
            z+=vz*dt;
            if((cycles%25)==0){
                double energy=model.elastic+model.dissip+.5*mass*vz*vz;
                for(int i:model.active)energy+=.5*model.mass[i]*dot(v[i],v[i]);
                if(!isfinite(energy)||energy>1.25*initial||peak>2.||self_peak>=.98){
                    diag[frame*10]=cycles;
                    diag[frame*10+6]=peak;
                    diag[frame*10+8]=energy/initial;
                    diag[frame*10+9]=self_peak;
                    return -100-frame;
                }
            }
            dtprev=dt;
            cycles++;
        }
        t=times[frame];
        double ke=.5*mass*vz*vz;
        for(int i:model.active)ke+=.5*model.mass[i]*dot(v[i],v[i]);
        for(int i=0;i<n;i++)out[n*frame+i]=moving[i]?V{0,0,z}:x[i]-X[i];
        double *d=diag+frame*10;
        d[0]=cycles;d[1]=z;d[2]=vz;d[3]=ke;d[4]=model.elastic;d[5]=model.dissip;
        d[6]=peak;d[7]=model.peak_ep;d[8]=(ke+model.elastic+model.dissip)/initial;
        d[9]=self_peak;
    }
    return 0;
 } catch(const std::exception &){return -2;}
}
