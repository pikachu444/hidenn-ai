// One-mode quadrilateral stabilization. Include after the shell vector helpers.
// A repeated-node triangle has no bilinear hourglass mode.
#pragma once

struct HourglassMode {
    double weight[4] = {};
    double offset = 0;
    bool active = false;

    static V tangent_a(const V *x, const int *q) {
        return (x[q[1]]-x[q[0]])+(x[q[2]]-x[q[3]]);
    }
    static V tangent_b(const V *x, const int *q) {
        return (x[q[3]]-x[q[0]])+(x[q[2]]-x[q[1]]);
    }
    static double sign_a(int k) { return k==0 || k==3 ? -1. : 1.; }
    static double sign_b(int k) { return k<2 ? -1. : 1.; }

    void prepare(const V *X, const int *q) {
        active = false;
        for(int k=0;k<4;++k) if(q[k]==q[(k+1)%4]) return;
        V A=tangent_a(X,q), B=tangent_b(X,q), N=cross(A,B);
        V W=(X[q[0]]-X[q[1]])+(X[q[2]]-X[q[3]]);
        double norm2=dot(N,N);
        if(!(norm2>0)) throw runtime_error("degenerate hourglass reference");
        // Remove both in-plane affine contributions even for skewed quads.
        double alpha=dot(cross(W,B),N)/norm2;
        double beta=dot(cross(A,W),N)/norm2;
        for(int k=0;k<4;++k)
            weight[k]=(k%2==0?1.:-1.)-sign_a(k)*alpha-sign_b(k)*beta;
        offset=dot(W,N)/sqrt(norm2);
        active=true;
    }

    void apply(const int *q, const V *x, const V *v, V *f, double stiffness,
               double damping, double dt, double &elastic, double &dissip) const {
        if(!active) return;
        V A=tangent_a(x,q), B=tangent_b(x,q), N=cross(A,B);
        double area=len(N), length=len(A);
        if(!(area>0 && length>0)) throw runtime_error("collapsed hourglass frame");
        V e=A*(1/length), n=N*(1/area), t=cross(n,e);
        V r,dr;
        for(int k=0;k<4;++k){
            r+=x[q[k]]*weight[k];
            dr+=v[q[k]]*weight[k];
        }
        // Differentiate the moving frame as well. A rigid spin does no viscous work.
        V da=tangent_a(v,q),db=tangent_b(v,q),dN=cross(da,B)+cross(A,db);
        V de=(da-e*dot(e,da))*(1/length);
        V dn=(dN-n*dot(n,dN))*(1/area);
        V dtangent=cross(dn,e)+cross(n,de);
        V strain{dot(e,r),dot(t,r),dot(n,r)-offset};
        V rate{dot(e,dr)+dot(de,r),dot(t,dr)+dot(dtangent,r),dot(n,dr)+dot(dn,r)};
        elastic+=.5*stiffness*dot(strain,strain);
        dissip+=dt*damping*dot(rate,rate);
        V g=strain*stiffness+rate*damping;
        // Transpose of the exact rate map. Internal forces have zero net moment.
        V gr=e*g.x+t*g.y+n*g.z;
        V ge=r*g.x+cross(r,n)*g.y;
        V gn=r*g.z+cross(e,r)*g.y;
        V gN=(gn-n*dot(n,gn))*(1/area);
        V ga=(ge-e*dot(e,ge))*(1/length)+cross(B,gN);
        V gb=cross(gN,A);
        for(int k=0;k<4;++k)
            f[q[k]]-=gr*weight[k]+ga*sign_a(k)+gb*sign_b(k);
    }
};
