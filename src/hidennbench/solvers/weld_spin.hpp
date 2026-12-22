// Translational shells have no independent nodal director. Estimate the spin
// at a weld from the least-squares rigid part of each incident velocity field.
// Do not freeze the supporting nodes into an artificial rigid patch.
#pragma once
struct WeldSpin {
    int a,b;
    vector<int> nodes;
    array<vector<int>,2> rings;
    vector<double> invmass;
    using Row=array<V,6>;
    vector<Row> jac;

    WeldSpin(const Shape &s,int first,int second):a(first),b(second),nodes{a,b}{
        for(int end=0;end<2;++end){
            const int centre=nodes[end];
            for(int e=0;e<s.m;++e){
                const int *cell=s.Q+4*e;
                if(find(cell,cell+4,centre)==cell+4)continue;
                for(int k=0;k<4;++k){
                    int id=cell[k];
                    if(id==centre)continue;
                    auto hit=find(nodes.begin(),nodes.end(),id);
                    int local=hit-nodes.begin();
                    if(hit==nodes.end())nodes.push_back(id);
                    auto &ring=rings[end];
                    if(find(ring.begin(),ring.end(),local)==ring.end())ring.push_back(local);
                }
            }
        }
        for(int id:nodes)invmass.push_back(s.fixed[id]?0.:1./s.mass[id]);
        jac.resize(nodes.size());
    }

    void gradients(const V *x){
        fill(jac.begin(),jac.end(),Row{});
        const V basis[]={{1,0,0},{0,1,0},{0,0,1}};
        const V axis=x[b]-x[a];
        for(int k=0;k<3;k++){
            jac[0][k]=basis[k]*(-1.);
            jac[1][k]=basis[k];
        }
        for(int end=0;end<2;++end){
            // Spin solves H omega = sum r cross (v_j - v_i), where
            // H = sum (|r|^2 I - r r^T). This exactly reproduces rigid motion.
            auto arm=[&](int j){return x[nodes[j]]-x[nodes[end]];};
            V H[3]={};
            for(int j:rings[end]){
                V r=arm(j);
                for(int k=0;k<3;++k)H[k]+=basis[k]*dot(r,r)-r*dot(basis[k],r);
            }
            V c0=cross(H[1],H[2]),c1=cross(H[2],H[0]),c2=cross(H[0],H[1]);
            double det=dot(H[0],c0);
            if(!(det>0))throw runtime_error("degenerate weld support");
            for(int k=0;k<6;++k){
                // v_b-v_a = mean(omega_a,omega_b) cross (x_b-x_a),
                // omega_a = omega_b. A projection, with no stiffness to tune.
                V u=k<3?cross(axis,basis[k])*(-.5):basis[k-3]*(end?-1.:1.);
                V dual=(c0*u.x+c1*u.y+c2*u.z)*(1./det);
                for(int j:rings[end]){
                    V w=cross(dual,arm(j));
                    jac[j][k]+=w;
                    jac[end][k]-=w;
                }
            }
        }
    }

    void project(const V *x,V *v){
        gradients(x);
        // Orthogonalize the six constraint rows in the inverse mass metric.
        // This avoids a penalty spring and never increases kinetic energy.
        for(int k=0;k<6;++k){
            double original=0;
            for(size_t j=0;j<nodes.size();++j)
                original+=dot(jac[j][k],jac[j][k])*invmass[j];
            for(int l=0;l<k;++l){
                double coeff=0;
                for(size_t j=0;j<nodes.size();++j)
                    coeff+=dot(jac[j][l],jac[j][k])*invmass[j];
                for(auto &r:jac)r[k]-=r[l]*coeff;
            }
            double n2=0,defect=0;
            for(size_t j=0;j<nodes.size();++j){
                n2+=dot(jac[j][k],jac[j][k])*invmass[j];
                defect+=dot(jac[j][k],v[nodes[j]]);
            }
            if(!isfinite(n2))throw runtime_error("nonfinite weld rows");
            // On a clamped coupon, a spin condition may already follow
            // from the translational constraints. Drop its null direction.
            if(n2 <= numeric_limits<double>::epsilon()*original){
                for(auto &r:jac)r[k]=V{};
                continue;
            }
            double inv=1./sqrt(n2);
            for(size_t j=0;j<nodes.size();++j){
                jac[j][k]=jac[j][k]*inv;
                v[nodes[j]]-=jac[j][k]*(invmass[j]*defect*inv);
            }
        }
    }
};
