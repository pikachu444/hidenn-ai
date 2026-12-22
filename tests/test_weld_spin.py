from pathlib import Path
import subprocess


def test_weld_virtual_work_and_kinetic_projection(tmp_path):
    src = tmp_path / "weld.cpp"
    src.write_text(r"""
#include "impact_assembly.cpp"
#include <cassert>
int main(){
    int q[]={0,1,2,3,4,5,6,7},p[]={0,0,0},idx[]={0},bc[8]={};
    double g[]={0,0},A[]={100,100},t[]={1,1.25};
    double m[]={7.85e-6,210,.3,0,.01,.03,.06,.1,.16,.3,.6,.365,.43,.495,.55,.6,.665,.735,.82};
    V X[]={{0,0,0},{10,0,0},{10,10,0},{0,10,0},{1,0,1},{11,0,1},{11,10,1},{1,10,1}};
    Shape model(8,2,X,q,p,idx,bc,g,A,t,m);
    WeldSpin weld(model,0,4);
    V v[8],old[8];
    for(int j=0;j<8;j++)old[j]=v[j]=cross({1.,-2.,3.},X[j])+V{4,5,6};
    weld.project(X,v);
    for(int j=0;j<8;j++) assert(len(v[j]-old[j])<1e-11);
    v[7].z+=5;
    copy(v,v+8,old);
    weld.project(X,v);
    V P,L;
    double dK=0;
    for(int j=0;j<8;j++){
        V delta=(v[j]-old[j])*model.mass[j];
        P+=delta;
        L+=cross(X[j],delta);
        dK+=dot(delta,v[j]+old[j]);
    }
    assert(len(P)<1.e-12 && len(L)<1.e-12 && dK<0);
    weld.gradients(X);
    for(int k=0;k<6;k++){
        double error=0;
        for(size_t j=0;j<weld.nodes.size();j++)
            error+=dot(weld.jac[j][k],v[weld.nodes[j]]);
        assert(abs(error)<1.e-10);
    }
    // Homogeneous clamps leave fewer independent velocity directions.
    for(int k:{1,2,5,6})bc[k]=1;
    for(int k=0;k<4;++k)X[4+k]=X[k]+V{0,0,1};
    WeldSpin clamped(model,0,4);
    V pulse[8]={};
    pulse[7].z=5;
    clamped.project(X,pulse);
    clamped.gradients(X);
    for(int k=0;k<6;++k){
        double err=0;
        for(size_t j=0;j<clamped.nodes.size();j++)
            err+=dot(clamped.jac[j][k],pulse[clamped.nodes[j]]);
        assert(abs(err)<1.e-10);
    }
    V f[8]={},w[8]={};
    Platen plate{{5,5,1.7},{1,0,0},{0,0,-1},10,10,.5,0};
    double peak=0,energy=0;
    double load=barrier(model,plate,X,w,f,0,-1,peak,energy,.001);
    double k=.32*m[1]*1.25;
    double eff=model.mass[4]*.001/(model.mass[4]+.001);
    double force=k*(1.125-.7)+.05*sqrt(2*k*eff);
    assert(abs(load-4*force)<1e-11);
    for(auto a:f)load+=a.z;
    assert(abs(load)<1e-11);
}
""")
    inc = Path(__file__).parents[1] / "src/hidennbench/solvers"
    exe = tmp_path / "joint"
    subprocess.run(
        [
            "g++",
            "-std=c++17",
            "-O2",
            "-DHIDENN_WELD_SPIN",
            "-DHIDENN_PLATE_VISCOSITY",
            "-I",
            inc,
            src,
            "-o",
            exe,
        ],
        check=True,
    )
    subprocess.run([exe], check=True)
