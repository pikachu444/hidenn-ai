import subprocess
from pathlib import Path


def test_triangle_inertia_and_layer_work(tmp_path):
    cpp = tmp_path / "layers.cpp"
    cpp.write_text(r"""
#include "impact_assembly.cpp"
#include <cassert>
int main(){
    V X[3]={{0,0,0},{10,0,0},{10,10,0}};
    int p[]={0,0},idx[]={0},bc[]={0,0,0};
    double g[]={0,0},A[]={50},t[]={1};
    double m[]={7.85e-6,210,.3,0,.01,.03,.06,.1,.16,.3,.6,.365,.43,.495,.55,.6,.665,.735,.82};
    for(int i=0;i<3;++i){
        int q[]={i,(i+1)%3,(i+2)%3,(i+2)%3};
        Shape tri(3,1,X,q,p,idx,bc,g,A,t,m);
        for(int k=0;k<3;++k)assert(abs(tri.mass[k]-m[0]*50*(k==1?.5:.25))<1e-16);
    }
    Flow mat(m);
    FivePointBending b;
    double stiffness=mat.K/12, scale=.05, limit=2.5, E=0, W=0;
    double M=b.moment(mat,.01,stiffness,scale,limit,E,W);
    assert(abs(M-stiffness*.01)<1e-12 && W==0 && !b.yielded);
    // Stress must yield first at the outer fibre. Preserve elastic tangent on unloading.
    E=0;
    b.moment(mat,.05,stiffness,scale,limit,E,W);
    assert(b.surface.ep>0 && b.quarter.ep==0);
    double previous=W;
    E=0;
    double a=b.moment(mat,.15,stiffness,scale,limit,E,W);
    assert(b.quarter.ep>0 && W>previous && E>0);
    previous=W;
    E=0;
    double c=b.moment(mat,.149,stiffness,scale,limit,E,W);
    assert(abs((a-c)-.001*stiffness)<1.e-10 && W==previous);
    FivePointBending reverse;
    double E2=0,W2=0;
    reverse.moment(mat,-.05,stiffness,scale,limit,E2,W2);
    double back=reverse.moment(mat,-.15,stiffness,scale,limit,E2,W2);
    assert(abs(a+back)<1e-10 && abs(W-W2)<1e-10);
}
""")
    inc = Path(__file__).parents[1] / "src/hidennbench/solvers"
    exe = tmp_path / "layers"
    subprocess.run(
        [
            "g++",
            "-std=c++17",
            "-O2",
            "-DHIDENN_TRIANGLE_INERTIA",
            "-DHIDENN_LAYER_SECTION",
            "-I",
            inc,
            cpp,
            "-o",
            exe,
        ],
        check=True,
    )
    subprocess.run([exe], check=True)
