from pathlib import Path
import subprocess


def test_objectivity_and_virtual_work(tmp_path):
    source = tmp_path / "mode.cpp"
    source.write_text(r"""
#include "impact_assembly.cpp"
#include <cassert>
int main(){
    int q[]={0,1,2,3}, tri[]={0,1,2,2};
    V X[]={{0,0,.1},{3,0,0},{2.7,2,.35},{.3,1.4,-.1}},x[4],v[4],f[4]={};
    HourglassMode mode;
    mode.prepare(X,tri);
    assert(!mode.active);
    mode.prepare(X,q);
    double energy=0,loss=0;
    for(int i=0;i<4;++i){
        x[i]={5-X[i].y,7+X[i].x,X[i].z};
        v[i]=cross({1.,2.,3.},x[i])+V{1,0,2};
    }
    mode.apply(q,x,v,f,2.,.1,1.,energy,loss);
    assert(energy<1e-23 && loss<1e-23);
    for(V a:f) assert(len(a)<1e-11);
    x[0].z+=.5;
    for(int i=0;i<4;++i) v[i]=cross({1.,2.,3.},x[i]);
    mode.apply(q,x,v,f,2.,.1,1.,energy,loss);
    assert(energy>0 && loss<1e-23);
    V w[]={{1,2,3},{-.7,.8,2},{2,-.4,0},{-1.4,.2,.1}};
    double work=0,energies[2]={},eps=1e-6;
    V net,torque;
    for(int i=0;i<4;++i){
        work+=dot(w[i],f[i]);net+=f[i];torque+=cross(x[i],f[i]);
    }
    assert(len(net)<1e-10 && len(torque)<1e-10);
    for(int j=0;j<2;++j){
        V y[4],force[4]={};
        for(int i=0;i<4;++i) y[i]=x[i]+w[i]*((2*j-1)*eps);
        mode.apply(q,y,v,force,2.,0.,1.,energies[j],loss);
    }
    assert(abs(work+(energies[1]-energies[0])/(2*eps))<1e-7);
    V damping[4]={};
    mode.apply(q,x,w,damping,0.,.1,1.,energy,loss);
    assert(loss>0);
    for(int i=0;i<4;++i) loss+=dot(w[i],damping[i]);
    assert(abs(loss)<1e-10);
    for(int i=0;i<4;++i){
        X[i].z=0;
        x[i]={X[i].x+.2*X[i].y,.7*X[i].y,.1*X[i].x};
        v[i]={};
    }
    mode.prepare(X,q);
    energy=0;
    mode.apply(q,x,v,f,2.,0.,1.,energy,loss);
    assert(energy<1e-23);
}
""")
    solver = Path(__file__).resolve().parents[1] / "src/hidennbench/solvers"
    binary = tmp_path / "mode"
    subprocess.run(
        [
            "g++",
            "-std=c++17",
            "-DHIDENN_OBJECTIVE_HOURGLASS",
            "-I",
            str(solver),
            str(source),
            "-o",
            str(binary),
        ],
        check=True,
    )
    subprocess.run([str(binary)], check=True)
