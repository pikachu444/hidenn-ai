"""Regression checks for independent moving platens, shell contact and links."""
from pathlib import Path
import subprocess
import sys
import numpy as np
import pytest

ROOT=Path(__file__).resolve().parents[1]


@pytest.fixture(scope='module')
def bench(tmp_path_factory):
    pytest.importorskip("zarr")
    sys.path.insert(0,str(ROOT/'examples'))
    from common_assembly import compute
    lib=tmp_path_factory.mktemp('assembly')/'assembly.so'
    subprocess.run(['g++','-std=c++17','-O2','-fPIC','-shared',
                    str(ROOT/'src/hidennbench/solvers/impact_assembly.cpp'),'-o',str(lib)],check=True)
    def solve(gap,link=False):
        def sheet(z):
            return [[4.*i,4.*j,z] for j in range(5) for i in range(5)]
        x=np.array(sheet(0.)+sheet(-1.2-gap)+[[4.,4.,1.105],[12.,4.,1.105],[12.,12.,1.105],[4.,12.,1.105]])
        q=np.array([[i,i+1,i+6,i+5] for i in range(20) if i%5!=4])
        cols=np.r_[np.ones(25),np.full(25,3),np.full(4,2)].astype(int)
        fixed=np.flatnonzero(np.isin(x[:50,:2],[0,16]).any(axis=1))
        material=np.r_[7.85e-6,210.,.30,0.,.01,.03,.06,.10,.16,.30,.60,
                       .365,.430,.495,.550,.600,.665,.735,.820]
        a=dict(params=dict(run_id='E06_synthetic',mass=.02,velocity=2.,friction=.1),
               x=x,quad=np.vstack([q,q+25,[[50,51,52,53]]]),material=material,
               fixed=fixed,node_part=cols,parts=[dict(id=2,rigid=True)],
               pairs=np.array([[12,37]] if link else [],dtype=int).reshape(-1,2),
               thick=np.r_[np.full(32,1.2),1.],part=np.r_[np.ones(16),np.full(16,3),2],
               time=np.linspace(0.,.06,7))
        return compute(a,lib,.00015)
    return solve


def test_two_sheets(bench):
    u,d=bench(.01)
    # The plate rebounds before the last sample. Check the compression phase.
    peak=np.argmin(d[:,1])
    assert 0<peak<len(d)-1 and d[-1,2]>0
    assert u[peak,12,2]<u[peak,37,2]<0 and d[peak,9]>0
    assert abs(u[peak,12,2]-u[peak,37,2]+.01)<.002
    assert np.max(d[:,8])<=1.03
    u,d=bench(2.)
    assert d[-1,9]==0
    np.testing.assert_allclose(u[:,25:50],0,atol=1e-10)


def test_link(bench):
    u,d=bench(2.,link=True)
    assert u[np.argmin(d[:,1]),37,2]<0 and d[-1,9]==0 and d[-1,2]>0
    np.testing.assert_allclose(u[:,12,2],u[:,37,2],atol=1e-9)


def test_velocity_projection(tmp_path):
    """A compressed node and opposing free triangle exchange equal impulses."""
    driver=tmp_path/'check.cpp'
    driver.write_text(r'''
#include "impact_assembly.cpp"
#include <cassert>
int main() {
    V x[8]={{0,0,0},{4,0,0},{4,4,0},{0,4,0},
            {0,0,.8},{4,0,.8},{4,4,.8},{0,4,.8}};
    int q[8]={0,1,2,3,4,5,6,7},bc[8]={};
    double area[2]={16,16},th[2]={1,1},mat[19]={7.85e-6,210,.3};
    Shape m(8,2,x,q,nullptr,nullptr,bc,nullptr,area,th,mat);
    ContactList list(m,nullptr,0);
    V v[8]={},before[8]={};
    for(int i=4;i<8;i++) v[i].z=-1;
    std::copy(v,v+8,before);
    double peak=0;
    list.detect(x,peak);
    assert(peak>.19 && peak<.21);
    double loss=list.project(v,0,before);
    double kz=0,pz=0;
    for(int i=0;i<8;i++){
        kz+=.5*m.mass[i]*dot(v[i],v[i]); pz+=m.mass[i]*v[i].z;
        assert(abs(v[i].z+.5)<1e-8);
    }
    assert(loss>0 && abs(kz+loss-2*m.mass[0])<1e-12);
    assert(abs(pz+4*m.mass[0])<1e-12);
}
''')
    binary=tmp_path/'check'
    subprocess.run(['g++','-std=c++17','-I',str(ROOT/'src/hidennbench/solvers'),
                    str(driver),'-o',str(binary)],check=True)
    subprocess.run([str(binary)],check=True)


def test_triangle_padding_carries_mass_but_never_bends(tmp_path):
    """A repeated slot at a clamp or on two adjacent triangles is not an edge."""
    source = tmp_path / "padding.cpp"
    source.write_text(r"""
#include "impact_assembly.cpp"
#include <cassert>
int main() {
    V x[]={{0,0,0},{1,0,0},{1,1,0},{0,1,0}};
    double areas[]={.5,.5}, thickness[]={1,1}, material[19]={2,210,.3};
    int triangles[]={0,1,2,2, 3,0,2,2}, quad[]={0,1,2,3};
    int free_bc[]={0,0,0,0}, fixed[]={1,1,1,1};
    auto check=[&](int *q,int count,int *bc,int expected) {
        Shape s(4,count,x,q,nullptr,nullptr,bc,nullptr,areas,thickness,material);
        assert(s.hinges.size()==expected);
        for (const auto& edge:s.hinges) {
            assert(edge.i!=edge.j && isfinite(edge.k) && edge.k>0 && isfinite(edge.ref));
        }
        double total=0;
        for(double m:s.mass) total+=m;
        assert(total==count);
        if(q==triangles) assert(s.mass[2]==.5*count);
    };
    check(quad,1,fixed,4);
    check(triangles,1,free_bc,0);
    check(triangles,1,fixed,3);
    check(triangles,2,free_bc,1);
    check(triangles,2,fixed,5);
}
""")
    binary = tmp_path / "padding"
    subprocess.run(["g++", "-std=c++17", "-I", str(ROOT / "src/hidennbench/solvers"),
                    str(source), "-o", str(binary)], check=True)
    subprocess.run([str(binary)], check=True)


def test_contact_fan_excludes_padded_face(tmp_path):
    """A candidate moving along a padded edge must see exactly one contact."""
    source = tmp_path / "contact.cpp"
    source.write_text(r"""
#include "impact_assembly.cpp"
#include <cassert>
int main() {
    V x[]={{0,0,0},{4,0,0},{0,4,0},{0,2,.9},{0,6,.9},{-4,2,.9}};
    int q[]={0,1,2,2,3,4,5,5}, bc[6]={};
    double area[]={8,8}, thickness[]={1,1}, mat[19]={7.85e-6,210,.3};
    Shape s(6,2,x,q,nullptr,nullptr,bc,nullptr,area,thickness,mat);
    ContactList list(s,nullptr,0);
    V v[6]={}, f[6]={};
    double peak=0, elastic=0;
    list.detect(x,peak,v,f,0,&elastic);
    int seen=0;
    for(const auto& pair:list.pairs) {
        assert(pair.a!=pair.b && pair.a!=pair.c && pair.b!=pair.c);
        if(pair.i==3) seen++;
    }
    assert(seen==1 && elastic>0 && isfinite(elastic));
    V net{};
    for(V force:f) net+=force;
    assert(len(net)<1e-10 && f[3].z>0);
}
""")
    binary = tmp_path / "contact"
    subprocess.run(["g++", "-std=c++17", "-I", str(ROOT / "src/hidennbench/solvers"),
                    str(source), "-o", str(binary)], check=True)
    subprocess.run([str(binary)], check=True)
