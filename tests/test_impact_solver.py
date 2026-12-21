"""Local C-HiDeNN integration checks. No project reference fields here."""
import importlib.util
from pathlib import Path
import subprocess

import numpy as np
import pytest

ROOT=Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def solver(tmp_path_factory):
    pytest.importorskip("zarr")
    spec=importlib.util.spec_from_file_location("impact",ROOT/"examples/common_impact.py")
    impact=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(impact)
    lib=tmp_path_factory.mktemp("impact")/"test.so"
    subprocess.run(["g++","-std=c++17","-O2","-shared","-fPIC",
                   str(ROOT/"src/hidennbench/solvers/impact_shell.cpp"),"-o",str(lib)],check=True)
    def run(z,step):
        x=np.array([[4.*i,4.*j,0.] for j in range(7) for i in range(7)]+[[12,12,z]])
        q=np.array([[i,i+1,i+8,i+7] for i in range(42) if i%7!=6],dtype=np.int32)
        t=np.full(len(q),1.2)
        bc=np.isin(x[:, :2],[0,24]).any(axis=1).astype(np.int32)
        moving=np.zeros(len(x),dtype=np.int32)
        moving[-1]=1
        mat=np.array([7.85e-6,210.,.3,0.,.01,.03,.06,.10,.16,.30,.60,
                      .365,.430,.495,.550,.600,.665,.735,.820])
        tools=np.array([[1,12.,12.,z,5.,.5,.1,1.]])
        return impact.simulate(lib,x,q,t,mat,tools,bc,moving,.01,2.,np.linspace(0,.08,9),step)
    return run


def test_no_contact(solver):
    u,d=solver(20.,.0002)
    np.testing.assert_allclose(u[:,:-1],0.,atol=1e-10)
    np.testing.assert_allclose(u[:,-1,2],-np.linspace(0,.16,9),atol=1e-10)
    np.testing.assert_allclose(d[1:,8],1.,atol=1e-10)


def test_clamped_impact(solver):
    u,d=solver(6.12,.0002)
    fine,ref=solver(6.12,.0001)
    assert u[-1,24,2]<0 and d[-1,2]>-2 and 0<d[-1,6]<.05
    assert np.max(d[:,8])<1.02
    assert np.linalg.norm(u-fine)/np.linalg.norm(fine)<.02
