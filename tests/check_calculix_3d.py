import numpy as np, time
from hidennbench import Discretization
from hidennbench.mechanics import Dirichlet
from hidennbench.interp.fem import QuadraticFEM, LinearFEM
from hidennbench.materials import LinearElastic
from hidennbench.mesh_io import gmsh_mesh
from hidennbench.solvers.static import solve_linear
from hidennbench.references import calculix
def build(g):
    b=g.model.occ.addBox(0,0,0,4.0,1.0,0.5); c=g.model.occ.addCylinder(2.0,0.5,-0.1,0,0,0.7,0.25)
    g.model.occ.cut([(3,b)],[(3,c)])
m=gmsh_mesh(build,h=0.2)
print("mesh",m.n_nodes,m.n_elems)
for It,et in ((LinearFEM,"C3D4"),(QuadraticFEM,"C3D10")):
    it=It(m); disc=Discretization(it,LinearElastic(1000.,0.3),quad_degree=4 if et=="C3D10" else 2)
    X=it.nodes; left=np.where(X[:,0]<1e-9)[0]
    bc=Dirichlet(); [bc.add(left,c) for c in range(3)]
    right=m.facets_on(lambda x: x[:,0]>4-1e-9)
    f=disc.traction_load(right, lambda x,n: np.tile([0,-1.0,0],(len(x),1)))
    t=time.time(); u=solve_linear(disc,bc,f).u; t1=time.time()-t
    uc,tc=calculix.solve(f"/tmp/ccx_{et}",X,it.conn_q if et=="C3D10" else m.elems,et,1000.,0.3,{0:left,1:left,2:left},f)
    print(et,"dof",3*len(X),"tip uy ours",u[:,1].min(),"ccx",uc[:,1].min(),"max rel diff",np.abs(u-uc).max()/np.abs(uc).max(),"t",round(t1,2),round(tc,2))
