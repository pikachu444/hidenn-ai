"""Cross-check the housing press test (TET10, morphed geometry) against CalculiX."""
import numpy as np
import scipy.sparse.linalg as sla

from hidennbench.interp.fem import QuadraticFEM
from hidennbench.mesh import Mesh
from hidennbench.products.housing import Housing
from hidennbench.references import calculix

hs = Housing()
hs.build_mesh()
hs.setup()
mu = [0.8, 3.5, 10.0, 2400.0, 1.0, 0.5]
K, f = hs.assemble(mu)
u = np.zeros(3 * hs._q.n_nodes)
u[hs.free] = sla.spsolve(K.tocsc(), f)
m = Mesh(hs._morpher.nodes(mu[:3]), hs.mesh.elems)
q = QuadraticFEM(m)
F = np.zeros(3 * q.n_nodes)
F[hs.free] = f
fixed = {c: hs.fixed[hs.fixed % 3 == c] // 3 for c in range(3)}
uc, t = calculix.solve("/tmp/ccx_housing", q.nodes, q.conn_q, "C3D10", 2400.0, hs.nu, fixed, F.reshape(-1, 3))
U = u.reshape(-1, 3)
print(f"ccx {t:.1f}s  max|u| ours {np.abs(U).max():.5f} ccx {np.abs(uc).max():.5f}  "
      f"max rel diff {np.abs(U - uc).max() / np.abs(U).max():.2e}")
