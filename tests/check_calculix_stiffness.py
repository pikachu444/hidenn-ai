"""The stiffness used by the TD (tabulated per geometry) equals the matrix
CalculiX assembles for the same morphed mesh, for both product examples."""
import numpy as np
import scipy.sparse as sp

from hidennbench.interp.fem import QuadraticFEM
from hidennbench.mesh import Mesh
from hidennbench.products.chip_package import DIE, EMC, MATERIAL_NAMES, SUB, ChipPackage
from hidennbench.products.housing import Housing
from hidennbench.references import calculix


def mapped(K, gdof, free):
    pos = np.searchsorted(free, gdof)
    assert np.array_equal(free[pos], gdof)
    P = sp.csr_matrix((np.ones(len(gdof)), (pos, np.arange(len(gdof)))), shape=(len(free), len(gdof)))
    return P @ K @ P.T


cp = ChipPackage()
cp.build_mesh()
mu = [3.5, 0.5, 20e3, 0.0, 15e3, 0.0]
m = Mesh(cp.morph(cp.mesh.nodes, mu[0], mu[1]), cp.mesh.elems)
q = QuadraticFEM(m)
fix = cp.symmetry_dofs(q.nodes)
mats = [(MATERIAL_NAMES[k].upper(), np.where(cp.mesh.elem_tags == k)[0], {SUB: mu[2], DIE: cp.E_nom[DIE], EMC: mu[4]}[k],
         cp.nu[k], 0.0) for k in (SUB, DIE, EMC)]
K, g = calculix.export_stiffness("/tmp/ccx_K_chip", q.nodes, q.conn_q, "C3D10", 0, 0,
                                 {c: fix[fix % 3 == c] // 3 for c in range(3)}, mats)
Ko, _ = cp.assemble(mu)
print("chip    max |K_ccx - K_td| / max|K| =", abs(mapped(K, g, cp.free_dofs()) - Ko).max() / abs(Ko).max())

hs = Housing()
hs.build_mesh()
hs.setup()
mu = [1.2, 1.5, 6.0, 2000.0, 1.0, 0.0]
m = Mesh(hs._morpher.nodes(mu[:3]), hs.mesh.elems)
q = QuadraticFEM(m)
K, g = calculix.export_stiffness("/tmp/ccx_K_housing", q.nodes, q.conn_q, "C3D10", mu[3], hs.nu,
                                 {c: hs.fixed[hs.fixed % 3 == c] // 3 for c in range(3)})
Ko, _ = hs.assemble(mu)
print("housing max |K_ccx - K_td| / max|K| =", abs(mapped(K, g, hs.free) - Ko).max() / abs(Ko).max())
