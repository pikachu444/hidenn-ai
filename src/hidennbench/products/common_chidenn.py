"""C-HiDeNN static solves on the common C3D10 test designs (mm, MPa, N)."""
import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import spsolve

from .. import CHiDeNN, Discretization, Mesh
from ..materials import LinearElastic, lame
from ..simplex import edges_of
from .chip_package import ChipPackage, SUB, DIE, EMC
from .housing import Housing

SETTINGS = dict(s=1, p=1, a=2.5, support="patch")
DEGREE = 2


def thermal_system(it, E, nu, strain, degree=DEGREE):
    """Accumulate heterogeneous elasticity and isotropic eigenstrain in one pass."""
    n = it.n_nodes
    K = sp.bsr_matrix((3*n, 3*n), blocksize=(3, 3))
    f = np.zeros((n, 3))
    lam, shear = lame(E, nu)
    stress = (3*lam + 2*shear) * strain
    for elem, idx, grad, weights in it.gradient_blocks(degree, with_elements=True):
        ne, size = idx.shape
        load = np.einsum("eq,eqij->eij", weights * stress[elem, None], grad)
        np.add.at(f, idx, load)
        g = grad.reshape(ne, -1, 3*size)
        gram = g.swapaxes(1, 2) @ (g * weights[..., None])
        G = gram.reshape(ne, size, 3, size, 3).swapaxes(2, 3)
        A = lam[elem, None, None, None, None] * G
        A += shear[elem, None, None, None, None] * G.swapaxes(-1, -2)
        for k in range(3):
            A[..., k, k] += shear[elem, None, None] * np.trace(G, axis1=-2, axis2=-1)
        order = np.argsort(idx.ravel(), kind="stable")
        ptr = np.r_[0, np.bincount(idx.ravel(), minlength=n).cumsum() * size]
        data = A[order // size, order % size].reshape(-1, 3, 3)
        local = sp.bsr_matrix((data, idx[order // size].ravel(), ptr), shape=K.shape)
        local.sum_duplicates()
        K = K + local
    return K.tocsr(), f.ravel()


def sample_c3d10(it, u, coords, tets):
    """At the midpoint of edge AB only vertex patches A and B have nonzero L."""
    n = it.n_nodes
    dest = np.empty_like(coords, dtype=float)
    dest[:n] = u
    seen = np.zeros(len(coords), dtype=bool)
    seen[:n] = True
    for k, (i, j) in enumerate(edges_of(3)):
        mids, at = np.unique(tets[:, 4+k], return_index=True)
        at = at[~seen[mids]]
        for start in range(0, len(at), 256):
            t = tets[at[start:start+256]]
            mid = t[:, 4+k]
            x = (coords[t[:, i]] + coords[t[:, j]]) / 2
            np.testing.assert_allclose(x, coords[mid], atol=6e-6, rtol=0)
            val = np.zeros((len(mid), 3))
            for edge in (i, j):
                vertex = t[:, edge]
                W, _ = it._rpi(vertex, x[:, None], it.pmax)
                val += 0.5 * np.einsum("ni,nij->nj", W[:, 0], u[it.patch[vertex]])
            dest[mid] = val
            seen[mid] = True
    if not seen.all() or not np.isfinite(dest).all():
        raise ValueError("incomplete C3D10 interpolation")
    return dest


def pressure_load(disc, pressures):
    # The two press discs are outside the camera and rib morph bands.
    # Identify facets in the bottom plane, integrate on actual design coordinates.
    mesh = disc.mesh
    h = Housing()
    h.mesh = Mesh(mesh.nodes - [0., 0., mesh.nodes[:, 2].min()], mesh.elems.copy())
    f = np.zeros_like(mesh.nodes)
    for k, pressure in enumerate(pressures):
        faces = h.load_facets(k)
        X = mesh.nodes[faces]
        area = np.cross(X[:, 1]-X[:, 0], X[:, 2]-X[:, 0])/2
        if len(faces) == 0 or np.any(area[:, 2] >= 0):
            raise ValueError("bad pressure surface")
        load = disc.traction_load(faces, lambda x, normal: -pressure*normal, n_gauss=3)
        np.testing.assert_allclose(load.sum(axis=0), -pressure*area.sum(axis=0), atol=1e-8)
        f += load
    return f.ravel()


def solve(example, coords, tets, tags, mu, free):
    n = int(tets[:, :4].max()) + 1
    mesh = Mesh(coords[:n], tets[:, :4].copy())
    if not np.array_equal(mesh.elems, tets[:, :4]) or np.any(mesh.signed_volumes() <= 0):
        raise ValueError("invalid test geometry")
    it = CHiDeNN(mesh, **SETTINGS)
    if example == "E8":
        c = ChipPackage()
        if set(tags) != {SUB, DIE, EMC}:
            raise ValueError("materials")
        E = np.array([0, mu[2], c.E_nom[DIE], mu[4]])[tags]
        alpha = np.array([0, mu[3], c.a_nom[DIE], mu[5]])[tags]
        nu = np.array([0, c.nu[SUB], c.nu[DIE], c.nu[EMC]])[tags]
        K, f = thermal_system(it, E, nu, c.dT*alpha)
        np.testing.assert_allclose(f.reshape(-1,3).sum(0), 0., atol=1e-7)
    elif example == "E9":
        d = Discretization(it, LinearElastic(mu[3], Housing().nu), quad_degree=DEGREE)
        f = pressure_load(d, mu[4:6])
        K = d.linear_stiffness()
    else:
        raise ValueError(example)
    # Kronecker constraints on independent vertices. No reference displacement enters.
    active = free[free < 3*n]
    u = np.zeros(3*n)
    mat = K[active][:, active].tocsc()
    u[active] = spsolve(mat, f[active], permc_spec="MMD_AT_PLUS_A")
    residual = np.linalg.norm((K @ u - f)[active])/np.linalg.norm(f[active])
    if not residual < 1e-6:
        raise ValueError(f"relative residual {residual}")
    full = sample_c3d10(it, u.reshape(-1,3), coords, tets).ravel()
    fixed = np.setdiff1d(np.arange(len(full)), free)
    return full[free], dict(vertices=n, active=len(active), residual=float(residual),
                            fixed_trace_max_mm=float(np.max(np.abs(full[fixed]))),
                            force_N=f.reshape(-1, 3).sum(0).tolist())
