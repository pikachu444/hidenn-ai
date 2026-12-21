"""Quarter model of a molded flip-chip package for thermal warpage.

Layers (z up): organic substrate [0, t_sub], silicon die on the substrate
(|x|, |y| < w) with height t_die, epoxy mold compound (EMC) around the die and
over it up to t_mold above the die top. The model is a quarter
(x, y >= 0) with symmetry planes x = 0 and y = 0.

The OCC model is a 2 x 2 x 3 grid of boxes fused conformally, so the die edge
(x = w, y = w) and the die-top plane (z = t_sub + t_die) are mesh interfaces
everywhere. A piecewise-linear map of x, y and z then changes the die size
and the mold cap thickness without remeshing; every element stays inside one
block, so the map is affine per element and TET10 mid-nodes stay mid-edge.

Material data are typical datasheet values (MPa, 1/K); dT = -150 K is the
cool-down from a 175 C mold cure to room temperature.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from ..mesh import Mesh
from ..mesh_io import gmsh_mesh

SUB, DIE, EMC = 1, 2, 3
MATERIAL_NAMES = {SUB: "substrate", DIE: "die", EMC: "mold"}


@dataclass
class ChipPackage:
    L: float = 10.0          # half package size (mm)
    t_sub: float = 0.4
    t_die: float = 0.3
    w0: float = 4.5          # reference die half-width
    tm0: float = 0.4         # reference mold cap thickness over the die
    h: float = 0.6           # target element size
    dT: float = -150.0
    nu: dict = field(default_factory=lambda: {SUB: 0.3, DIE: 0.28, EMC: 0.3})
    E_nom: dict = field(default_factory=lambda: {SUB: 25e3, DIE: 130e3, EMC: 20e3})
    a_nom: dict = field(default_factory=lambda: {SUB: 15e-6, DIE: 2.6e-6, EMC: 10e-6})

    # ------------------------------------------------------------------ mesh
    def build_mesh(self) -> Mesh:
        xs = [0.0, self.w0, self.L]
        zs = [0.0, self.t_sub, self.t_sub + self.t_die, self.t_sub + self.t_die + self.tm0]
        blocks = []

        def build(gmsh):
            occ = gmsh.model.occ
            for k in range(3):
                for j in range(2):
                    for i in range(2):
                        tag = occ.addBox(xs[i], xs[j], zs[k], xs[i + 1] - xs[i],
                                         xs[j + 1] - xs[j], zs[k + 1] - zs[k])
                        blocks.append((tag, i, j, k))
            occ.fragment([(3, b[0]) for b in blocks], [])

        mesh = gmsh_mesh(build, self.h, dim=3, order=1,
                         options={"Mesh.Algorithm3D": 1, "Mesh.Optimize": 1})
        # material by element centroid (robust to OCC tag renumbering)
        c = mesh.nodes[mesh.elems].mean(1)
        mat = np.full(mesh.n_elems, EMC)
        mat[c[:, 2] < self.t_sub] = SUB
        mat[(c[:, 2] > self.t_sub) & (c[:, 2] < self.t_sub + self.t_die)
            & (c[:, 0] < self.w0) & (c[:, 1] < self.w0)] = DIE
        mesh.elem_tags = mat
        self.mesh = mesh
        return mesh

    def hex_mesh(self, h: float | None = None, n_z: tuple | None = None):
        """Structured all-hexahedral mesh of the nominal package (2 x 2 x 3 blocks).

        In-plane cells of size about h, graded per block so that the die edge
        is a grid line; ``n_z`` element layers in substrate, die and mold cap
        (default: about h / 2 thick). Returns a HexMesh whose ``material``
        attribute holds SUB/DIE/EMC per element.
        """
        from ..hexmesh import Footprint, layered_hex
        h = h or self.h
        xs = np.concatenate([np.linspace(0, self.w0, max(1, round(self.w0 / h)) + 1),
                             np.linspace(self.w0, self.L, max(1, round((self.L - self.w0) / h)) + 1)[1:]])
        n = len(xs)
        X, Y = np.meshgrid(xs, xs)
        nodes = np.column_stack([X.ravel(), Y.ravel()])
        quads = np.array([[j * n + i, j * n + i + 1, (j + 1) * n + i + 1, (j + 1) * n + i]
                          for j in range(n - 1) for i in range(n - 1)])
        c = nodes[quads].mean(axis=1)
        region = ((c[:, 0] < self.w0) & (c[:, 1] < self.w0)).astype(int)        # 1 = under the die
        levels = [0.0, self.t_sub, self.t_sub + self.t_die, self.t_sub + self.t_die + self.tm0]
        n_z = n_z or tuple(max(1, round((b - a) / (h / 2))) for a, b in zip(levels[:-1], levels[1:]))
        hm = layered_hex(Footprint(nodes, quads, region), levels, list(n_z), lambda r, b: True)
        mat = np.full(len(hm.hex8), EMC)
        mat[hm.band == 0] = SUB
        mat[(hm.band == 1) & (hm.region == 1)] = DIE
        hm.material = mat
        return hm

    # --------------------------------------------------------------- morphing
    def morph(self, X: np.ndarray, w: float, tm: float) -> np.ndarray:
        """Map reference coordinates to die half-width w and mold cap tm."""
        Y = X.copy()
        for d in (0, 1):
            x = X[:, d]
            Y[:, d] = np.where(x <= self.w0, x * w / self.w0,
                               w + (x - self.w0) * (self.L - w) / (self.L - self.w0))
        zt = self.t_sub + self.t_die
        z = X[:, 2]
        Y[:, 2] = np.where(z <= zt, z, zt + (z - zt) * tm / self.tm0)
        return Y

    # ------------------------------------------------------------------- BCs
    def symmetry_dofs(self, nodes: np.ndarray) -> np.ndarray:
        """Fixed dofs: ux on x = 0, uy on y = 0, uz at the bottom centre."""
        tol = 1e-8
        fx = np.where(np.abs(nodes[:, 0]) < tol)[0] * 3
        fy = np.where(np.abs(nodes[:, 1]) < tol)[0] * 3 + 1
        c = np.where(np.linalg.norm(nodes, axis=1) < tol)[0]
        assert len(c) == 1, "no node at the bottom centre"
        return np.unique(np.concatenate([fx, fy, 3 * c + 2]))

    def warpage_nodes(self, nodes: np.ndarray) -> tuple[int, int]:
        """(centre, corner) nodes on the substrate bottom."""
        c = int(np.argmin(np.linalg.norm(nodes, axis=1)))
        k = int(np.argmin(np.linalg.norm(nodes - np.array([self.L, self.L, 0.0]), axis=1)))
        return c, k

    # ------------------------------------------------------ parametric family
    PARAMS = ("die_half_width", "mold_cap", "E_sub", "alpha_sub", "E_mold", "alpha_mold")

    def default_dims(self, n_geo: int = 5, n_aff: int = 5):
        from ..tdgen.pgd import ParamDim
        return [ParamDim("die_half_width", 3.0, 6.0, n_geo, geometric=True),
                ParamDim("mold_cap", 0.2, 0.6, n_geo, geometric=True),
                ParamDim("E_sub", 15e3, 35e3, n_aff),
                ParamDim("alpha_sub", 12e-6, 18e-6, n_aff),
                ParamDim("E_mold", 10e3, 30e3, n_aff),
                ParamDim("alpha_mold", 6e-6, 14e-6, n_aff)]

    def discretization(self, w: float, tm: float):
        from ..interp.fem import QuadraticFEM
        from ..materials import LinearElastic
        from ..mechanics import Discretization
        m = Mesh(self.morph(self.mesh.nodes, w, tm), self.mesh.elems.copy())
        m.elem_tags = self.mesh.elem_tags
        return Discretization(QuadraticFEM(m), LinearElastic(1.0, 0.3), quad_degree=2)

    def free_dofs(self) -> np.ndarray:
        from ..interp.fem import QuadraticFEM
        nodes = QuadraticFEM(self.mesh).nodes
        fix = self.symmetry_dofs(nodes)
        return np.setdiff1d(np.arange(3 * len(nodes)), fix)

    def material_blocks(self, w: float, tm: float):
        """Unit-modulus stiffness and unit-modulus, unit-expansion thermal load
        (eigenstrain dT * I) per material at geometry (w, tm), full dofs."""
        disc = self.discretization(w, tm)
        tags = self.mesh.elem_tags
        nu = np.array([self.nu[k] for k in tags])
        Ks, fs = {}, {}
        for k in (SUB, DIE, EMC):
            E = (tags == k).astype(float)
            Ks[k] = disc.linear_stiffness(E, nu)
            eps = (E * self.dT)[:, None, None] * np.eye(3)[None]
            fs[k] = disc.eigenstrain_load(eps, E, nu).ravel()
        return Ks, fs

    def assemble(self, mu):
        """Full-order K, f on the free dofs at one parameter point (PARAMS order)."""
        w, tm, Es, a_s, Em, a_m = mu
        Ks, fs = self.material_blocks(w, tm)
        free = self.free_dofs()
        Ed, ad = self.E_nom[DIE], self.a_nom[DIE]
        K = Es * Ks[SUB] + Ed * Ks[DIE] + Em * Ks[EMC]
        f = Es * a_s * fs[SUB] + Ed * ad * fs[DIE] + Em * a_m * fs[EMC]
        return K[free][:, free].tocsr(), f[free]

    def family(self, dims=None, verbose: bool = True):
        """SeparatedFamily for the PGD solver (geometric grid tabulated by morphing)."""
        import time
        from ..tdgen.pgd import SeparatedFamily, TabulatedTerm
        dims = dims or self.default_dims()
        gw, gt = dims[0], dims[1]
        free = self.free_dofs()
        K = {k: [] for k in (SUB, DIE, EMC)}
        f = {k: [] for k in (SUB, DIE, EMC)}
        t0 = time.perf_counter()
        for w in gw.nodes:
            for tm in gt.nodes:
                Ks, fs = self.material_blocks(w, tm)
                for k in (SUB, DIE, EMC):
                    K[k].append(Ks[k][free][:, free].tocsr())
                    f[k].append(fs[k][free])
        self.t_tabulate = time.perf_counter() - t0
        if verbose:
            print(f"  tabulated {gw.n * gt.n} geometries in {self.t_tabulate:.0f}s", flush=True)
        Ed, ad = self.E_nom[DIE], self.a_nom[DIE]
        aff = dims[2:]
        one = [np.ones(d.n) for d in aff]

        def vec(**over):
            v = list(one)
            for name, val in over.items():
                v[[d.name for d in aff].index(name)] = val
            return v

        nodes = {d.name: d.nodes for d in aff}
        K_terms = [TabulatedTerm(K[SUB]), TabulatedTerm([Ed * M for M in K[DIE]]), TabulatedTerm(K[EMC])]
        a = [vec(E_sub=nodes["E_sub"]), vec(), vec(E_mold=nodes["E_mold"])]
        f_terms = [np.stack(f[SUB]), Ed * ad * np.stack(f[DIE]), np.stack(f[EMC])]
        b = [vec(E_sub=nodes["E_sub"], alpha_sub=nodes["alpha_sub"]), vec(),
             vec(E_mold=nodes["E_mold"], alpha_mold=nodes["alpha_mold"])]
        return SeparatedFamily(dims, K_terms, a, f_terms, b)

    def calculix_solve(self, mu, workdir, nt: int = 2):
        """Independent reference: CalculiX C3D10 with per-material elasticity,
        *EXPANSION and a uniform *TEMPERATURE step on the morphed mesh.
        Returns the displacement on this model's free dofs and the wall time."""
        from ..interp.fem import QuadraticFEM
        from ..references import calculix
        w, tm, Es, a_s, Em, a_m = mu
        m = Mesh(self.morph(self.mesh.nodes, w, tm), self.mesh.elems.copy())
        q = QuadraticFEM(m)
        fix = self.symmetry_dofs(q.nodes)
        fixed = {c: fix[fix % 3 == c] // 3 for c in range(3)}
        E = {SUB: Es, DIE: self.E_nom[DIE], EMC: Em}
        a = {SUB: a_s, DIE: self.a_nom[DIE], EMC: a_m}
        mats = [(MATERIAL_NAMES[k].upper(), np.where(self.mesh.elem_tags == k)[0], E[k], self.nu[k], a[k])
                for k in (SUB, DIE, EMC)]
        u, t = calculix.solve(workdir, q.nodes, q.conn_q, "C3D10", 0, 0, fixed, None, nt=nt,
                              materials=mats, dT=self.dT)
        return u.ravel()[self.free_dofs()], t
