"""Mobile-device rear housing segment: floor, perimeter wall, two ribs,
four screw bosses and a camera opening.

Load case: a press test, uniform pressure on a disc of radius r_load on the
outer (bottom) face, housing held at the four screw holes. Design
variables are shape parameters realised by harmonic mesh morphing
(:mod:`hidennbench.morph`): floor thickness, rib height and camera-opening
width, plus the Young's modulus (affine, enters as 1/E in the response).
Units: mm, MPa (N/mm^2), N.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..mesh import Mesh
from ..mesh_io import gmsh_mesh
from ..morph import Morpher


@dataclass
class Housing:
    W: float = 60.0
    H: float = 40.0
    t0: float = 1.0            # floor thickness (reference)
    tw: float = 1.2            # wall thickness
    hw: float = 6.0            # wall height (from z = 0)
    rib_x: tuple = (20.0, 40.0)
    rib_t: float = 0.8
    hr0: float = 2.5           # rib height above the floor (reference)
    boss_xy: tuple = ((6.0, 6.0), (54.0, 6.0), (6.0, 34.0), (54.0, 34.0))
    boss_r: float = 2.5
    hole_r: float = 1.0
    boss_h: float = 5.0
    cam_x: tuple = (44.0, 52.0)   # opening x-range (width 8 = reference)
    cam_y: tuple = (22.0, 28.0)
    blend: float = 3.0         # width of the linear blend of the box maps
    load_c: tuple = (30.0, 20.0)
    load_c2: tuple = (48.0, 12.0)
    r_load: float = 5.0
    pressure: float = 1.0      # MPa on the disc (~79 N)
    h: float = 1.6
    nu: float = 0.38           # PC/ABS
    E_nom: float = 2400.0

    def build_mesh(self) -> Mesh:
        s = self

        def build(gmsh):
            occ = gmsh.model.occ
            floor = occ.addBox(0, 0, 0, s.W, s.H, s.t0)
            outer = occ.addBox(0, 0, 0, s.W, s.H, s.hw)
            inner = occ.addBox(s.tw, s.tw, 0, s.W - 2 * s.tw, s.H - 2 * s.tw, s.hw)
            wall, _ = occ.cut([(3, outer)], [(3, inner)])
            ribs = [occ.addBox(x - s.rib_t / 2, s.tw, s.t0, s.rib_t, s.H - 2 * s.tw, s.hr0) for x in s.rib_x]
            bosses = [occ.addCylinder(x, y, s.t0, 0, 0, s.boss_h, s.boss_r) for x, y in s.boss_xy]
            body, _ = occ.fuse([(3, floor)], wall + [(3, r) for r in ribs] + [(3, b) for b in bosses])
            holes = [occ.addCylinder(x, y, -1, 0, 0, s.boss_h + s.t0 + 2, s.hole_r) for x, y in s.boss_xy]
            cam = occ.addBox(s.cam_x[0], s.cam_y[0], -1, s.cam_x[1] - s.cam_x[0], s.cam_y[1] - s.cam_y[0], s.t0 + 2)
            occ.cut(body, [(3, hh) for hh in holes] + [(3, cam)])

        self.mesh = gmsh_mesh(build, self.h, dim=3, order=1,
                              options={"Mesh.Algorithm3D": 1, "Mesh.Optimize": 1,
                                       "Mesh.MeshSizeFromCurvature": 12})
        return self.mesh

    def tet_mesh(self, h: float, order: int = 1):
        """Free tetrahedral mesh (gmsh) of the nominal housing with the press-disc
        outlines imprinted on the bottom face. Returns (nodes, elems) with gmsh
        node order converted to CalculiX order (identical for TET4/TET10 except
        mid-edge nodes reordered and checked)."""
        import tempfile
        from pathlib import Path

        import gmsh
        import meshio
        s = self
        gmsh.initialize()
        try:
            gmsh.option.setNumber("General.Terminal", 0)
            occ = gmsh.model.occ
            floor = occ.addBox(0, 0, 0, s.W, s.H, s.t0)
            outer = occ.addBox(0, 0, 0, s.W, s.H, s.hw)
            inner = occ.addBox(s.tw, s.tw, 0, s.W - 2 * s.tw, s.H - 2 * s.tw, s.hw)
            wall, _ = occ.cut([(3, outer)], [(3, inner)])
            ribs = [occ.addBox(x - s.rib_t / 2, s.tw, s.t0, s.rib_t, s.H - 2 * s.tw, s.hr0) for x in s.rib_x]
            bosses = [occ.addCylinder(x, y, s.t0, 0, 0, s.boss_h, s.boss_r) for x, y in s.boss_xy]
            body, _ = occ.fuse([(3, floor)], wall + [(3, r) for r in ribs] + [(3, b) for b in bosses])
            holes = [occ.addCylinder(x, y, -1, 0, 0, s.boss_h + s.t0 + 2, s.hole_r) for x, y in s.boss_xy]
            cam = occ.addBox(s.cam_x[0], s.cam_y[0], -1, s.cam_x[1] - s.cam_x[0], s.cam_y[1] - s.cam_y[0], s.t0 + 2)
            body, _ = occ.cut(body, [(3, hh) for hh in holes] + [(3, cam)])
            discs = [(2, occ.addDisk(cx, cy, 0, r, r)) for (cx, cy), r in s.load_discs()]
            occ.fragment(body, discs)
            occ.synchronize()
            gmsh.option.setNumber("Mesh.MeshSizeMax", h)
            gmsh.option.setNumber("Mesh.MeshSizeMin", 0.2 * h)
            gmsh.option.setNumber("Mesh.MeshSizeFromCurvature", 12)
            gmsh.option.setNumber("Mesh.Algorithm3D", 1)
            gmsh.option.setNumber("Mesh.Optimize", 1)
            gmsh.model.mesh.generate(3)
            gmsh.model.mesh.setOrder(order)
            if order == 2:
                gmsh.model.mesh.optimize("HighOrder")
            with tempfile.TemporaryDirectory() as td:
                f = str(Path(td) / "m.msh")
                gmsh.option.setNumber("Mesh.SaveAll", 0)
                gmsh.write(f)
                mm = meshio.read(f)
        finally:
            gmsh.finalize()
        key = "tetra" if order == 1 else "tetra10"
        elems = np.vstack([c.data for c in mm.cells if c.type == key])
        used = np.unique(elems)
        remap = -np.ones(len(mm.points), np.int64)
        remap[used] = np.arange(len(used))
        elems = remap[elems]
        X = mm.points[used]
        if order == 2:                       # reorder mid-edge nodes to CalculiX C3D10
            want = [(0, 1), (1, 2), (2, 0), (0, 3), (1, 3), (2, 3)]
            sample = elems[:min(200, len(elems))]
            slot = {}
            for j, (a, b) in enumerate(want):       # nearest mid-edge slot (curved boundary edges allowed)
                mid = 0.5 * (X[sample[:, a]] + X[sample[:, b]])
                d = [np.median(np.linalg.norm(X[sample[:, k]] - mid, axis=1)) for k in range(4, 10)]
                slot[j] = 4 + int(np.argmin(d))
            elems = elems[:, [0, 1, 2, 3] + [slot[j] for j in range(6)]]
            mid = 0.5 * (X[elems[:, [0, 1, 2, 0, 1, 2]]] + X[elems[:, [1, 2, 0, 3, 3, 3]]])
            assert np.median(np.abs(X[elems[:, 4:]] - mid)) < 1e-6 * h, "unexpected TET10 node order"
        return X, elems

    # Footprint regions of the 2.5D hexahedral mesh (see hex_mesh)
    FLOOR, WALL, RIB, BOSS = 0, 1, 2, 3

    def load_discs(self):
        """Centres and radii of the two press discs (bottom face, z = 0)."""
        return [(self.load_c, self.r_load), (self.load_c2, 4.0)]

    def hex_mesh(self, h: float | None = None, layer_h: float | None = None, embed_loads: bool = True):
        """All-hexahedral mesh of the nominal housing by layered extrusion.

        Every feature is a prism along z: the floor (0..t0), the perimeter
        wall (0..hw), the ribs (0..t0+hr0) and the bosses (0..t0+boss_h).
        The footprint is meshed once with quads respecting all outlines, then
        extruded band by band (:func:`hidennbench.hexmesh.layered_hex`).
        With ``embed_loads`` the press-disc outlines are mesh lines, so the
        loaded area is the same on every mesh.
        """
        from ..hexmesh import layered_hex, quad_footprint
        s, h = self, h or self.h
        layer_h = layer_h or h / 2

        def build(gmsh):
            occ = gmsh.model.occ
            base = occ.addRectangle(0, 0, 0, s.W, s.H)
            holes = [(2, occ.addDisk(x, y, 0, s.hole_r, s.hole_r)) for x, y in s.boss_xy]
            cam = (2, occ.addRectangle(s.cam_x[0], s.cam_y[0], 0, s.cam_x[1] - s.cam_x[0], s.cam_y[1] - s.cam_y[0]))
            body, _ = occ.cut([(2, base)], holes + [cam])
            inner = occ.addRectangle(s.tw, s.tw, 0, s.W - 2 * s.tw, s.H - 2 * s.tw)
            ribs = [(2, occ.addRectangle(x - s.rib_t / 2, s.tw, 0, s.rib_t, s.H - 2 * s.tw)) for x in s.rib_x]
            bosses = [(2, occ.addDisk(x, y, 0, s.boss_r, s.boss_r)) for x, y in s.boss_xy]
            loads = [(2, occ.addDisk(cx, cy, 0, r, r)) for (cx, cy), r in s.load_discs()] if embed_loads else []
            occ.fragment(body, [(2, inner)] + ribs + bosses + loads)
            occ.synchronize()
            # drop pieces that fill the holes (the fragment re-creates them from the boss disks)
            # (identified by bounding box: a centroid can lie outside a ring-shaped face)
            for d, t in gmsh.model.getEntities(2):
                x0, y0, _, x1, y1, _ = occ.getBoundingBox(d, t)
                inside_hole = any(x0 > x - 1.01 * s.hole_r and x1 < x + 1.01 * s.hole_r and
                                  y0 > y - 1.01 * s.hole_r and y1 < y + 1.01 * s.hole_r for x, y in s.boss_xy)
                inside_cam = (x0 > s.cam_x[0] - 1e-6 and x1 < s.cam_x[1] + 1e-6 and
                              y0 > s.cam_y[0] - 1e-6 and y1 < s.cam_y[1] + 1e-6)
                if inside_hole or inside_cam:
                    occ.remove([(d, t)], recursive=True)

        def region_of(c):
            x, y = c
            if min(x, y, s.W - x, s.H - y) < s.tw:
                return s.WALL
            if any(abs(x - xr) < s.rib_t / 2 for xr in s.rib_x):
                return s.RIB
            if any(np.hypot(x - bx, y - by) < s.boss_r for bx, by in s.boss_xy):
                return s.BOSS
            return s.FLOOR

        fp = quad_footprint(build, h, region_of)
        top = {s.FLOOR: s.t0, s.WALL: s.hw, s.RIB: s.t0 + s.hr0, s.BOSS: s.t0 + s.boss_h}
        levels = sorted(set(top.values()) | {0.0})
        n_layers = [max(1, int(round((b - a) / layer_h))) for a, b in zip(levels[:-1], levels[1:])]
        return layered_hex(fp, levels, n_layers, lambda r, b: top[r] >= levels[b + 1] - 1e-12)

    # --------------------------------------------------------------- facets
    def _facets(self):
        m = self.mesh
        F = m.boundary_facets()
        P = m.nodes[F]
        n = np.cross(P[:, 1] - P[:, 0], P[:, 2] - P[:, 0])
        n /= np.linalg.norm(n, axis=1)[:, None]
        return F, P.mean(1), n

    def _nodes_where(self, sel):
        F, c, n = self._facets()
        return np.unique(F[sel(c, n)])

    def boss_hole_nodes(self):
        def sel(c, n):
            r = np.min([np.hypot(c[:, 0] - x, c[:, 1] - y) for x, y in self.boss_xy], axis=0)
            return (r < self.hole_r + 0.05) & (np.abs(n[:, 2]) < 0.5)
        return self._nodes_where(sel)

    def load_facets(self, which: int = 0):
        """Bottom-face facets in the press disc: 0 = centre, 1 = near the opening."""
        F, c, n = self._facets()
        cx, cy = (self.load_c, self.load_c2)[which]
        r = self.r_load if which == 0 else 4.0
        sel = (n[:, 2] < -0.99) & (np.abs(c[:, 2]) < 1e-6) & (np.hypot(c[:, 0] - cx, c[:, 1] - cy) < r)
        return F[sel]

    # ------------------------------------------------------------- morphing
    def morpher(self) -> Morpher:
        """Box maps (see hidennbench.morph). Per unit parameter change:

        floor_t: z' = z - (1 - z/t0) for z < t0 (bottom face moves down, floor
                 top fixed); det = 1 + dt/t0.
        rib_h:   inside the rib bands, z' = z + psi(z) with psi = 0 at the floor
                 top, 1 at the rib top, 0 at the wall top, linear in between;
                 blended to 0 over `blend` in x. Wall faces stay planar.
        cam_w:   in the opening band, x' = x + s(x) with s = -1/2 at the left
                 face, +1/2 at the right face, 0 at the neighbouring rib and
                 wall faces; blended to 0 over `blend` in y.
        """
        s = self

        def floor_t(X):
            D = np.zeros_like(X)
            z = X[:, 2]
            D[:, 2] = np.where(z < s.t0, -(1 - z / s.t0), 0.0)
            return D

        def ramp(v, a, b):          # 1 inside [a, b], linear to 0 over blend
            return np.clip(np.minimum(v - (a - s.blend), (b + s.blend) - v) / s.blend, 0.0, 1.0)

        def rib_h(X):
            D = np.zeros_like(X)
            z = X[:, 2]
            zt = s.t0 + s.hr0
            psi = np.interp(z, [s.t0, zt, s.hw], [0.0, 1.0, 0.0], left=0.0, right=0.0)
            chi = np.max([ramp(X[:, 0], x - s.rib_t / 2, x + s.rib_t / 2) for x in s.rib_x], axis=0)
            D[:, 2] = psi * chi
            return D

        def cam_w(X):
            D = np.zeros_like(X)
            x0 = max(r for r in s.rib_x if r < s.cam_x[0]) + s.rib_t / 2
            x1 = s.W - s.tw
            sx = np.interp(X[:, 0], [x0, s.cam_x[0], s.cam_x[1], x1], [0.0, -0.5, 0.5, 0.0], left=0.0, right=0.0)
            D[:, 0] = sx * ramp(X[:, 1], *s.cam_y)
            return D

        theta0 = [s.t0, s.hr0, s.cam_x[1] - s.cam_x[0]]
        return Morpher(self.mesh, [floor_t, rib_h, cam_w], theta0)

    # ------------------------------------------------------ parametric family
    PARAMS = ("floor_t", "rib_h", "cam_w", "E", "p_centre", "p_side")

    def default_dims(self, n_geo: int = 4, n_aff: int = 4):
        from ..tdgen.pgd import ParamDim
        return [ParamDim("floor_t", 0.7, 1.3, n_geo, geometric=True),
                ParamDim("rib_h", 1.0, 4.0, n_geo, geometric=True),
                ParamDim("cam_w", 5.0, 11.0, n_geo, geometric=True),
                ParamDim("E", 1800.0, 3000.0, n_aff),
                ParamDim("p_centre", 0.0, 1.0, n_aff),
                ParamDim("p_side", 0.0, 1.0, n_aff)]

    def setup(self):
        from ..interp.fem import QuadraticFEM
        self._morpher = self.morpher()
        self._q = QuadraticFEM(self.mesh)
        fix = self.boss_hole_nodes()
        # TET10 mid-nodes on the hole surface: both edge ends on the hole
        conn = self._q.conn_q
        on = np.zeros(self._q.n_nodes, bool)
        on[fix] = True
        from ..simplex import edges_of
        for k, (a, b) in enumerate(edges_of(3)):
            both = on[conn[:, a]] & on[conn[:, b]]
            on[conn[both, 4 + k]] = True
        fixed_nodes = np.where(on)[0]
        self.fixed = np.sort(np.concatenate([3 * fixed_nodes + c for c in range(3)]))
        self.free = np.setdiff1d(np.arange(3 * self._q.n_nodes), self.fixed)
        return self

    def blocks(self, theta_geo):
        """Unit-modulus stiffness and the two unit-pressure loads (free dofs)."""
        from ..interp.fem import QuadraticFEM
        from ..materials import LinearElastic
        from ..mechanics import Discretization
        m = Mesh(self._morpher.nodes(theta_geo), self.mesh.elems.copy())
        disc = Discretization(QuadraticFEM(m), LinearElastic(1.0, self.nu), quad_degree=2)
        K = disc.linear_stiffness(np.ones(m.n_elems), np.full(m.n_elems, self.nu))
        loads = []
        for which in (0, 1):
            F = self.load_facets(which)
            f = disc.traction_load(F, lambda x, n: np.tile([0.0, 0.0, 1.0], (len(x), 1)), n_gauss=3)
            loads.append(np.asarray(f).ravel()[self.free])
        return K[self.free][:, self.free].tocsr(), loads

    def assemble(self, mu):
        K, (f1, f2) = self.blocks(mu[:3])
        return mu[3] * K, mu[4] * f1 + mu[5] * f2

    def structural_pattern(self):
        """Sparsity pattern of the TET10 stiffness on the free dofs (all
        element couplings, independent of the geometry)."""
        import scipy.sparse as sp
        conn = self._q.conn_q
        dofs = (3 * conn[:, :, None] + np.arange(3)).reshape(len(conn), -1)
        n = 3 * self._q.n_nodes
        r = np.repeat(dofs, dofs.shape[1], axis=1).ravel()
        c = np.tile(dofs, (1, dofs.shape[1])).ravel()
        P = sp.csr_matrix((np.ones(len(r), np.float32), (r, c)), shape=(n, n))
        return P[self.free][:, self.free]

    def family(self, dims=None, dtype=np.float32, verbose: bool = True):
        import itertools
        import time
        from ..tdgen.pgd import SeparatedFamily, TabulatedTerm
        dims = dims or self.default_dims()
        grid = list(itertools.product(*[d.nodes for d in dims[:3]]))
        f1 = np.zeros((len(grid), len(self.free)))
        f2 = np.zeros_like(f1)
        t0 = time.perf_counter()

        def mats():
            for g, th in enumerate(grid):
                K, (a, b) = self.blocks(th)
                f1[g], f2[g] = a, b
                yield K

        term = TabulatedTerm.streamed(self.structural_pattern(), mats(), len(grid), dtype)
        self.t_tabulate = time.perf_counter() - t0
        if verbose:
            print(f"  tabulated {len(grid)} geometries in {self.t_tabulate:.0f}s", flush=True)
        one = [np.ones(d.n) for d in dims[3:]]
        E, pc, ps = (d.nodes for d in dims[3:])
        a = [[E, one[1], one[2]]]
        b = [[one[0], pc, one[2]], [one[0], one[1], ps]]
        return SeparatedFamily(dims, [term], a, [f1, f2], b)

    def calculix_solve(self, mu, workdir, nt: int = 2):
        """Independent reference: CalculiX C3D10 on the morphed mesh, screw holes
        fixed, press loads as element-face pressures (*DLOAD)."""
        from ..interp.fem import QuadraticFEM
        from ..references import calculix
        m = Mesh(self._morpher.nodes(mu[:3]), self.mesh.elems.copy())
        q = QuadraticFEM(m)
        fixed = {c: self.fixed[self.fixed % 3 == c] // 3 for c in range(3)}
        dl = []
        for which, pr in ((0, mu[4]), (1, mu[5])):
            F = self.load_facets(which)
            eids = self.mesh.element_of_facets(F)
            dl.append((eids, calculix.tet_faces_of(self.mesh.elems, eids, F), pr))
        u, t = calculix.solve(workdir, q.nodes, q.conn_q, "C3D10", mu[3], self.nu, fixed, None, nt=nt, dloads=dl)
        return u.ravel()[self.free], t
