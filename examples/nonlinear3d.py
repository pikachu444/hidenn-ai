"""Nonlinear Cook beam and E10 housing, mm, N, s. Run from repository root."""

import argparse
import json
import os
import subprocess
from pathlib import Path
from time import perf_counter

import numpy as np

from hidennbench import CHiDeNN, Mesh
from hidennbench.materials import NeoHookeanUncoupled
from hidennbench.references import calculix

ROOT = Path(__file__).resolve().parents[1]
WORK = Path(os.environ.get("HIDENN_WORK_DIR", ROOT / "work")) / "nl"
OUT = ROOT / "reports/nonlinear"
# Fig. 25: upper right rim on the near surface. Angle and density not tabulated.
PROBE = np.array([200 + 100 * np.cos(np.deg2rad(70)), 500 + 100 * np.sin(np.deg2rad(70)), 100.0])
RHO = 1.0e-9
C10, D1 = 0.961538, 0.48


def cook_mesh(h, order=1):
    import gmsh

    gmsh.initialize()
    try:
        gmsh.option.setNumber("General.Terminal", 0)
        occ = gmsh.model.occ
        v = [occ.addPoint(x, y, 0) for x, y in [(0, 0), (500, 500), (500, 700), (0, 700)]]
        edges = [occ.addLine(i, j) for i, j in zip(v, v[1:] + v[:1])]
        face = occ.addPlaneSurface([occ.addCurveLoop(edges)])
        hole = occ.addDisk(200, 500, 0, 100, 100)
        occ.rotate([(2, hole)], 200, 500, 0, 0, 0, 1, np.deg2rad(70))
        section, _ = occ.cut([(2, face)], [(2, hole)])
        occ.extrude(section, 0, 0, 100)
        occ.synchronize()
        for k in ("Min", "Max"):
            gmsh.option.setNumber("Mesh.MeshSize" + k, h)
        gmsh.model.mesh.generate(3)
        if order == 2:
            gmsh.model.mesh.setOrder(2)
            gmsh.model.mesh.optimize("HighOrder")
        tags, xyz, _ = gmsh.model.mesh.getNodes()
        n = 4 if order == 1 else 10
        raw = gmsh.model.mesh.getElementsByType(4 if n == 4 else 11)[1].reshape(-1, n)
        if order == 2:
            raw = raw[:, [0, 1, 2, 3, 4, 5, 6, 7, 9, 8]]
        used, idx = np.unique(raw, return_inverse=True)
        sort = tags.argsort()
        X = xyz.reshape(-1, 3)[sort[np.searchsorted(tags[sort], used)]]
        e = idx.reshape(-1, n)
        assert np.linalg.norm(X - PROBE, axis=1).min() < 1.0e-6
        return X, e
    finally:
        gmsh.finalize()


def run_ccx(folder, deck):
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "job.inp").write_text(deck)
    t = perf_counter()
    with (folder / "ccx.log").open("w") as log:
        subprocess.run(
            ["ccx", "-i", "job"],
            cwd=folder,
            check=True,
            stdout=log,
            stderr=subprocess.STDOUT,
            env=dict(PATH="/usr/bin:/bin", OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1"),
        )
    wall = perf_counter() - t
    if "Job finished" not in (folder / "ccx.log").read_text():
        raise RuntimeError(folder)
    return wall


def write_json(name, result):
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / (name + ".json")).write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(name, {k: v for k, v in result.items() if np.isscalar(v)}, flush=True)


def cook_ccx(h, order, steps=80):
    tag = f"cook_t{4 if order == 1 else 10}_{h:g}_{steps}"
    folder = WORK / tag
    folder.mkdir(parents=True, exist_ok=True)
    x, e = cook_mesh(h, order)
    tip = np.argmin(np.linalg.norm(x - PROBE, axis=1))
    left = np.where(x[:, 0] < 1e-6)[0]
    right = np.where(x[:, 0] > 500 - 1e-6)[0]
    near = np.where((e == tip).any(1))[0]
    print(tag, len(x), len(e), tip, near, flush=True)
    np.savez(folder / "mesh.npz", x=x, e=e)
    calculix.write_inp(
        folder / "base.inp",
        x,
        e,
        f"C3D{e.shape[1]}",
        0,
        0,
        {i: left for i in range(3)},
        None,
        material_cards=["*HYPERELASTIC, NEO HOOKE", f"{C10}, {D1}", "*DENSITY", str(RHO)],
    )
    base = (folder / "base.inp").read_text()
    head = base.split("*STEP")[0]
    bc = base[base.index("*BOUNDARY") : base.index("*NODE PRINT")]
    deck = [head.rstrip(), "*NSET,NSET=PROBE", str(tip + 1), "*NSET,NSET=RIGHT"]
    deck += [",".join(map(str, right[j : j + 16] + 1)) for j in range(0, len(right), 16)]
    deck += [
        "*ELSET,ELSET=NEAR",
        ",".join(map(str, near + 1)),
        "*AMPLITUDE,NAME=RAMP",
        "0.,0.,0.04,1.",
        "*STEP,NLGEOM,INC=1000",
        "*DYNAMIC,DIRECT,ALPHA=-0.05",
        f"{0.04 / steps:.12e},0.04",
        bc.rstrip(),
        "*BOUNDARY,AMPLITUDE=RAMP",
        "RIGHT,1,1,-1.",
        "*NODE PRINT,NSET=PROBE",
        "U",
        "*EL PRINT,ELSET=NEAR",
        "S",
        "*END STEP",
    ]
    wall = run_ccx(folder, "\n".join(deck) + "\n")
    print(tag, wall, flush=True)
    (folder / "wall.txt").write_text(str(wall))
    return folder


def vm(sig):
    dev = sig - np.trace(sig) * np.eye(3) / 3
    return float(np.sqrt(1.5 * np.sum(dev * dev)) * 1000)  # kPa


def cook_ch(h=17.7, steps=0):
    from hidennbench.solvers.neo3d import Neo3D

    with np.load(WORK / f"cook_t4_{h:g}_80/mesh.npz") as m:
        x, e = m["x"], m["e"]
    left = x[:, 0] < 1.0e-6
    right = x[:, 0] > 500 - 1.0e-6
    tip = np.argmin(np.linalg.norm(x - PROBE, axis=1))
    t = perf_counter()
    it = CHiDeNN(Mesh(x, e), 1, 1, 1, "patch")
    kernel = Neo3D(it, C10, D1, WORK, dynamic=True)
    mass = kernel.volume[:, None] * RHO
    # Patch-average stress at the rim using the same volume points as the force.
    near = np.where((e == tip).any(1))[0]
    bary = np.eye(4) / np.sqrt(5) + (1 - 1 / np.sqrt(5)) / 4
    pd = it.evaluate(near.repeat(4), np.tile(bary, (len(near), 1)))
    build = perf_counter() - t
    print("mass", kernel.mass_rule, kernel.row_min, mass.min(), build, flush=True)
    # Matrix-free power iteration for the constrained linearized dynamic system.
    v = np.random.default_rng(42).normal(size=x.shape)
    for _ in range(32):
        v[left] = 0
        v[right, 0] = 0
        v *= 1e-5 / np.linalg.norm(v)
        f = kernel.evaluate(v)[0]
        lam = (v * f).sum() / (mass * v * v).sum()
        v = f / mass
    crit = 2 / np.sqrt(lam)
    if not steps:
        steps = 80 * int(np.ceil(0.04 / (0.68 * crit * 80)))
    assert steps % 80 == 0
    dt = 0.04 / steps
    if dt > 0.8 * crit:
        raise ValueError("Unsafe time step")
    u = np.zeros_like(x)
    v = np.zeros_like(x)
    records = []
    jmin = 1.0
    print("dt", dt, steps, crit, perf_counter() - t, flush=True)
    for k in range(1, steps + 1):
        u += dt * v
        u[left] = 0
        u[right, 0] = -k / steps
        f, _energy, j = kernel.evaluate(u)
        jmin = min(jmin, j)
        v -= dt * f / mass
        v[left] = 0
        v[right, 0] = -25.0
        if k % (steps // 80) == 0:
            F = np.eye(3) + pd.gradient(u)
            J = np.linalg.det(F)
            B = F @ F.transpose(0, 2, 1)
            dev = B - np.eye(3) * np.trace(B, axis1=1, axis2=2)[:, None, None] / 3
            sigma = (
                2 * C10 * dev * J[:, None, None] ** (-5 / 3) + np.eye(3) * 2 * (J[:, None, None] - 1) / D1
            )
            records.append([k * dt, *u[tip].tolist(), vm(sigma.mean(0))])
            if k % (steps // 8) == 0:
                print(k, records[-1], jmin, perf_counter() - t, flush=True)
    stats = dict(
        h=h,
        steps=steps,
        dt_s=dt,
        critical_dt_s=crit,
        build_s=build,
        wall_s=perf_counter() - t,
        dof=x.size,
        n_elems=len(e),
        mass=kernel.mass_rule,
        min_J=jmin,
        monitor=records,
    )
    write_json(f"cook_ch_{steps}", stats)


def cook_read(folder):
    data = []
    with np.load(folder / "mesh.npz") as m:
        x, e = m["x"], m["e"]
    for line in (folder / "job.dat").read_text().splitlines():
        p = line.split()
        if line.strip().startswith("displacements"):
            data.append([float(p[-1]), [], []])
        elif len(p) == 4 and p[0].isdigit():
            data[-1][1] = list(map(float, p[1:]))
        elif len(p) == 8 and p[0].isdigit():
            data[-1][2].append(list(map(float, p[2:])))
    rec = []
    for t, u, stress in data:
        a, b, c, d, g, f = np.mean(stress, 0)
        rec.append([t, *u, vm(np.array([[a, d, g], [d, b, f], [g, f, c]]))])
    assert len(rec) == int(folder.name.split("_")[-1]) and np.isclose(rec[-1][0], 0.04)
    assert np.isfinite(rec).all() and len(rec[0]) == 5
    write_json(
        folder.name,
        dict(dof=x.size, n_elems=len(e), monitor=rec, wall_s=float((folder / "wall.txt").read_text())),
    )


def housing_ccx(h, order, steps=4):
    """Dead pressure on the reference face. Use consistent nodal loads including
    the quadratic face geometry. All computed displacements are from ccx.
    """
    import e10_element_study as model

    from hidennbench.simplex import simplex_rule

    tag = f"housing_t{4 if order == 1 else 10}_{h:g}"
    folder = WORK / tag
    folder.mkdir(exist_ok=True, parents=True)
    x, e, dl, _ = model.tet_model(h, order)
    print(tag, len(x), len(e), flush=True)
    f = np.zeros_like(x)
    bary, w = simplex_rule(2, 4)
    d = np.array([[-1.0, -1.0], [1.0, 0.0], [0.0, 1.0]])
    edge = {(0, 1): 4, (1, 2): 5, (0, 2): 6, (0, 3): 7, (1, 3): 8, (2, 3): 9}
    for rows, faces, p in dl:
        for row, face in zip(rows, faces):
            tri = list(calculix.TET_FACES[face - 1])
            pairs = [(0, 1), (1, 2), (2, 0)]
            slots = tri + [edge[tuple(sorted((tri[i], tri[j])))] for i, j in pairs] if order == 2 else tri
            nodes = e[row, slots]
            for l, wt in zip(bary, w):
                N, D = l, d
                if order == 2:
                    N = np.r_[l * (2 * l - 1), [4 * l[i] * l[j] for i, j in pairs]]
                    D = np.vstack(
                        ((4 * l - 1)[:, None] * d, [4 * (l[i] * d[j] + l[j] * d[i]) for i, j in pairs])
                    )
                f[nodes, 2] += p * N * abs(np.linalg.det(D.T @ x[nodes, :2])) * wt / 2
    mat = NeoHookeanUncoupled(model.E, model.S.nu)
    a, b = mat.constants()
    calculix.write_inp(
        folder / "base.inp",
        x,
        e,
        f"C3D{e.shape[1]}",
        0,
        0,
        model.fixed_nodes(x),
        f,
        material_cards=["*HYPERELASTIC, NEO HOOKE", f"{a:.12e}, {b:.12e}"],
        nlgeom=True,
        increments=steps,
    )
    deck = (folder / "base.inp").read_text()
    wall = run_ccx(folder, deck)
    dat = folder / "job.dat"
    sections = dat.read_text().split("displacements (vx,vy,vz)")[1:]
    assert len(sections) == steps
    us = []
    history = []
    for i, section in enumerate(sections):
        lines = section.splitlines()
        frac = float(lines[0].split()[-1])
        assert np.isclose(frac, (i + 1) / steps)
        a = np.array(
            [row.split() for row in lines if len(row.split()) == 4 and row.split()[0].isdigit()], float
        )
        assert len(a) == len(x) and np.isfinite(a).all()
        u = a[np.argsort(a[:, 0]), 1:]
        history.append([frac, *model.qois(x, u)])
        us.append(u)
    np.savez(folder / "fields.npz", x=x, e=e, u=us[-1])
    write_json(
        tag,
        dict(dof=x.size, n_elems=len(e), h=h, wall_s=wall, load_N=float(f[:, 2].sum()), history=history),
    )


def housing_ch(h=3.2, steps=4):
    import e10_element_study as model
    from scipy.sparse.linalg import splu

    from hidennbench import Discretization
    from hidennbench.materials import LinearElastic
    from hidennbench.solvers.neo3d import Neo3D, equilibrium

    base = WORK / f"housing_t4_{h:g}"
    with np.load(base / "fields.npz") as m:
        x, e = m["x"], m["e"]
    mesh = Mesh(x, e)
    t = perf_counter()
    it = CHiDeNN(mesh, 1, 2, 2.5, "patch")
    material = NeoHookeanUncoupled(model.E, model.S.nu)
    disc = Discretization(it, LinearElastic(model.E, model.S.nu), quad_degree=4)
    f = np.zeros_like(x)
    F = mesh.boundary_facets()
    c = x[F].mean(1)
    for k, p in enumerate((model.P1, model.P2)):
        sel = (abs(c[:, 2]) < 1e-9) & model.in_disc(c, k)
        f += disc.traction_load(F[sel], lambda x, n, pressure=p: -pressure * n)
    np.testing.assert_allclose(
        f.sum(0),
        [0, 0, json.loads((OUT / (base.name + ".json")).read_text())["load_N"]],
        atol=1.0e-7,
        rtol=1.0e-9,
    )
    ids = model.fixed_nodes(x)
    fixed = np.concatenate([3 * nodes + k for k, nodes in ids.items()])
    free = np.setdiff1d(np.arange(x.size), fixed)
    kernel = Neo3D(it, *material.constants(), WORK)
    t1 = perf_counter()
    print("prepared", t1 - t, flush=True)
    K = disc._linear_chidenn_3d(kernel.blocks)
    t2 = perf_counter()
    print("initial stiffness", t2 - t1, K.nnz, flush=True)
    factor = splu(
        K[free][:, free].tocsc(),
        permc_spec="MMD_AT_PLUS_A",
        diag_pivot_thresh=0.0,
        options={"SymmetricMode": True},
    )
    t3 = perf_counter()
    print("factorized", t3 - t2, flush=True)
    results = []
    history = []
    for u, info in equilibrium(kernel, fixed, f, factor.solve, steps=steps):
        results.append(info)
        history.append([len(results) / steps, *model.qois(x, u)])
        print(history[-1], info, perf_counter() - t, flush=True)
    wall = perf_counter() - t
    tag = f"housing_ch_{h:g}"
    np.savez(WORK / (tag + ".npz"), x=x, e=e, u=u)
    write_json(
        tag,
        dict(
            h=h,
            dof=x.size,
            n_elems=len(e),
            history=history,
            wall_s=wall,
            load_N=float(f[:, 2].sum()),
            setup_s=t1 - t,
            assembly_s=t2 - t1,
            factor_s=t3 - t2,
            equilibrium_s=wall - (t3 - t),
            increments=results,
            p1_nodes=int((it.p_node == 1).sum()),
        ),
    )


def read_json(tag):
    return json.loads((OUT / f"{tag}.json").read_text())


def compare():
    from scipy.spatial import cKDTree

    from hidennbench import LinearFEM
    from hidennbench.compare import field_errors

    cook_read(WORK / "cook_t10_32_80")
    ref = np.array(read_json("cook_t10_32_80")["monitor"])
    cooks = {}
    for key in ("cook_t4_17.7_80", "cook_t10_38_80", "cook_t10_32_80", "cook_ch_480", "cook_ch_960"):
        a = read_json(key)
        s = np.array(a["monitor"])
        np.testing.assert_allclose(s[:, 0], ref[:, 0], atol=1.0e-10)
        cooks[key] = dict(
            dof=a["dof"],
            wall_s=a["wall_s"],
            peak_axial_mm=float(max(-s[:, 1])),
            final_axial_mm=-s[-1, 1],
            final_vm_kPa=s[-1, -1],
            axial_history_rel_L2=float(np.linalg.norm(s[:, 1] - ref[:, 1]) / np.linalg.norm(ref[:, 1])),
            vm_history_rel_L2=float(np.linalg.norm(s[:, 4] - ref[:, 4]) / np.linalg.norm(ref[:, 4])),
        )
    print(cooks)
    h_ref = "housing_t10_1.6"
    qref = np.array(read_json(h_ref)["history"])[-1, 1:]
    with np.load(WORK / h_ref / "fields.npz") as m:
        interp = LinearFEM(Mesh(m["x"], m["e"][:, :4]))
        ur = m["u"]
    with np.load(WORK / "housing_t4_3.2/fields.npz") as m:
        x = m["x"]
    housing = {}
    for key in ("housing_t4_3.2", "housing_ch_3.2", "housing_t10_3.2", "housing_t10_2.4", h_ref):
        a = read_json(key)
        q = np.array(a["history"])[-1, 1:]
        row = dict(
            dof=a["dof"],
            wall_s=a["wall_s"],
            centre_mm=q[0],
            side_mm=q[1],
            centre_error=abs(q[0] / qref[0] - 1),
            side_error=abs(q[1] / qref[1] - 1),
        )
        if a["h"] == 3.2:
            path = WORK / (key + ".npz") if "_ch_" in key else WORK / key / "fields.npz"
            with np.load(path) as data:
                dist, ids = cKDTree(data["x"]).query(x)
                assert dist.max() < 1.0e-8 and len(np.unique(ids)) == len(x)
                row.update(field_errors(interp, ur, x, data["u"][ids]))
        housing[key] = row
    print(housing)
    write_json("comparison", dict(cook=cooks, housing=housing))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case", choices=["cook", "housing", "compare"])
    mode = parser.parse_args().case
    if mode == "cook":
        for h, order in [(17.7, 1), (38, 2), (32, 2)]:
            cook_read(cook_ccx(h, order))
        cook_read(cook_ccx(38, 2, 160))
        for steps in (480, 960):
            cook_ch(steps=steps)
    elif mode == "housing":
        for h, order in [(3.2, 1), (3.2, 2), (2.4, 2), (1.6, 2)]:
            housing_ccx(h, order)
        housing_ch()
    else:
        compare()
