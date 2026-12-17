"""3D C-HiDeNN and CalculiX on the nominal E10 housing.

Run with PYTHONPATH=src HIDENN_WORK_DIR=$PWD/work python examples/e10_chidenn_housing.py
Results use the same reference, vertex interpolation and load regions as E10.
T4 here is a validation check only. All reported conventional FEM fields come
from CalculiX. Wall times exclude meshing and error evaluation.
"""
import argparse
import json
from pathlib import Path
import time

import numpy as np

import e10_element_study as m10
from hidennbench import CHiDeNN, Dirichlet, Discretization, LinearFEM
from hidennbench.mesh import Mesh
from hidennbench.materials import LinearElastic
from hidennbench.solvers.static import solve_linear


def check(h, kind):
    X, conn, dl, _ = m10.tet_model(h, 1)
    mesh = Mesh(X, conn)
    print("mesh", len(X), len(conn), flush=True)
    t0 = time.perf_counter()
    it = LinearFEM(mesh) if kind == "T4" else CHiDeNN(mesh, s=1, p=2, a=2.5, support="patch")
    disc = Discretization(it, LinearElastic(m10.E, m10.S.nu), quad_degree=2 if kind == "T4" else 4)
    t1 = time.perf_counter()
    print("build", t1 - t0, flush=True)
    K = disc.linear_stiffness()
    t2 = time.perf_counter()
    print("assembly", t2 - t1, K.nnz / K.shape[0], flush=True)
    F = mesh.boundary_facets()
    c = X[F].mean(1)
    f = np.zeros_like(X)
    for k, p in enumerate((m10.P1, m10.P2)):
        sel = (np.abs(c[:, 2]) < 1e-9) & m10.in_disc(c, k)
        f += disc.traction_load(F[sel], lambda x, n: -p * n)
    bc = Dirichlet()
    for comp, ids in m10.fixed_nodes(X).items():
        bc.add(ids, comp)
    t3 = time.perf_counter()
    r = solve_linear(disc, bc, f, stiffness=K)
    t4 = time.perf_counter()
    free = np.setdiff1d(np.arange(disc.n_dof), bc.dofs_values(dim=3)[0])
    residual = np.linalg.norm((K @ r.u.ravel() - f.ravel())[free]) / np.linalg.norm(f.ravel()[free])
    stats = dict(kind=kind, h=h, dof=disc.n_dof, elements=len(conn), q=m10.qois(X, r.u),
                 build_s=t1-t0, assembly_s=t2-t1, loads_s=t3-t2, solve_s=t4-t3, wall_s=t4-t0,
                 nnz=K.nnz, relative_residual=float(residual), load_N=f.sum(0).tolist())
    if not np.isfinite(r.u).all() or not residual < 1e-7:
        raise ValueError(f"Invalid displacement or relative residual {residual}")
    if kind == "T4":
        u, wall = m10.solve(f"chk_{h}", X, conn, "C3D4", dl)
        diff = np.abs(u - r.u).max() / np.abs(u).max()
        stats.update(ccx_q=m10.qois(X, u), ccx_s=wall, max_diff=float(diff))
        print("ccx", stats["ccx_q"], "max diff", diff)
        if not diff < 1e-7:
            raise AssertionError("T4 check failed")
    else:
        stats.update(max_support=it.smax, mean_support=float(it.umask.sum(1).mean()),
                     p1_nodes=int((it.p_node == 1).sum()))
        u = r.u
    print(json.dumps(stats), flush=True)
    return X, conn, u, stats


def compare(h, out):
    """Run all comparisons with one local fine C3D10 reference."""
    from scipy.spatial import cKDTree

    xr, cr, dl, _ = m10.tet_model(0.8, 2)
    ur, tr = m10.solve("housing_test_ref_0.8", xr, cr, "C3D10", dl)
    qref = m10.qois(xr, ur)
    ref = LinearFEM(Mesh(xr, cr[:, :4]))
    result = dict(reference=dict(element="C3D10", h=0.8, dof=3*len(xr), d_centre=qref[0],
                                 d_side=qref[1], wall_s=tr), rows=[])
    history = json.loads((m10.OUT / "results_housing.json").read_text())
    result["previous_reference"] = history["ref"]["TET10"]

    def add(name, X, u, n_elems, wall):
        q = m10.qois(X, u)
        if not np.isfinite(u).all() or min(q) <= 0:
            raise ValueError(f"Invalid solution for {name}")
        row = dict(element=name, h=h, dof=3*len(X), n_elems=n_elems, wall_s=wall,
                   d_centre=q[0], d_side=q[1], d_centre_err=abs(q[0]/qref[0] - 1),
                   d_side_err=abs(q[1]/qref[1] - 1))
        # All fields below are evaluated at the same coarse vertex coordinates.
        dist, idx = cKDTree(X).query(vertices)
        if dist.max() > 1e-9 or len(np.unique(idx)) != len(vertices):
            raise ValueError(f"{name} does not contain the T4 vertices")
        delta = u[idx] - exact
        err = np.linalg.norm(delta, axis=1)
        row.update(mean_disp_err=float(err.mean()), max_disp_err=float(err.max()),
                   rel_L2=float(np.linalg.norm(delta) / np.linalg.norm(exact)))
        result["rows"].append(row)
        print(json.dumps(row), flush=True)

    X, conn, u, t4 = check(h, "T4")
    vertices = X
    exact = ref.at_points(vertices).interpolate(ur)
    add("TET4", X, u, len(conn), t4["ccx_s"])
    result["t4_check_max_relative_difference"] = t4["max_diff"]
    x, e, dl, _, et = m10.build("TET10", h)
    field, t = m10.solve(f"housing_test_{et}_{h}", x, e, et, dl)
    add("TET10", x, field, len(e), t)
    xc, ec, uc, ch = check(h, "CH")
    if not (np.array_equal(X, xc) and np.array_equal(conn, ec)):
        raise ValueError("T4 and C-HiDeNN meshes differ")
    np.testing.assert_allclose(t4["load_N"], ch["load_N"], atol=1e-7, rtol=1e-9)
    add("C-HiDeNN", xc, uc, len(ec), ch["wall_s"])
    result["chidenn"] = dict(s=1, p=2, a=2.5, support="patch", quad_degree=4, precision="float64", **ch)
    result["previous_reference_errors"] = {
        r["element"]: {k: abs(r[k] / result["previous_reference"][k] - 1) for k in ("d_centre", "d_side")}
        for r in result["rows"]}
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(out.with_suffix(".npz"), X=xc, conn=ec, u_ch=uc, u_t4=u,
             u_ref=exact)
    out.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--h", type=float, default=3.2)
    parser.add_argument("--out", type=Path, default=m10.OUT / "results_chidenn_housing.json")
    args = parser.parse_args()
    compare(args.h, args.out)
