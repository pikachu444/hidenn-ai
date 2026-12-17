"""E10 - element types on the product-like parts (E8 chip, E9 housing; nominal designs), all by CalculiX.

    python e10_element_study.py --case housing|chip

Chip: thermal warpage of the 3-material package (dT = -150 K, symmetry
planes); tetrahedra from the 2 x 2 x 3 block model (gmsh), hexahedra from
the structured block grid (ChipPackage.hex_mesh). QoI: warpage = uz(corner)
- uz(centre) of the substrate bottom. Housing:

Same housing, supports (screw holes fixed) and press loads (1 MPa on the
centre disc and on the disc near the camera opening, bottom face) as E9 at
the nominal design. The press-disc outlines are mesh lines. All meshes use
the same pressure, but discretizing the circles can change the total force.

  * tetrahedra: free gmsh meshes, C3D4 (TET4) and C3D10 (TET10)
  * hexahedra: all-hex layered meshes (hidennbench.hexmesh), C3D8 (full
    integration), C3D8I (incompatible modes) and C3D20R (HEX20, reduced)
  * reference: C3D20R and C3D10 on fine meshes (their agreement is reported)

Rows are compared at similar numbers of unknowns. QoIs: peak deflection
under each disc (max uz of bottom nodes inside it) and the displacement
field error at the vertices against the reference.

"""

from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np

from hidennbench import LinearFEM
from hidennbench.compare import field_errors
from hidennbench.hexmesh import hex8_to_hex20
from hidennbench.mesh import Mesh
from hidennbench.products.housing import Housing
from hidennbench.references import calculix

OUT = Path(__file__).resolve().parents[1] / "reports" / "e10"
WORK = Path(os.environ.get("HIDENN_WORK_DIR", "/tmp")) / "ccx_e10"
S = Housing()
E, P1, P2 = S.E_nom, 1.0, 1.0


def fixed_nodes(X):
    r = np.min([np.hypot(X[:, 0] - x, X[:, 1] - y) for x, y in S.boss_xy], axis=0)
    ids = np.where(r < S.hole_r * (1 + 1e-6))[0]
    return {c: ids for c in range(3)}


def in_disc(c, k):
    (cx, cy), r = S.load_discs()[k]
    return np.hypot(c[:, 0] - cx, c[:, 1] - cy) < r


def hex_model(h, layer_h, quadratic):
    m = S.hex_mesh(h, layer_h)
    X, conn = m.nodes, m.hex8
    bottom = np.where(np.all(np.abs(X[conn[:, :4], 2]) < 1e-9, axis=1))[0]
    c = X[conn[bottom, :4]].mean(axis=1)
    dl = [(bottom[in_disc(c, k)], np.ones(in_disc(c, k).sum(), int), p) for k, p in enumerate((P1, P2))]
    if quadratic:
        X, conn = hex8_to_hex20(X, conn)
    return X, conn, dl, m.nodes.shape[0]


def tet_model(h, order):
    X, conn = S.tet_mesh(h, order)
    from hidennbench.references.calculix import TET_FACES
    # bottom faces: element faces with all three corners at z = 0
    rows, faces = [], []
    for j, f in enumerate(TET_FACES):
        on = np.all(np.abs(X[conn[:, list(f)], 2]) < 1e-9, axis=1)
        rows.append(np.where(on)[0])
        faces.append(np.full(on.sum(), j + 1))
    rows, faces = np.concatenate(rows), np.concatenate(faces)
    fc = np.array([X[conn[e, list(TET_FACES[f - 1])]].mean(axis=0) for e, f in zip(rows, faces)])
    dl = [(rows[in_disc(fc, k)], faces[in_disc(fc, k)], p) for k, p in enumerate((P1, P2))]
    n_vert = len(np.unique(conn[:, :4]))
    return X, conn, dl, n_vert


def solve(tag, X, conn, etype, dl):
    u, t = calculix.solve(WORK / tag, X, conn, etype, E, S.nu, fixed_nodes(X), None, nt=2, dloads=dl)
    return u, t


def qois(X, u):
    bot = np.abs(X[:, 2]) < 1e-9
    return [float(u[bot & in_disc(X, k), 2].max()) for k in range(2)]



# ------------------------------------------------------------------ chip (E8)
from hidennbench.products.chip_package import DIE, EMC, MATERIAL_NAMES, SUB, ChipPackage  # noqa: E402

C = ChipPackage()


def chip_materials(tags):
    return [(MATERIAL_NAMES[k].upper(), np.where(tags == k)[0], C.E_nom[k], C.nu[k], C.a_nom[k])
            for k in (SUB, DIE, EMC)]


def chip_fixed(X):
    fix = C.symmetry_dofs(X)
    return {c: fix[fix % 3 == c] // 3 for c in range(3)}


def chip_hex(h, quadratic):
    hm = C.hex_mesh(h, n_z=tuple(max(1, round(t / (h / 2))) for t in (C.t_sub, C.t_die, C.tm0)))
    X, conn = hm.nodes, hm.hex8
    if quadratic:
        X, conn = hex8_to_hex20(X, conn)
    return X, conn, hm.material


def chip_tet(h, order):
    from hidennbench.interp.fem import QuadraticFEM
    C.h = h
    m = C.build_mesh()
    if order == 1:
        return m.nodes, m.elems, m.elem_tags
    q = QuadraticFEM(m)
    return q.nodes, q.conn_q, m.elem_tags


def chip_solve(tag, X, conn, et, tags):
    return calculix.solve(WORK / "chip" / tag, X, conn, et, 0, 0, chip_fixed(X), None, nt=2,
                          materials=chip_materials(tags), dT=C.dT)


def chip_warpage(X, u):
    c, k = C.warpage_nodes(X)
    return float(u[k, 2] - u[c, 2])


CHIP_MODELS = {"TET4": (chip_tet, 1, "C3D4"), "TET10": (chip_tet, 2, "C3D10"), "HEX8": (chip_hex, False, "C3D8"),
               "HEX8I": (chip_hex, False, "C3D8I"), "HEX20R": (chip_hex, True, "C3D20R")}


def main_chip():
    out = {}
    refs = {}
    for name, h in (("HEX20R", 0.2), ("TET10", 0.3)):
        f, a, et = CHIP_MODELS[name]
        X, conn, tags = f(h, a)
        u, t = chip_solve(f"ref_{name}", X, conn, et, tags)
        refs[name] = (X, conn, u, t)
        print("ref", name, 3 * len(X), chip_warpage(X, u), t, flush=True)
    Xr, cr, ur, tr = refs["TET10"]
    ref_interp = LinearFEM(Mesh(Xr, cr[:, :4]))
    w_ref = chip_warpage(Xr, ur)
    rows = []
    sizes = {"TET4": (0.3, 0.45, 0.6), "TET10": (0.6, 0.9, 1.2), "HEX8": (0.3, 0.6), "HEX8I": (0.3, 0.6),
             "HEX20R": (0.6, 1.2)}
    for name, hs in sizes.items():
        f, a, et = CHIP_MODELS[name]
        for h in hs:
            X, conn, tags = f(h, a)
            u, t = chip_solve(f"{name}_h{h}", X, conn, et, tags)
            w = chip_warpage(X, u)
            nv = np.unique(conn[:, :8] if et.startswith("C3D8") or et == "C3D20R" else conn[:, :4])
            fe = field_errors(ref_interp, ur, X[nv], u[nv])
            rows.append(dict(example="E10-chip", element=name, calculix_type=et, h=h, dof=3 * len(X),
                             n_elems=len(conn), wall_s=t, warpage=w, warpage_err=abs(w - w_ref) / abs(w_ref), **fe))
            print(json.dumps(rows[-1]), flush=True)
    (OUT / "results_chip.json").write_text(json.dumps(dict(
        reference="CalculiX C3D10 h=0.3 (gmsh tet); cross-check C3D20R h=0.2 (structured hex)",
        ref=dict(TET10=dict(dof=3 * len(Xr), warpage=w_ref, wall_s=tr),
                 HEX20R=dict(dof=3 * len(refs["HEX20R"][0]), warpage=chip_warpage(refs["HEX20R"][0], refs["HEX20R"][2]),
                             wall_s=refs["HEX20R"][3])), rows=rows), indent=1))

MODELS = {   # name: (builder, args, CalculiX type)
    "TET4": (tet_model, dict(order=1), "C3D4"),
    "TET10": (tet_model, dict(order=2), "C3D10"),
    "HEX8": (hex_model, dict(quadratic=False), "C3D8"),
    "HEX8I": (hex_model, dict(quadratic=False), "C3D8I"),
    "HEX20R": (hex_model, dict(quadratic=True), "C3D20R"),
}


def build(name, h):
    f, kw, et = MODELS[name]
    if f is hex_model:
        return f(h, h / 2, **kw) + (et,)
    return f(h, **kw) + (et,)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    refs = {}
    for name, h in (("HEX20R", 0.8), ("TET10", 0.8)):
        X, conn, dl, _, et = build(name, h)
        u, t = solve(f"ref_{name}", X, conn, et, dl)
        refs[name] = (X, conn, u, t)
        print("ref", name, 3 * len(X), "dof", qois(X, u), "wall", t, flush=True)
    Xr, cr, ur, tr = refs["TET10"]
    ref_interp = LinearFEM(Mesh(Xr, cr[:, :4]))
    q_ref = qois(Xr, ur)
    q_hex = qois(refs["HEX20R"][0], refs["HEX20R"][2])
    rows = []
    sizes = {"TET4": (0.8, 1.2, 1.6), "TET10": (1.6, 2.4, 3.2), "HEX8": (0.8, 1.6), "HEX8I": (0.8, 1.6),
             "HEX20R": (1.6, 3.2)}
    for name, hs in sizes.items():
        for h in hs:
            X, conn, dl, n_vert, et = build(name, h)
            u, t = solve(f"{name}_h{h}", X, conn, et, dl)
            q = qois(X, u)
            nv = np.unique(conn[:, :8] if et.startswith("C3D8") or et == "C3D20R" else conn[:, :4])
            fe = field_errors(ref_interp, ur, X[nv], u[nv])
            row = dict(example="E10", element=name, calculix_type=et, h=h, dof=3 * len(X), n_elems=len(conn),
                       wall_s=t, d_centre=q[0], d_side=q[1],
                       d_centre_err=abs(q[0] - q_ref[0]) / abs(q_ref[0]),
                       d_side_err=abs(q[1] - q_ref[1]) / abs(q_ref[1]), **fe)
            rows.append(row)
            print(json.dumps(row), flush=True)
    (OUT / "results_housing.json").write_text(json.dumps(dict(
        reference="CalculiX C3D10 h=0.8 (free tet); cross-check C3D20R h=0.8 (layered hex)",
        ref=dict(TET10=dict(dof=3 * len(Xr), d_centre=q_ref[0], d_side=q_ref[1], wall_s=tr),
                 HEX20R=dict(dof=3 * len(refs["HEX20R"][0]), d_centre=q_hex[0], d_side=q_hex[1],
                             wall_s=refs["HEX20R"][3])),
        rows=rows), indent=1))


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--case", choices=("housing", "chip"), default="housing")
    OUT.mkdir(parents=True, exist_ok=True)
    main() if ap.parse_args().case == "housing" else main_chip()
