"""Write an LS-DYNA keyword deck of the E5 plane-strain Taylor test.

One layer of 8-node hexahedra with all z displacements fixed (plane strain),
symmetry at x = 0, stationary rigid wall at y = 0. Readable by LS-DYNA and by
OpenCourant/OpenRadioss through the LS-DYNA reader. Units: mm, s, t, N, MPa.
Used as an independent cross-check of the in-house explicit reference.

    python tools/write_kdeck_taylor.py out.k [cells_x] [cells_y] [elform]
"""
import sys

import numpy as np

W, L, DZ, V0, T_END = 3.2, 32.4, 0.1, 227e3, 80e-6
E, NU, RHO, SY, H = 117e3, 0.35, 8.93e-9, 400.0, 100.0


def main(path, nx=32, ny=324, elform=2):
    xs, ys, zs = np.linspace(0, W, nx + 1), np.linspace(0, L, ny + 1), np.array([0.0, DZ])
    nid = lambda i, j, k: 1 + i + (nx + 1) * (j + (ny + 1) * k)
    out = ["*KEYWORD", "*TITLE", "E5 plane-strain Taylor impact (hidennbench cross-check)",
           "*CONTROL_TERMINATION", f"{T_END:10.3e}",
           "*CONTROL_TIMESTEP", "       0.0       0.8",
           "*DATABASE_BINARY_D3PLOT", f"{T_END / 40:10.3e}",
           "*DATABASE_GLSTAT", f"{T_END / 400:10.3e}",
           "*DATABASE_NODOUT", f"{T_END / 400:10.3e}",
           "*DATABASE_HISTORY_NODE", f"{nid(0, ny, 0):10d}",
           "*PART", "bar", "         1         1         1",
           "*SECTION_SOLID", f"         1{elform:10d}",
           "*MAT_PLASTIC_KINEMATIC",
           f"         1{RHO:10.3e}{E:10.3e}{NU:10.3f}{SY:10.3f}{H * E / (E + H):10.4f}       1.0",
           "*NODE"]
    for k, z in enumerate(zs):
        for j, y in enumerate(ys):
            for i, x in enumerate(xs):
                out.append(f"{nid(i, j, k):8d}{x:16.8f}{y:16.8f}{z:16.8f}       0       0")
    out.append("*ELEMENT_SOLID")
    e = 1
    for j in range(ny):
        for i in range(nx):
            n = [nid(i, j, 0), nid(i + 1, j, 0), nid(i + 1, j + 1, 0), nid(i, j + 1, 0),
                 nid(i, j, 1), nid(i + 1, j, 1), nid(i + 1, j + 1, 1), nid(i, j + 1, 1)]
            out.append(f"{e:8d}       1" + "".join(f"{v:8d}" for v in n))
            e += 1
    allnodes = [nid(i, j, k) for k in range(2) for j in range(ny + 1) for i in range(nx + 1)]
    sym = [nid(0, j, k) for k in range(2) for j in range(ny + 1)]

    def nset(sid, ids):
        rows = [f"*SET_NODE_LIST", f"{sid:10d}"]
        for s in range(0, len(ids), 8):
            rows.append("".join(f"{v:10d}" for v in ids[s:s + 8]))
        return rows

    out += nset(1, allnodes) + nset(2, sym)
    # plane strain: z fixed everywhere; symmetry: x fixed at x = 0
    out += ["*BOUNDARY_SPC_SET", "         1         0         0         0         1         0         0         0",
            "*BOUNDARY_SPC_SET", "         2         0         1         0         0         0         0         0",
            "*INITIAL_VELOCITY", "         1", f"       0.0{-V0:10.3e}       0.0",
            "*RIGIDWALL_PLANAR", "         0         0", "       0.0       0.0       0.0       0.0       1.0       0.0       0.0",
            "*END"]
    with open(path, "w") as f:
        f.write("\n".join(out) + "\n")


if __name__ == "__main__":
    a = sys.argv[1:]
    main(a[0], *(int(v) for v in a[1:]))
