"""Write an LS-DYNA keyword deck of the E5 plane-strain Taylor test.

One layer of 8-node hexahedra with all z displacements fixed (plane strain),
symmetry at x = 0, stationary rigid wall at y = 0. Readable by LS-DYNA and by
OpenCourant/OpenRadioss through the LS-DYNA reader. Units: mm, s, t, N, MPa.
Used as an independent cross-check of the in-house explicit reference.

    python make_deck.py [out.k]

Standard library only. With the default mesh (32 x 324, ELFORM 2) the output
must have the SHA-256 printed below as EXPECTED_SHA256.
"""
import hashlib
import sys

W, L, DZ, V0, T_END = 3.2, 32.4, 0.1, 227e3, 80e-6
EXPECTED_SHA256 = "2e865c313f9b03371df9991599dd5cc2aabaac6551f3b33d79bd10bd7f1ac1d4"
E, NU, RHO, SY, H = 117e3, 0.35, 8.93e-9, 400.0, 100.0


def linspace(a, b, n):
    step = (b - a) / (n - 1)
    v = [a + i * step for i in range(n)]
    v[-1] = b
    return v


def main(path, nx=32, ny=324, elform=2):
    xs, ys, zs = linspace(0.0, W, nx + 1), linspace(0.0, L, ny + 1), [0.0, DZ]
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
    with open(path, "w", newline="\n") as f:
        f.write("\n".join(out) + "\n")


if __name__ == "__main__":
    out = sys.argv[1] if len(sys.argv) > 1 else "e5_taylor_planestrain.k"
    main(out)
    with open(out, "rb") as f:
        h = hashlib.sha256(f.read()).hexdigest()
    print(out, h, "OK" if h == EXPECTED_SHA256 else "MISMATCH (expected " + EXPECTED_SHA256 + ")")
