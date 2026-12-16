import sys, time, numpy as np
sys.path.insert(0, '/home/user/hidenn-study/examples')
from hidennbench import CHiDeNN, Dirichlet, Discretization, LinearFEM
from hidennbench.mesh import Mesh
from hidennbench.materials import LinearElastic
from hidennbench.solvers.static import solve_linear
import e10_element_study as m10
h = float(sys.argv[1]); kind = sys.argv[2]
X, conn = m10.S.tet_mesh(h, 1)
mesh = Mesh(X, conn)
it = LinearFEM(mesh) if kind == "T4" else CHiDeNN(mesh, s=1, p=2, a=2.5, support="patch")
t0 = time.perf_counter()
print("mesh", len(X), len(conn), "build", time.perf_counter()-t0, flush=True)
disc = Discretization(it, LinearElastic(m10.E, m10.S.nu), quad_degree=2 if kind == "T4" else 4)
print("disc", time.perf_counter()-t0, flush=True)
K = disc.linear_stiffness(); print("K", time.perf_counter()-t0, K.nnz/K.shape[0], flush=True)
F = mesh.boundary_facets(); c = X[F].mean(1)
f = 0
for k, p in ((0, m10.P1), (1, m10.P2)):
    sel = (np.abs(c[:, 2]) < 1e-9) & m10.in_disc(c, k)
    f = f + disc.traction_load(F[sel], lambda x, n: -p * n)
fx = m10.fixed_nodes(X)[0]
bc = Dirichlet()
for comp in range(3): bc = bc.add(fx, comp)
print("loads", time.perf_counter()-t0, flush=True)
r = solve_linear(disc, bc, f)
print(kind, h, "dof", 3 * len(X), "q", m10.qois(X, r.u), "wall", time.perf_counter() - t0)
if kind == "T4":
    _, _, dl, _ = m10.tet_model(h, 1)
    u, t = m10.solve(f"chk_{h}", X, conn, "C3D4", dl)
    print("ccx", m10.qois(X, u), "max diff", np.abs(u - r.u).max() / np.abs(u).max())
