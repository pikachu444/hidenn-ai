"""C3/C4, T4/T5/T6 synthetic regression suite. No unseen design or real solver run."""

import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import patch
from pathlib import Path
import itertools
import numpy as np
import scipy.sparse as sp
import ctypes
import json
from hidennbench.solvers.contact import FLAGS, SRC, compile_contact, probes, check_contact
from hidennbench.solvers.resume import validate_resume, sha
from hidennbench.tdgen import pgd as td
from hidennbench.tdgen.pgd import PGDSolver


def dump(path, value):
    path.write_text(json.dumps(value), encoding="utf-8")


from hidennbench.tdgen.pgd import ParamDim, SeparatedFamily, TabulatedTerm


# Same test family as hidenn-study/tests/test_pgd.py for numerical comparability.
def _spd(n, seed):
    r = np.random.default_rng(seed)
    A = sp.random(n, n, density=0.2, random_state=seed) + sp.eye(n) * 0
    A = A @ A.T + sp.eye(n) * n
    return sp.csr_matrix(A), r.standard_normal(n)


def _family():
    n = 40
    g = ParamDim("g", 0.5, 1.5, 4, geometric=True)
    e1 = ParamDim("e1", 1.0, 3.0, 4)
    e2 = ParamDim("e2", 0.5, 2.0, 4)
    K1, f1 = _spd(n, 1)
    K2, f2 = _spd(n, 2)
    # geometry-dependent operator, two affine moduli, load scaled by e2
    Kt = [
        TabulatedTerm([K1 * (1 + gv**2) for gv in g.nodes]),
        TabulatedTerm([K2 * gv for gv in g.nodes]),
    ]
    a = [[e1.nodes, np.ones(4)], [np.ones(4), e2.nodes]]
    ft = [np.stack([f1 * gv for gv in g.nodes]), np.stack([f2 for _ in g.nodes])]
    b = [[np.ones(4), np.ones(4)], [np.ones(4), e2.nodes]]
    fam = SeparatedFamily([g, e1, e2], Kt, a, ft, b)
    return fam, (K1, K2, f1, f2)


class Checked(unittest.TestCase):
    def test_binary(self):
        with tempfile.TemporaryDirectory() as name:
            binary = Path(name) / "assembly.so"
            probe = Path(name) / "probe.so"
            source = SRC / "impact_assembly.cpp"
            compile_contact(source, binary, FLAGS)
            self.assertTrue(ctypes.CDLL(str(binary)).assembly)
            compile_contact(source, probe, FLAGS, probe=True)
            direct = probes(probe)
            check_contact(direct)
        self.assertEqual(direct["far"]["force_z_kN"], 0.0)
        self.assertEqual(direct["back"]["force_z_kN"], -direct["front"]["force_z_kN"])

    def test_resume(self):
        with tempfile.TemporaryDirectory() as name:
            folder = Path(name)
            expected = dict(so="abc", step_ms=0.00013, sources={"solver": "abc"}, reference="def")
            (folder / "u.npz").write_bytes(b"synthetic")
            dump(folder / "run.json", dict(config=expected))
            dump(folder / "result.json", dict(output_sha=sha(folder / "u.npz")))
            self.assertTrue(validate_resume(folder, expected))
            for key in expected:
                with self.assertRaises(RuntimeError):
                    validate_resume(folder, {**expected, key: "changed"})
            (folder / "u.npz").write_bytes(b"changed")
            with self.assertRaises(RuntimeError):
                validate_resume(folder, expected)

    def test_pcg(self):
        solver = PGDSolver(None, sp.eye(2))
        for value, info in [(1.0, 1), (1.0, -5), (0.0, 0), (np.nan, 0)]:
            with patch.object(td.sla, "cg", return_value=(np.full(2, value), info)):
                with self.assertRaises(ArithmeticError):
                    solver._pcg(sp.eye(2), np.ones(2))
        np.testing.assert_allclose(solver._pcg(sp.eye(2), np.ones(2)), 1.0)

    def test_zero(self):
        family, (first, second, _, _) = _family()
        for sweep in [0, 1]:
            solver = PGDSolver(family, first + second)
            real = solver._pcg

            def zero(*args, **kwargs):
                if solver.n_spatial_solves == sweep:
                    return np.zeros(40)
                return real(*args, **kwargs)

            with patch.object(solver, "_pcg", side_effect=zero):
                result = solver.solve(max_modes=3)
            self.assertEqual(result.reason, "zero_spatial_mode")
            self.assertEqual(len(result.history), 0)
            self.assertEqual(len(result.U), 0)

    def test_clocks(self):
        family, (first, second, _, _) = _family()
        clock = [0.0]

        class Product:
            def assemble(self, nominal):
                clock[0] += 3
                return first + second, None

            def family(self, dims):
                clock[0] += 7
                return family

        lu = td.sla.splu

        def timed_lu(*args, **kwargs):
            clock[0] += 5
            return lu(*args, **kwargs)

        def observer(result, family):
            clock[0] += 101

        with (
            patch.object(td, "time", SimpleNamespace(perf_counter=lambda: clock[0])),
            patch.object(td.sla, "splu", side_effect=timed_lu),
        ):
            result, _ = td.fit_offline(Product(), [], [], observer=observer, max_modes=2)
        self.assertEqual(result.timing["callbacks_s"], 202)
        self.assertEqual(result.timing["offline_s"], 15)
        self.assertEqual([row["offline_s"] for row in result.history], [15, 15])

    def test_exact_on_grid(self):
        fam, (K1, K2, f1, f2) = _family()
        res = PGDSolver(fam, K1 + K2, verbose=False).solve(max_modes=25, tol=1e-10)
        errs, errs_g = [], []
        for gv, e1, e2 in itertools.product(*[d.nodes for d in fam.dims]):
            K = (1 + gv**2) * e1 * K1 + gv * e2 * K2
            u = np.linalg.solve(K.toarray(), gv * f1 + e2 * f2)
            mu = np.array([[gv, e1, e2]])
            errs.append(np.linalg.norm(res.evaluate(fam, mu)[0] - u) / np.linalg.norm(u))
            errs_g.append(np.linalg.norm(res.evaluate_galerkin(fam, mu)[0] - u) / np.linalg.norm(u))
        assert max(errs) < 1e-3, max(errs)
        assert max(errs_g) < 1e-4, max(errs_g)
        e = [h["energy"] for h in res.history]
        assert all(b <= a + 1e-12 * abs(a) for a, b in zip(e, e[1:])), "energy must not increase"

        print("64-point direct check", max(errs), max(errs_g), len(res.history))
        self.assertTrue(all(row["info"] == 0 and row["relative"] <= 1e-8 for row in res.pcg_log))


if __name__ == "__main__":
    unittest.main()
