"""Export the E8/E9 CalculiX runs as crashbench-style Zarr stores.

One store per run: <out>/<example>/<run_id>.zarr with
  mesh/coords      (n, 3)  float32  morphed node coordinates of the design (mm)
  mesh/tets        (e, 10) int32    TET10 connectivity, zero-based, C3D10 node order
  mesh/elem_part   (e,)    int32    material/part id per element
  fields/displacement (1, n, 3) float32  CalculiX static displacement (mm)
  time             (1,)    float32  [0] (static load case)
  params (group attrs): design variables
root attrs: run_id, example, split (train/test), solver, nodes, elements, units,
            qoi (name, node index, component), node_index_base = 0.
Train runs are the Sobol designs used for POD+RBF; test runs are the 40
random designs on which all methods are scored. The layout follows
crashbench.data.zarr_io (mesh/*, fields/*, time, params) with solid tets
instead of shells, so crashbench loaders need only the element block name.

    python examples/export_crashbench.py --case chip|housing --out DIR
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import zarr
from scipy.stats import qmc

from hidennbench.interp.fem import QuadraticFEM
from hidennbench.mesh import Mesh
from hidennbench.products.chip_package import ChipPackage
from hidennbench.products.housing import Housing
from hidennbench.references.calculix import read_dat_displacements

ROOT = Path(__file__).resolve().parents[1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--case", default="chip", choices=["chip", "housing"])
    ap.add_argument("--out", required=True)
    ap.add_argument("--runs", default="/tmp/ccx_runs")
    args = ap.parse_args()
    tag, example = (("e8_chip_warpage", "E8_chip_package_warpage") if args.case == "chip"
                    else ("e9_housing", "E9_housing_press"))
    info = json.loads((ROOT / "results" / f"{tag}.json").read_text())
    if args.case == "chip":
        cp = ChipPackage()
        cp.build_mesh()

        def nodes_of(mu):
            return cp.morph(cp.mesh.nodes, mu[0], mu[1])
        units = {"length": "mm", "stress": "MPa", "temperature_change": "K", "alpha": "1/K"}
        qoi = "corner warpage uz (substrate bottom corner minus centre)"
    else:
        cp = Housing()
        cp.build_mesh()
        cp.setup()

        def nodes_of(mu):
            return cp._morpher.nodes(mu[:3])
        units = {"length": "mm", "stress": "MPa", "pressure": "MPa"}
        qoi = "press-centre deflection uz"
    names = list(cp.PARAMS)
    dims = info["params"]
    lo = np.array([d["lo"] for d in dims])
    hi = np.array([d["hi"] for d in dims])
    T = np.load(ROOT / "results" / f"{tag}_test.npz")
    mu_test = T["mu"]
    n_train = max(c["N"] for c in info["ccx"]["pod_rbf"])
    X = qmc.Sobol(len(dims), scramble=True, seed=11).random(int(2 ** np.ceil(np.log2(n_train))))[:n_train]
    mu_train = lo + (hi - lo) * X
    q_ref = QuadraticFEM(cp.mesh)
    conn = q_ref.conn_q.astype(np.int32)
    part = np.asarray(cp.mesh.elem_tags, np.int32)
    free = T["free"] if "free" in T else None
    iz = int(T["iz"])
    qoi_dof = int(free[iz]) if free is not None else None
    out = Path(args.out) / example
    out.mkdir(parents=True, exist_ok=True)
    codec = zarr.codecs.BloscCodec(cname="zstd", clevel=3, shuffle="bitshuffle")
    index = []
    for split, mus, prefix in (("train", mu_train, "rp"), ("test", mu_test, "rt")):
        for k, mu in enumerate(mus):
            dat = Path(args.runs) / tag / f"{prefix}{k}" / "job.dat"
            m = Mesh(nodes_of(mu), cp.mesh.elems)
            coords = QuadraticFEM(m).nodes.astype(np.float32)
            u = read_dat_displacements(dat, len(coords)).astype(np.float32)
            run_id = f"{example.split('_')[0]}_{split}_{k:04d}"
            root = zarr.open_group(str(out / f"{run_id}.zarr"), mode="w")
            for key, val in (("mesh/coords", coords), ("mesh/tets", conn), ("mesh/elem_part", part),
                             ("fields/displacement", u[None]), ("time", np.zeros(1, np.float32))):
                root.create_array(key, data=val, compressors=codec)
            root.attrs.update(run_id=run_id, example=example, split=split, solver="CalculiX 2.21 C3D10",
                              nodes=int(len(coords)), elements=int(len(conn)), units=units,
                              node_index_base=0,
                              qoi=dict(name=qoi, node=None if qoi_dof is None else qoi_dof // 3, component=2))
            root.create_group("params").attrs.update({n: float(v) for n, v in zip(names, mu)})
            index.append(dict(run_id=run_id, split=split, **{n: float(v) for n, v in zip(names, mu)}))
    (out / "index.json").write_text(json.dumps(dict(example=example, params=dims, runs=index), indent=1))
    print(example, len(index), "runs ->", out)


if __name__ == "__main__":
    main()
