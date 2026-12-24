# hidenn-ai

Independent research implementations of HiDeNN, C-HiDeNN and HiDeNN-TD.
The Python import name is `hidennbench`. All computations here use our
own solvers. There are no results from the commercial HiDeNN-AI product.

## Installation and tests

Use Python 3.10+ with a C compiler, a C++17 compiler and the system libraries
for Gmsh including GLU. On Linux aarch64 install the matching Gmsh library and
Python bindings from your system distribution or SDK into the environment.
PyPI does not provide the required Gmsh wheel on that platform.

```sh
python -m pip install -e ".[test]"
python -m pytest -q
```

The full suite takes about ten minutes on four cores, mostly the 3D C-HiDeNN
patch tests in `tests/test_patch3d.py`. Every push runs the suite without them.

Run the portable regression checks from an installed wheel with
`python -I -m unittest discover -s hidennbench.checks -v`. The complete suite
also runs tests from this repository's tests directory. The synthetic
contact checks compile shared objects in a temporary directory. The nonlinear
checks use an ignored work directory configurable with HIDENN_WORK_DIR.

## Implementation

- `hidennbench.interp` contains the mesh-based basis functions.
- `hidennbench.solvers` includes finite two-sided platen contact, shell
  assembly and a synthetic contact probe. The Python interfaces are
  `hidennbench.common_impact` and `hidennbench.common_assembly`.
- `hidennbench.tdgen.pgd` checks Krylov residuals, rejects degenerate modes
  and separates setup and solve time from callback time.
- `hidennbench.tdgen.axis` separates axes and jointly fits adaptive knots and modes.
- `hidennbench.tdgen.product` connects the vector representation to C3D10
  geometry, material and load operators.

The examples include optional drivers for external FE tools and comparison
datasets. Those tools, datasets, trained weights and simulation results are
outside this distribution. All regression tests run without those datasets.
