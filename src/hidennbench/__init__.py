"""HiDeNN-family data-free solvers versus FEM: a small, readable benchmark."""

from .mesh import Mesh, rectangle, quarter_plate_with_hole
from .interp.fem import LinearFEM
from .interp.chidenn import CHiDeNN
from .mechanics import Discretization, Dirichlet
from . import materials

__all__ = ["Mesh", "rectangle", "quarter_plate_with_hole", "LinearFEM", "CHiDeNN",
           "Discretization", "Dirichlet", "materials"]
