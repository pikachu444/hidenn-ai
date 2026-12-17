"""Plot E10 bottom-face displacement at the shared tetrahedral vertices."""
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.tri as tri
import numpy as np

from hidennbench.mesh import Mesh


def plot(path):
    with np.load(path) as data:
        x = data["X"]
        faces = Mesh(x, data["conn"]).boundary_facets()
        bottom = faces[np.all(np.abs(x[faces, 2]) < 1e-9, axis=1)]
        nodes, idx = np.unique(bottom, return_inverse=True)
        grid = tri.Triangulation(*x[nodes, :2].T, triangles=idx.reshape(-1, 3))
        fields = [("u_t4", "CalculiX TET4"), ("u_ch", "3D C-HiDeNN"),
                  ("u_ref", "CalculiX TET10   ·   h = 0.8 mm")]
        fig, axes = plt.subplots(1, 3, figsize=(12, 3.95), layout="constrained")
        for ax, (key, title) in zip(axes, fields):
            colors = ax.tripcolor(grid, data[key][nodes, 2], shading="gouraud",
                                  cmap="viridis", vmin=0, vmax=3.6)
            ax.set_aspect("equal")
            ax.set_title(title, fontsize=12, weight="semibold", pad=10, color="#162c41")
            ax.axis("off")
        bar = fig.colorbar(colors, ax=axes, orientation="horizontal", shrink=0.6,
                           aspect=45, pad=0.04, ticks=np.arange(7)*0.6)
        bar.outline.set_visible(False)
        bar.set_label("Bottom surface   ·   z displacement (mm)   ·   common vertices", fontsize=11)
        fig.savefig(path.with_suffix(".png"), dpi=140, bbox_inches="tight")
        plt.close(fig)


if __name__ == "__main__":
    plot(Path(__file__).with_name("results_chidenn_housing.npz"))
