"""One mean membrane gradient per shell, from shared edge traces.

The surface divergence theorem converts the integral of a shape gradient
into boundary integrals of its values. Neighbours use the same convolution
trace with opposite flux on a flat patch. Curved cells use local conormals.
"""

from collections import defaultdict
import numpy as np
from ..shell_patch import _patch


def unit(vector):
    size = np.linalg.norm(vector)
    if not size > 1.0e-12:
        raise ValueError("degenerate shell")
    return vector / size


def derivatives(x, quads):
    X = x[quads]
    tangent = (X[:, 1] + X[:, 2] - X[:, 0] - X[:, 3]) * 0.5
    axial = (X[:, 2] + X[:, 3] - X[:, 0] - X[:, 1]) * 0.5
    vectors = np.cross(tangent, axial)
    area = np.linalg.norm(vectors, axis=1)
    if (area < 1.0e-9).any():
        raise ValueError("zero projected area")
    normals = vectors / area[:, None]
    tangent /= np.linalg.norm(tangent, axis=1)[:, None]
    frames = np.stack([tangent, np.cross(normals, tangent)], axis=2)
    edges = defaultdict(list)
    neighbours = defaultdict(set)
    for e, q in enumerate(quads):
        for i, j in zip(q, np.roll(q, -1)):
            if i == j:
                continue
            neighbours[i].add(e)
            edges[min(i, j), max(i, j)].append((e, 1 if i < j else -1))
    rows = [{} for _ in quads]
    # Retain the original normal cutoff and patch support radius.
    for (i, j), sides in edges.items():
        average = {i: 0.5, j: 0.5}
        line = x[j] - x[i]
        if len(sides) == 2:
            a, b = (normals[s[0]] for s in sides)
            if abs(a @ b) > 0.94:
                mean = unit(a + b if a @ b > 0 else a - b)
                axis = unit(line)
                frame = np.column_stack((axis, unit(np.cross(mean, axis))))
                average = {}
                # Linear blending of endpoint RPI values at two Gauss points.
                for corner in (i, j):
                    patch = {
                        n
                        for e in neighbours[corner]
                        if abs(normals[e] @ mean) > 0.94
                        for n in quads[e]
                    }
                    nodes = [corner, *sorted(patch - {corner})]
                    for z in (-1 / np.sqrt(3), 1 / np.sqrt(3)):
                        point = (x[i] + x[j] + z * line) * 0.5
                        local = (x[nodes] - point) @ frame
                        w = _patch(tuple(local.round(9).ravel()))[:, 0]
                        blend = (1 - z if corner == i else 1 + z) * 0.25
                        for node, value in zip(nodes, w):
                            average[node] = average.get(node, 0.0) + blend * value
        # Exterior boundaries and creases use the linear edge trace.
        for e, sign in sides:
            flux = (np.cross(line, normals[e]) @ frames[e]) * (sign / area[e])
            for node, w in average.items():
                rows[e][node] = rows[e].get(node, 0.0) + flux * w
    ptr = np.cumsum([0] + [len(r) for r in rows], dtype=np.int32)
    idx = np.array([i for r in rows for i in r], np.int32)
    g = np.array([v for r in rows for v in r.values()])
    # The exact sum vanishes. Remove roundoff before metric normalization.
    g[ptr[:-1]] -= np.add.reduceat(g, ptr[:-1])
    J = np.add.reduceat(
        (x[idx] - np.repeat(X[:, 0], np.diff(ptr), axis=0))[:, :, None] * g[:, None, :],
        ptr[:-1],
    )
    norm = np.linalg.inv(np.linalg.cholesky(J.transpose(0, 2, 1) @ J)).transpose(
        0, 2, 1
    )
    g = np.einsum("ij,ijk->ik", g, np.repeat(norm, np.diff(ptr), axis=0))
    return ptr, idx, np.ascontiguousarray(g), area
