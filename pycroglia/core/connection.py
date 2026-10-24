from dataclasses import dataclass
from numpy.typing import NDArray
from scipy.ndimage import convolve
from scipy.sparse import coo_matrix, csr_matrix
from scipy.sparse.csgraph import shortest_path
import numpy as np


@dataclass
class Point:
    """A 3D voxel coordinate in (x, y, z)."""

    x: int
    y: int
    z: int


# 26-neighbourhood offsets (all possible moves except staying in place)
CUBE = np.ones((3, 3, 3))


def _skeleton_graph(img: NDArray) -> tuple[NDArray, NDArray, csr_matrix]:
    """26-connected graph of the foreground voxels: (coords (N, 3), index volume, CSR adjacency)."""
    coords = np.argwhere(img.astype(bool))
    index = np.full(img.shape, -1, dtype=np.int64)
    index[tuple(coords.T)] = np.arange(coords.shape[0])
    shape = np.array(img.shape)
    rows, cols = [], []
    for off in [
        (dz, dy, dx)
        for dz in (-1, 0, 1)
        for dy in (-1, 0, 1)
        for dx in (-1, 0, 1)
        if (dz, dy, dx) > (0, 0, 0)
    ]:
        nb = coords + np.array(off)
        ok = np.all((nb >= 0) & (nb < shape), axis=1)
        tgt = index[tuple(nb[ok].T)]
        keep = tgt >= 0
        rows.append(np.flatnonzero(ok)[keep])
        cols.append(tgt[keep])
    r, c = np.concatenate(rows), np.concatenate(cols)
    n = coords.shape[0]
    graph = coo_matrix((np.ones(r.size), (r, c)), shape=(n, n)).tocsr()
    return coords, index, graph


def connect_points_along_path(img: NDArray, start: Point, end: Point) -> NDArray:
    """
    Compute the shortest 3D path connecting two voxels within a binary skeleton mask.

    Same result as the original two-front convolution BFS (kept as
    `_connect_points_along_path_reference`), computed as a breadth-first search on the
    26-connected graph of the foreground voxels: the returned voxels are those `v` with
    `d(start, v) + d(v, end) == d(start, end)`, i.e. every voxel on some shortest path.
    The original convolves the whole volume once per path step, which takes hours on large
    cells; this version is linear in the number of foreground voxels.

    Args:
        img (NDArray):
            3D binary array of shape `(Z, Y, X)`. Foreground voxels (path-eligible)
            must have value `True`.
        start (Point):
            Starting voxel coordinates as `(x, y, z)`. Must lie inside the foreground.
        end (Point):
            Ending voxel coordinates as `(x, y, z)`. Must lie inside the foreground.

    Returns:
        NDArray:
            A 3D uint8 mask of the same shape as `img`, where `1` marks voxels on a
            shortest connection between `start` and `end`.

    Raises:
        ValueError:
            If no continuous path of foreground voxels connects `start` and `end`.
    """
    assert img.ndim == 3, "Input must be 3D"
    assert img[start.z, start.y, start.x], "Start point must be inside skeleton"
    assert img[end.z, end.y, end.x], "End point must be inside skeleton"

    coords, index, graph = _skeleton_graph(img)
    i_start = int(index[start.z, start.y, start.x])
    i_end = int(index[end.z, end.y, end.x])
    d_start, d_end = shortest_path(
        graph, method="D", directed=False, unweighted=True, indices=[i_start, i_end]
    )
    n = d_start[i_end]
    if not np.isfinite(n):
        raise ValueError("No path found between points.")
    on_path = np.isfinite(d_start) & np.isfinite(d_end) & (d_start + d_end == n)
    mask = np.zeros(img.shape, dtype=np.uint8)
    mask[tuple(coords[on_path].T)] = 1
    return mask


def _connect_points_along_path_reference(
    img: NDArray, start: Point, end: Point
) -> NDArray:
    """
    Original implementation (pycroglia v1.0.4), kept as the reference for the tests.

    Compute the shortest 3D path connecting two voxels within a binary skeleton mask.

    This function performs a two-front **breadth-first search (BFS)** expansion
    from both `start` and `end` voxels simultaneously through a 3D binary volume.
    Expansion proceeds only through foreground voxels (`True`), and stops once
    both fronts meet, marking all voxels that belong to the minimal connecting
    region.

    The method mirrors MATLAB’s `ConnectPointsAlongPath` behavior: it iteratively
    dilates both fronts (start and end) through a 26-connected neighborhood
    until they overlap, at which point the minimal connecting path is extracted.

    Args:
        img (NDArray):
            3D binary array of shape `(Z, Y, X)`. Foreground voxels (path-eligible)
            must have value `True`.
        start (Point):
            Starting voxel coordinates as `(x, y, z)`. Must lie inside the foreground.
        end (Point):
            Ending voxel coordinates as `(x, y, z)`. Must lie inside the foreground.

    Returns:
        NDArray:
            A 3D binary mask of the same shape as `img`, where `1` (True) marks
            voxels belonging to the **shortest connection** between `start` and `end`.
            If no connection exists, raises a `ValueError`.

    Raises:
        ValueError:
            If no continuous path of foreground voxels connects `start` and `end`.
    """
    assert img.ndim == 3, "Input must be 3D"
    assert img[start.z, start.y, start.x], "Start point must be inside skeleton"
    assert img[end.z, end.y, end.x], "End point must be inside skeleton"

    # Initialize D: duplicate input image into 4D [z, y, x, 2]
    D_layer = np.where(img, np.inf, np.nan)
    D = np.stack([D_layer.copy(), D_layer.copy()], axis=-1)

    # Set start and end points to 0
    D[start.z, start.y, start.x, 0] = 0
    D[end.z, end.y, end.x, 1] = 0

    mask = D == 0
    n = 0

    # Iteratively expand mask until connection found or no more reachable voxels
    while np.isinf(D[end.z, end.y, end.x, 0]) and np.count_nonzero(mask):
        n += 1
        # Convolve mask to find neighboring voxels still at infinity
        for k in range(2):
            layer = mask[..., k].astype(float)
            layer = convolve(layer, CUBE, mode="constant", cval=0) > 0
            layer &= np.isinf(D[..., k])
            D[..., k][layer] = n
            mask[..., k] = layer

    # If endpoint still infinite, no path was found
    if np.isinf(D[end.z, end.y, end.x, 0]):
        raise ValueError("No path found between points.")
    else:
        # Combine both layers and keep only voxels where sum == n
        mask = np.sum(D, axis=-1) == n

    return mask.astype(np.uint8)
