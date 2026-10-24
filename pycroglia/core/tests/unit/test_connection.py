import numpy as np
import pytest
from skimage.morphology import skeletonize
from pycroglia.core.connection import (
    connect_points_along_path,
    _connect_points_along_path_reference,
    Point,
)


def _same_as_reference(vol, start, end):
    """Both implementations give the same mask, or both raise the same ValueError."""
    try:
        ref = _connect_points_along_path_reference(vol, start, end)
    except ValueError as exc:
        with pytest.raises(ValueError, match=str(exc)):
            connect_points_along_path(vol, start, end)
        return "no path"
    new = connect_points_along_path(vol, start, end)
    assert new.dtype == ref.dtype
    np.testing.assert_array_equal(new, ref)
    return "path"


@pytest.mark.parametrize("seed", range(6))
def test_equals_reference_random_volumes(seed):
    """Random foreground (many loops, ties between shortest paths, disconnected parts):
    the graph BFS returns exactly the reference mask for random start / end pairs."""
    rng = np.random.default_rng(seed)
    vol = rng.random((10, 14, 14)) < 0.3
    fg = np.argwhere(vol)
    outcomes = set()
    for _ in range(15):
        s, e = fg[rng.integers(len(fg), size=2)]
        outcomes.add(
            _same_as_reference(
                vol, Point(z=s[0], y=s[1], x=s[2]), Point(z=e[0], y=e[1], x=e[2])
            )
        )
    assert "path" in outcomes


def test_equals_reference_skeleton():
    """Skeleton of a branched object (the case branch analysis uses): every endpoint to one centre voxel."""
    vol = np.zeros((9, 40, 40), dtype=bool)
    vol[3:6, 18:22, 2:38] = True
    vol[3:6, 2:38, 18:22] = True
    vol[2:7, 5:9, 5:35] = True
    vol[2:7, 5:35, 30:34] = True
    skel = skeletonize(vol)
    pts = np.argwhere(skel)
    centre = pts[np.argmin(np.abs(pts - pts.mean(axis=0)).sum(axis=1))]
    end = Point(z=centre[0], y=centre[1], x=centre[2])
    for p in pts[:: max(1, len(pts) // 25)]:
        _same_as_reference(skel, Point(z=p[0], y=p[1], x=p[2]), end)


def test_start_equals_end():
    vol = np.zeros((3, 3, 3), dtype=bool)
    vol[1, 1, 1] = vol[1, 1, 2] = True
    p = Point(x=1, y=1, z=1)
    assert _same_as_reference(vol, p, p) == "path"


def test_path_not_found():
    """Test that ValueError is raised when no path exists between isolated voxels.

    Scenario:
        - A 5x5x5 volume has two True voxels: (2,1,1) and (2,3,3).
        - They are disconnected, so BFS cannot find a valid path.

    Asserts:
        - Function raises ValueError ("No path found between points.")
    """
    vol = np.zeros((5, 5, 5), dtype=bool)
    vol[2, 1, 1] = True
    vol[2, 3, 3] = True

    start = Point(x=1, y=1, z=2)
    end = Point(x=3, y=3, z=2)

    with pytest.raises(ValueError, match="No path found between points"):
        connect_points_along_path(vol, start, end)


def test_simple_diagonal_path():
    """Test that a diagonal chain of True voxels is correctly traversed.

    Scenario:
        - A 5x5x5 diagonal line of True voxels from (0,0,0) to (4,4,4).
        - Start = (0,0,0), End = (4,4,4).

    Asserts:
        - Returned array is 3D mask.
        - Path connects start and end voxels.
    """
    vol = np.zeros((5, 5, 5), dtype=bool)
    for i in range(5):
        vol[i, i, i] = True

    start = Point(x=0, y=0, z=0)
    end = Point(x=4, y=4, z=4)

    mask = connect_points_along_path(vol, start, end)

    # Mask should contain a diagonal of 5 True voxels
    coords = np.argwhere(mask)
    expected = np.array([[i, i, i] for i in range(5)])

    np.testing.assert_array_equal(
        coords, expected, err_msg="Path does not follow diagonal."
    )


def test_complex_path():
    """Test that an L-shaped path is reconstructed correctly.

    Scenario:
        - A 5x5x5 volume with path:
          (2,1,1) → (2,1,2) → (2,1,3) → (2,2,3) → (2,3,3)

       - Start = (2,1,1), End = (2,3,3).

    Asserts:
        - Path mask corresponds to expected coordinates.
    """
    vol = np.zeros((5, 5, 5), dtype=bool)
    vol[2, 1, 1] = True
    vol[2, 1, 2] = True
    vol[2, 1, 3] = True
    vol[2, 2, 3] = True
    vol[2, 3, 3] = True

    start = Point(x=1, y=1, z=2)
    end = Point(x=3, y=3, z=2)

    mask = connect_points_along_path(vol, start, end)
    coords = np.argwhere(mask)

    # BFS may take a direct 26-connected path skipping (2,1,3)
    expected_minimal = np.array(
        [
            [2, 1, 1],
            [2, 1, 2],
            [2, 2, 3],
            [2, 3, 3],
        ]
    )

    np.testing.assert_array_equal(
        coords,
        expected_minimal,
        err_msg="Path does not match expected minimal L-shape.",
    )
