from __future__ import annotations

import numpy as np
from scipy import ndimage as ndi


def instance_boundary(seg: np.ndarray, dilation: int = 1) -> np.ndarray:
    """Return a binary boundary map for touching instance labels."""
    labels = seg.astype(np.int64, copy=False)
    boundary = np.zeros(labels.shape, dtype=bool)

    for axis in range(labels.ndim):
        diff = np.diff(labels, axis=axis) != 0
        nonzero_left = np.take(labels, indices=range(labels.shape[axis] - 1), axis=axis) != 0
        nonzero_right = np.take(labels, indices=range(1, labels.shape[axis]), axis=axis) != 0
        diff &= nonzero_left | nonzero_right

        left_slices = [slice(None)] * labels.ndim
        right_slices = [slice(None)] * labels.ndim
        left_slices[axis] = slice(0, -1)
        right_slices[axis] = slice(1, None)
        boundary[tuple(left_slices)] |= diff
        boundary[tuple(right_slices)] |= diff

    if dilation > 0:
        boundary = ndi.binary_dilation(boundary, iterations=dilation)
    return boundary.astype(np.float32, copy=False)


def make_targets(seg: np.ndarray, boundary_dilation: int = 1) -> np.ndarray:
    foreground = (seg > 0).astype(np.float32, copy=False)
    boundary = instance_boundary(seg, dilation=boundary_dilation)
    return np.stack([foreground, boundary], axis=0).astype(np.float32, copy=False)
