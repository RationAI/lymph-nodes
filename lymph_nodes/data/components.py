"""Connected components of target grids, for component-balanced training.

research-notes/ideas/lymph-nodes-component-balanced-tma.md (2026-12-17): the TMA positives are mostly large tumour areas,
the lymph node lesions to find mostly a cell or a few. A positive component is an 8-connected group of grid cells with
target >= ``threshold``; its size is counted in grid cells (~3.4 um at grid 32 of 224 px: a tumour cell of 150 um2 is
~13 cells).
"""

from __future__ import annotations

import numpy as np
from scipy import ndimage


_EIGHT = np.ones((3, 3), dtype=bool)


def component_cells(
    grid: np.ndarray,
    ignore: np.ndarray | None = None,
    small_cells: int = 39,
    threshold: float = 0.5,
) -> np.ndarray:
    """Per grid cell, the size (cells) of the positive component it belongs to; 0 outside any. float32, grid's shape.

    A component of at most ``small_cells`` cells next to (8-connected) or on a cell with ``ignore`` >= 0.5 — the TMA
    ground truth's ignore band, around faint or ambiguous epithelium — counts as 0 too: its true size is unknown (the
    rest of it may lie under the band). Larger components keep their size.
    """
    labels, n = ndimage.label(grid >= threshold, structure=_EIGHT)
    if n == 0:
        return np.zeros(grid.shape, dtype=np.float32)
    sizes = np.bincount(labels.ravel(), minlength=n + 1).astype(np.float32)
    sizes[0] = 0
    if ignore is not None and (ignore >= 0.5).any():
        near = ndimage.binary_dilation(ignore >= 0.5, structure=_EIGHT)
        touching = np.zeros(n + 1, dtype=bool)
        touching[np.unique(labels[near])] = True
        sizes[touching & (sizes <= small_cells)] = 0
        sizes[0] = 0
    return sizes[labels]


def pixels_to_cells(mask: np.ndarray, grid: int) -> np.ndarray:
    """An (H, W) boolean mask as the share of each of the (grid, grid) cells it covers (cells as cells_to_pixels)."""
    from lymph_nodes.data.augmentations import _cell_starts

    rows, cols = (_cell_starts(n, grid) for n in mask.shape[:2])
    summed = np.add.reduceat(
        np.add.reduceat(mask.astype(np.float32), rows, axis=0), cols, axis=1
    )
    counts = (
        np.diff(np.append(rows, mask.shape[0]))[:, None]
        * np.diff(np.append(cols, mask.shape[1]))[None, :]
    )
    return summed / counts
