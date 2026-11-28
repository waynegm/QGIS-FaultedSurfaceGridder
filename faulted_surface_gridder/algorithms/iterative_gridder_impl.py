"""Second-derivative least-squares interpolation for the iterative gridder.

This module is deliberately free of QGIS objects.  It takes a locally gridded
array (the stage-1 local grid), fault-block connectivity, and a NoData mask,
and fills the remaining active nodes by minimising the squared second
derivatives of the surface.

The minimisation is assembled as a sparse least-squares problem

    A x = b

where each row is one second-derivative stencil (``d_xx``, ``d_yy`` or
``d_xy``) with known local-grid values moved to the right-hand side.  It is
solved with :func:`scipy.sparse.linalg.lsmr`.  Faults are handled by simply
omitting stencils that cross a blocked grid edge, exactly as described by
Léger and Clochard (2020).

Multi-scale support is provided by coarse-grid construction and bilinear
upsampling; the orchestration lives in ``iterative_gridder.py``.

SciPy is imported lazily so that the plugin (and the local gridder) can load
without it; only this algorithm requires SciPy.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import numpy as np

from .helpers import GridSpec

if TYPE_CHECKING:
    from scipy.sparse import csr_matrix

# Eq. (6) of the paper weights the cross-derivative term twice relative to
# the two axial terms, so its least-squares row is scaled by sqrt(2).
CROSS_WEIGHT = math.sqrt(2.0)

SCIPY_INSTALL_HINT = (
    "The Iterative Gridding algorithm requires SciPy, which could not be "
    "imported in QGIS's Python environment. Install SciPy for the Python "
    "interpreter used by QGIS, then restart QGIS. On Windows run "
    '"<QGIS install>\\bin\\python-qgis-ltr.bat" -m pip install scipy '
    "from an elevated Command Prompt (use python-qgis.bat for non-LTR "
    "builds). On Linux install the python3-scipy package or run "
    "'python3 -m pip install scipy' with QGIS's Python."
)


def require_scipy() -> None:
    """Raise ``ImportError`` with installation guidance if SciPy is missing."""
    try:
        import scipy  # noqa: F401
        from scipy.ndimage import map_coordinates  # noqa: F401
        from scipy.sparse import csr_matrix  # noqa: F401
        from scipy.sparse.linalg import lsmr  # noqa: F401
    except ImportError as exc:
        raise ImportError(f"{SCIPY_INSTALL_HINT}\n\nOriginal error: {exc}") from exc


def coarsen_gridspec(spec: GridSpec, factor: int) -> GridSpec:
    """Return a coarser grid whose nodes are a subset of ``spec``'s nodes.

    A factor of 2 keeps every second node in each direction.  The coarse
    lattice shares the lower-left origin with the fine lattice.
    """
    factor = int(factor)
    if factor < 1:
        raise ValueError("Coarsening factor must be a positive integer")
    return GridSpec(
        spec.xmin,
        spec.ymin,
        (spec.ncols - 1) // factor + 1,
        (spec.nrows - 1) // factor + 1,
        spec.step * factor,
    )


def resolve_scale_count(spec: GridSpec, requested: int) -> int:
    """Resolve ``0 = automatic`` multi-scale level count.

    The coarsest level must still have at least one cell in each direction.
    Automatic mode aims for a handful of levels and is capped at six.
    """
    max_factor = max(1, min(spec.nrows - 1, spec.ncols - 1))
    max_levels = 1
    while max_levels < 32 and (2 ** max_levels) <= max_factor:
        max_levels += 1

    requested = int(requested)
    if requested <= 0:
        requested = min(max_levels, 6)
    return max(1, min(requested, max_levels))


def _nearest_fill(values: np.ndarray) -> np.ndarray | None:
    """Fill NaNs with the nearest finite value, or return None if none exist."""
    values = np.asarray(values, dtype=float)
    finite = np.isfinite(values)
    if finite.all():
        return values.copy()
    if not finite.any():
        return None

    from scipy.ndimage import distance_transform_edt

    indices = distance_transform_edt(
        ~finite, return_distances=False, return_indices=True
    )
    return values[tuple(indices)]


def _coarse_fine_block_reference(
    coarse_spec: GridSpec,
    fine_spec: GridSpec,
    fine_block_ids: np.ndarray,
    coarse_block_ids: np.ndarray | None = None,
) -> np.ndarray:
    """Return the fine-grid block id at every coarse-grid node position.

    Coarse nodes are normally a subset of the fine lattice, but they can be
    offset when the fine dimension is not an exact multiple of the scale
    factor.  The nearest fine node is therefore used rather than assuming a
    stride of ``factor``.

    ``coarse_block_ids``, when supplied, is used to reject values from coarse
    blocks that merge several fine blocks (a short fault can disappear on a
    coarse grid).  Such coarse values are not safe initial guesses for either
    of the fine blocks.
    """
    rows = coarse_spec.nrows
    cols = coarse_spec.ncols
    coarse_x = coarse_spec.xmin + np.arange(cols) * coarse_spec.step
    coarse_y = coarse_spec.top_y - np.arange(rows) * coarse_spec.step

    col_idx = np.rint((coarse_x - fine_spec.xmin) / fine_spec.step).astype(int)
    row_idx = np.rint((fine_spec.top_y - coarse_y) / fine_spec.step).astype(int)
    valid_c = (col_idx >= 0) & (col_idx < fine_spec.ncols)
    valid_r = (row_idx >= 0) & (row_idx < fine_spec.nrows)
    if not valid_r.any() or not valid_c.any():
        return np.full((rows, cols), -1, dtype=np.int32)

    ci = np.clip(col_idx, 0, fine_spec.ncols - 1)
    ri = np.clip(row_idx, 0, fine_spec.nrows - 1)
    reference = fine_block_ids[np.ix_(ri, ci)].astype(np.int32, copy=True)
    reference[~valid_r[:, None] | ~valid_c[None, :]] = -1

    if coarse_block_ids is None:
        return reference

    coarse_block_ids = np.asarray(coarse_block_ids)
    if coarse_block_ids.shape != (rows, cols):
        raise ValueError("coarse_block_ids shape does not match coarse_spec")
    valid = (reference >= 0) & (coarse_block_ids >= 0)
    if not valid.any():
        return np.full((rows, cols), -1, dtype=np.int32)

    # A coarse label that covers more than one fine block is ambiguous and is
    # discarded; unique labels are remapped to their fine-block id.
    mapping: dict[int, set[int]] = {}
    for coarse_id, fine_id in zip(coarse_block_ids[valid], reference[valid]):
        mapping.setdefault(int(coarse_id), set()).add(int(fine_id))
    result = np.full((rows, cols), -1, dtype=np.int32)
    for coarse_id, fine_ids in mapping.items():
        if len(fine_ids) == 1:
            result[coarse_block_ids == coarse_id] = next(iter(fine_ids))
    return result


def upsample_grid(
    coarse_values: np.ndarray,
    coarse_spec: GridSpec,
    fine_spec: GridSpec,
    fine_block_ids: np.ndarray | None = None,
    coarse_block_ids: np.ndarray | None = None,
) -> np.ndarray | None:
    """Bilinearly upsample a coarse grid to ``fine_spec`` node coordinates.

    Returns ``None`` when the coarse grid has no finite values.  The
    interpolation is only used as an initial guess; the fine-grid solve still
    enforces the exact fault and NoData masks.

    When ``fine_block_ids`` is supplied the interpolation is performed
    separately for each block.  A coarse value is then only used to initialise
    fine nodes in the same fault block, so the initial guess cannot carry a
    value across a fault.  Fine blocks with no coarse support are left NaN and
    fall back to their block mean in the solver.
    """
    coarse_values = np.asarray(coarse_values, dtype=float)
    if coarse_values.shape != (coarse_spec.nrows, coarse_spec.ncols):
        raise ValueError("coarse_values shape does not match coarse_spec")

    from scipy.ndimage import map_coordinates

    fine_x, fine_y = fine_spec.nodes()
    col_coords = (fine_x - coarse_spec.xmin) / coarse_spec.step
    row_coords = (coarse_spec.top_y - fine_y) / coarse_spec.step

    if fine_block_ids is None:
        filled = _nearest_fill(coarse_values)
        if filled is None:
            return None
        return map_coordinates(
            filled,
            [row_coords, col_coords],
            order=1,
            mode="nearest",
            prefilter=False,
        )

    fine_block_ids = np.asarray(fine_block_ids)
    if fine_block_ids.shape != (fine_spec.nrows, fine_spec.ncols):
        raise ValueError("fine_block_ids shape does not match fine_spec")

    reference = _coarse_fine_block_reference(
        coarse_spec, fine_spec, fine_block_ids, coarse_block_ids
    )
    result = np.full(
        (fine_spec.nrows, fine_spec.ncols), np.nan, dtype=float
    )
    for block in np.unique(reference):
        if block < 0:
            continue
        target = fine_block_ids == block
        if not target.any():
            continue
        block_values = np.where(
            (reference == block) & np.isfinite(coarse_values),
            coarse_values,
            np.nan,
        )
        filled = _nearest_fill(block_values)
        if filled is None:
            continue
        upsampled = map_coordinates(
            filled,
            [row_coords, col_coords],
            order=1,
            mode="nearest",
            prefilter=False,
        )
        result[target] = upsampled[target]

    if not np.isfinite(result).any():
        return None
    return result


def _append_stencil_rows(
    valid: np.ndarray,
    coefficients: list[float],
    unknowns: list[np.ndarray],
    known_values: list[np.ndarray],
    unknown_indices: list[np.ndarray],
    weight: float,
    row_offset: int,
    row_parts: list[np.ndarray],
    col_parts: list[np.ndarray],
    data_parts: list[np.ndarray],
    rhs_parts: list[np.ndarray],
) -> int:
    """Append sparse rows for one vectorised stencil family."""
    any_unknown = np.zeros(valid.shape, dtype=bool)
    for unknown in unknowns:
        any_unknown |= unknown
    row_mask = valid & any_unknown
    if not row_mask.any():
        return row_offset

    r_idx, c_idx = np.nonzero(row_mask)
    row_numbers = row_offset + np.arange(r_idx.size)
    rhs = np.zeros(r_idx.size, dtype=float)

    for coefficient, unknown, known, indices in zip(
        coefficients, unknowns, known_values, unknown_indices
    ):
        selected = unknown[r_idx, c_idx]
        if selected.any():
            row_parts.append(row_numbers[selected])
            col_parts.append(indices[r_idx[selected], c_idx[selected]])
            data_parts.append(
                np.full(int(selected.sum()), weight * coefficient)
            )
        rhs += coefficient * known[r_idx, c_idx]

    rhs_parts.append(weight * (-rhs))
    return row_offset + r_idx.size


def build_least_squares_system(
    gridspec: GridSpec,
    values: np.ndarray,
    active: np.ndarray,
    known: np.ndarray,
    unknown: np.ndarray,
    blocked_h: np.ndarray,
    blocked_v: np.ndarray,
    block_ids: np.ndarray,
) -> tuple[csr_matrix, np.ndarray]:
    """Assemble the sparse second-derivative least-squares system.

    ``values`` supplies the known node values.  ``active``, ``known`` and
    ``unknown`` are boolean node masks; known values are eliminated from the
    left-hand side and moved to the right-hand side.

    A stencil is omitted when any of its nodes belongs to a different fault
    block.  This is stricter than looking only at blocked edges: a trace that
    passes exactly through a grid vertex can separate two diagonal nodes
    without blocking any of the four edges of that cell, and the cross
    derivative stencil would otherwise couple them.
    """
    rows = gridspec.nrows
    cols = gridspec.ncols
    if values.shape != (rows, cols):
        raise ValueError("values shape does not match gridspec")
    if blocked_h.shape != (rows, max(cols - 1, 0)):
        raise ValueError("blocked_h shape does not match gridspec")
    if blocked_v.shape != (max(rows - 1, 0), cols):
        raise ValueError("blocked_v shape does not match gridspec")
    if block_ids.shape != (rows, cols):
        raise ValueError("block_ids shape does not match gridspec")

    from scipy.sparse import csr_matrix

    unknown_index = np.full((rows, cols), -1, dtype=np.int64)
    n_unknown = int(unknown.sum())
    if n_unknown:
        unknown_index[unknown] = np.arange(n_unknown)

    row_parts: list[np.ndarray] = []
    col_parts: list[np.ndarray] = []
    data_parts: list[np.ndarray] = []
    rhs_parts: list[np.ndarray] = []
    row_offset = 0

    # d_xx at (r, c): f[r, c-1] - 2 f[r, c] + f[r, c+1].
    same_block = (
        (block_ids[:, :-2] == block_ids[:, 1:-1])
        & (block_ids[:, 1:-1] == block_ids[:, 2:])
    )
    valid = (
        active[:, :-2]
        & active[:, 1:-1]
        & active[:, 2:]
        & ~blocked_h[:, :-1]
        & ~blocked_h[:, 1:]
        & same_block
    )
    row_offset = _append_stencil_rows(
        valid,
        [1.0, -2.0, 1.0],
        [unknown[:, :-2], unknown[:, 1:-1], unknown[:, 2:]],
        [
            np.where(known[:, :-2], values[:, :-2], 0.0),
            np.where(known[:, 1:-1], values[:, 1:-1], 0.0),
            np.where(known[:, 2:], values[:, 2:], 0.0),
        ],
        [
            np.where(unknown[:, :-2], unknown_index[:, :-2], -1),
            np.where(unknown[:, 1:-1], unknown_index[:, 1:-1], -1),
            np.where(unknown[:, 2:], unknown_index[:, 2:], -1),
        ],
        1.0,
        row_offset,
        row_parts,
        col_parts,
        data_parts,
        rhs_parts,
    )

    # d_yy at (r, c): f[r-1, c] - 2 f[r, c] + f[r+1, c].
    same_block = (
        (block_ids[:-2, :] == block_ids[1:-1, :])
        & (block_ids[1:-1, :] == block_ids[2:, :])
    )
    valid = (
        active[:-2, :]
        & active[1:-1, :]
        & active[2:, :]
        & ~blocked_v[:-1, :]
        & ~blocked_v[1:, :]
        & same_block
    )
    row_offset = _append_stencil_rows(
        valid,
        [1.0, -2.0, 1.0],
        [unknown[:-2, :], unknown[1:-1, :], unknown[2:, :]],
        [
            np.where(known[:-2, :], values[:-2, :], 0.0),
            np.where(known[1:-1, :], values[1:-1, :], 0.0),
            np.where(known[2:, :], values[2:, :], 0.0),
        ],
        [
            np.where(unknown[:-2, :], unknown_index[:-2, :], -1),
            np.where(unknown[1:-1, :], unknown_index[1:-1, :], -1),
            np.where(unknown[2:, :], unknown_index[2:, :], -1),
        ],
        1.0,
        row_offset,
        row_parts,
        col_parts,
        data_parts,
        rhs_parts,
    )

    # d_xy on a 2x2 cell: f[r,c] + f[r+1,c+1] - f[r+1,c] - f[r,c+1].
    same_block = (
        (block_ids[:-1, :-1] == block_ids[:-1, 1:])
        & (block_ids[:-1, :-1] == block_ids[1:, :-1])
        & (block_ids[:-1, :-1] == block_ids[1:, 1:])
    )
    valid = (
        active[:-1, :-1]
        & active[:-1, 1:]
        & active[1:, :-1]
        & active[1:, 1:]
        & ~blocked_h[:-1, :]
        & ~blocked_h[1:, :]
        & ~blocked_v[:, :-1]
        & ~blocked_v[:, 1:]
        & same_block
    )
    row_offset = _append_stencil_rows(
        valid,
        [1.0, -1.0, -1.0, 1.0],
        [
            unknown[:-1, :-1],
            unknown[:-1, 1:],
            unknown[1:, :-1],
            unknown[1:, 1:],
        ],
        [
            np.where(known[:-1, :-1], values[:-1, :-1], 0.0),
            np.where(known[:-1, 1:], values[:-1, 1:], 0.0),
            np.where(known[1:, :-1], values[1:, :-1], 0.0),
            np.where(known[1:, 1:], values[1:, 1:], 0.0),
        ],
        [
            np.where(unknown[:-1, :-1], unknown_index[:-1, :-1], -1),
            np.where(unknown[:-1, 1:], unknown_index[:-1, 1:], -1),
            np.where(unknown[1:, :-1], unknown_index[1:, :-1], -1),
            np.where(unknown[1:, 1:], unknown_index[1:, 1:], -1),
        ],
        CROSS_WEIGHT,
        row_offset,
        row_parts,
        col_parts,
        data_parts,
        rhs_parts,
    )

    if not data_parts:
        return csr_matrix((0, n_unknown), dtype=float), np.empty(0)

    matrix = csr_matrix(
        (
            np.concatenate(data_parts),
            (np.concatenate(row_parts), np.concatenate(col_parts)),
        ),
        shape=(row_offset, n_unknown),
    )
    rhs = np.concatenate(rhs_parts)
    return matrix, rhs


def _classify_blocks(
    block_ids: np.ndarray,
    active: np.ndarray,
    known: np.ndarray,
    values: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Split active nodes into solvable, fallback-mean and no-data blocks."""
    rows, cols = block_ids.shape
    solvable = np.zeros((rows, cols), dtype=bool)
    fallback = np.zeros((rows, cols), dtype=bool)
    no_data = np.zeros((rows, cols), dtype=bool)
    block_mean = np.full((rows, cols), np.nan, dtype=float)

    block_values = block_ids[active]
    if block_values.size == 0:
        return solvable, fallback, no_data, block_mean

    for block_id in np.unique(block_values):
        block_mask = (block_ids == block_id) & active
        known_mask = block_mask & known
        n_known = int(known_mask.sum())
        if n_known == 0:
            no_data |= block_mask
            continue

        block_mean[block_mask] = float(np.mean(values[known_mask]))

        if n_known >= 3:
            r_idx, c_idx = np.nonzero(known_mask)
            design = np.column_stack(
                (np.ones(n_known), c_idx, r_idx)
            )
            if np.linalg.matrix_rank(design) >= 3:
                solvable |= block_mask
                continue

        fallback |= block_mask

    return solvable, fallback, no_data, block_mean


def iterative_gridder_impl(
    gridspec: GridSpec,
    local_grid: np.ndarray,
    block_ids: np.ndarray,
    blocked_h: np.ndarray,
    blocked_v: np.ndarray,
    nodata_mask: np.ndarray,
    iterations: int = 100,
    tolerance: float = 1e-6,
    initial: np.ndarray | None = None,
    feedback=None,
) -> np.ndarray:
    """Fill non-local nodes by minimising second derivatives.

    ``local_grid`` is the stage-1 local gridding result; its finite values are
    hard constraints.  Fault blocks with fewer than three independent known
    nodes are filled with their mean, while blocks with no known nodes remain
    NaN.
    """
    rows = gridspec.nrows
    cols = gridspec.ncols
    local_grid = np.asarray(local_grid, dtype=float)
    if local_grid.shape != (rows, cols):
        raise ValueError("local_grid shape does not match gridspec")
    if nodata_mask.shape != (rows, cols):
        raise ValueError("nodata_mask shape does not match gridspec")

    active = (block_ids >= 0) & ~np.asarray(nodata_mask, dtype=bool)
    known = active & np.isfinite(local_grid)
    result = local_grid.copy()
    result[~active] = np.nan

    solvable, fallback, no_data, block_mean = _classify_blocks(
        block_ids, active, known, local_grid
    )

    # Underconstrained blocks are completed with their local mean.
    fallback_unknown = fallback & ~known
    if fallback_unknown.any():
        result[fallback_unknown] = block_mean[fallback_unknown]
        if feedback is not None:
            feedback.pushWarning(
                f"{int(np.unique(block_ids[fallback]).size)} fault block(s) "
                "have fewer than 3 independent data nodes; filled with their "
                "mean value"
            )

    if no_data.any() and feedback is not None:
        feedback.pushWarning(
            f"{int(np.unique(block_ids[no_data]).size)} fault block(s) "
            "contain no data and remain NoData"
        )

    solvable_known = solvable & known
    solvable_unknown = solvable & ~known
    n_unknown = int(solvable_unknown.sum())
    if n_unknown == 0:
        result[~active] = np.nan
        return result

    matrix, rhs = build_least_squares_system(
        gridspec,
        result,
        solvable,
        solvable_known,
        solvable_unknown,
        blocked_h,
        blocked_v,
        block_ids,
    )

    if matrix.shape[0] == 0:
        if feedback is not None:
            feedback.pushWarning(
                "No second-derivative equations were available; "
                "unconstrained nodes were filled with their block mean"
            )
        result[solvable_unknown] = block_mean[solvable_unknown]
        result[~active] = np.nan
        return result

    base = block_mean[solvable_unknown]
    base = np.where(np.isfinite(base), base, 0.0)
    if initial is None:
        x0 = base
    else:
        initial = np.asarray(initial, dtype=float)
        if initial.shape != (rows, cols):
            raise ValueError("initial shape does not match gridspec")
        initial_values = initial[solvable_unknown]
        x0 = np.where(np.isfinite(initial_values), initial_values, base)

    max_iterations = max(1, int(iterations))
    atol = max(0.0, float(tolerance))

    from scipy.sparse.linalg import lsmr

    # The stencils are block-local, so solve each fault block on its own.
    # A single global solve can otherwise let a hard-to-converge block use up
    # the iteration budget and change an unrelated block's under-converged
    # result, which looks like leakage across the fault.
    unknown_index = np.full((rows, cols), -1, dtype=np.int64)
    unknown_index[solvable_unknown] = np.arange(n_unknown)
    x = np.empty(n_unknown, dtype=float)
    total_iterations = 0
    did_not_converge = False

    for block in np.unique(block_ids[solvable_unknown]):
        if block < 0:
            continue
        block_cols = unknown_index[block_ids == block]
        block_cols = block_cols[block_cols >= 0]
        if block_cols.size == 0:
            continue

        block_rows = np.flatnonzero(
            np.asarray(matrix[:, block_cols].getnnz(axis=1)).ravel()
        )
        if block_rows.size == 0:
            x[block_cols] = x0[block_cols]
            continue

        x_block, istop, itn, *_ = lsmr(
            matrix[block_rows][:, block_cols],
            rhs[block_rows],
            x0=x0[block_cols],
            atol=atol,
            btol=atol,
            maxiter=max_iterations,
        )
        x[block_cols] = x_block
        total_iterations += int(itn)
        did_not_converge |= istop == 7

    result[solvable_unknown] = x
    result[~active] = np.nan

    if feedback is not None:
        feedback.pushInfo(
            f"Iterative solve: {n_unknown} unknowns, {matrix.shape[0]} "
            f"equations, {total_iterations} lsmr iterations"
        )
        if did_not_converge:
            feedback.pushWarning(
                "lsmr reached the iteration limit before converging in at "
                "least one fault block; increase Solver iterations"
            )

    return result
