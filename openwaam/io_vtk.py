"""Minimal dependency-free VTK writer (legacy STRUCTURED_POINTS, binary).

Files open directly in ParaView or VisIt.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np


def write_vti_legacy(path, origin, spacing, cell_data: dict[str, np.ndarray]):
    """Write cell-centred fields on a uniform grid.

    cell_data arrays have shape (nx, ny, nz) for scalars or (nx, ny, nz, 3)
    for vectors.
    """
    path = Path(path)
    first = next(iter(cell_data.values()))
    nx, ny, nz = first.shape[:3]
    spacing = np.broadcast_to(np.asarray(spacing, dtype=float), (3,))
    with open(path, "wb") as f:
        f.write(b"# vtk DataFile Version 3.0\nOpenWAAM\nBINARY\n")
        f.write(b"DATASET STRUCTURED_POINTS\n")
        f.write(f"DIMENSIONS {nx + 1} {ny + 1} {nz + 1}\n".encode())
        f.write(f"ORIGIN {origin[0]:.9g} {origin[1]:.9g} {origin[2]:.9g}\n".encode())
        f.write(f"SPACING {spacing[0]:.9g} {spacing[1]:.9g} {spacing[2]:.9g}\n".encode())
        f.write(f"CELL_DATA {nx * ny * nz}\n".encode())
        for name, arr in cell_data.items():
            arr = np.asarray(arr)
            if arr.ndim == 3:
                f.write(f"SCALARS {name} float 1\nLOOKUP_TABLE default\n".encode())
                f.write(arr.transpose(2, 1, 0).astype(">f4").tobytes())
            else:
                f.write(f"VECTORS {name} float\n".encode())
                f.write(arr.transpose(2, 1, 0, 3).astype(">f4").tobytes())
            f.write(b"\n")
    return path
