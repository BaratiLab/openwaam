"""STL loading and planar slicing (numpy only)."""
from __future__ import annotations

import struct

import numpy as np


def load_stl(path) -> np.ndarray:
    """Return triangles as an (N, 3, 3) array. Binary and ASCII STL."""
    with open(path, "rb") as f:
        data = f.read()
    if len(data) >= 84:
        n = struct.unpack("<I", data[80:84])[0]
        if len(data) == 84 + 50 * n:
            rec = np.frombuffer(data, dtype=np.dtype([("n", "<f4", 3), ("v", "<f4", (3, 3)), ("a", "<u2")]),
                                count=n, offset=84)
            return rec["v"].astype(float)
    verts = []
    for line in data.decode("ascii", errors="ignore").splitlines():
        parts = line.split()
        if len(parts) == 4 and parts[0] == "vertex":
            verts.append([float(x) for x in parts[1:]])
    return np.array(verts).reshape(-1, 3, 3)


def save_stl(path, tris):
    tris = np.asarray(tris, dtype="<f4")
    with open(path, "wb") as f:
        f.write(b"OpenWAAM".ljust(80, b" "))
        f.write(struct.pack("<I", len(tris)))
        for t in tris:
            n = np.cross(t[1] - t[0], t[2] - t[0])
            n = n / (np.linalg.norm(n) + 1e-30)
            f.write(n.astype("<f4").tobytes() + t.tobytes() + b"\x00\x00")


def slice_mesh(tris, z, tol=1e-7):
    """Intersect a triangle mesh with the plane z = const.
    Returns a list of (N, 2) polylines (closed loops repeat their first point)."""
    d = tris[:, :, 2] - z
    d = np.where(np.abs(d) < tol, tol, d)      # nudge vertices off the plane
    segs = []
    for t, dd in zip(tris, d):
        pts = []
        for a, b in ((0, 1), (1, 2), (2, 0)):
            if dd[a] * dd[b] < 0:
                s = dd[a] / (dd[a] - dd[b])
                pts.append(t[a, :2] + s * (t[b, :2] - t[a, :2]))
        if len(pts) == 2:
            segs.append((pts[0], pts[1]))
    if not segs:
        return []
    # chain segments into loops by matching end points
    key = lambda p: (round(p[0] / 1e-6), round(p[1] / 1e-6))
    ends = {}
    for n, (a, b) in enumerate(segs):
        ends.setdefault(key(a), []).append((n, 0))
        ends.setdefault(key(b), []).append((n, 1))
    used = np.zeros(len(segs), dtype=bool)
    loops = []
    for n0 in range(len(segs)):
        if used[n0]:
            continue
        used[n0] = True
        loop = [segs[n0][0], segs[n0][1]]
        while True:
            nxt = [(n, e) for n, e in ends.get(key(loop[-1]), []) if not used[n]]
            if not nxt:
                break
            n, e = nxt[0]
            used[n] = True
            loop.append(segs[n][1 - e])
        loop = np.array(loop)
        if np.linalg.norm(loop[0] - loop[-1]) < 1e-5:
            loop[-1] = loop[0]
        loops.append(_simplify(loop))
    return loops


def _simplify(loop, tol=1e-9):
    """Drop collinear points."""
    keep = [0]
    for i in range(1, len(loop) - 1):
        a, b, c = loop[keep[-1]], loop[i], loop[i + 1]
        cr = (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])
        if abs(cr) > tol:
            keep.append(i)
    keep.append(len(loop) - 1)
    return loop[keep]
