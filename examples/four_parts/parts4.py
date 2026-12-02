"""Four more parts with known geometry: bell nozzle, crane hook, stiffened rib, flanged elbow."""
import numpy as np
from scipy import ndimage as ndi
from openwaam.solids import VoxelSolid
H = 1.5e-3
def nozzle():
    z = np.linspace(0, 0.200, 120)
    r = 0.040 + 0.080 * (1 - (1 - z / 0.200) ** 1.4)
    return VoxelSolid.shell_of_revolution(z, r, 0.006, h=H, name="bell nozzle")
def hook():
    px = 1e-3; X, Y = np.meshgrid(np.arange(300) * px, np.arange(260) * px, indexing="ij")
    m = np.zeros(X.shape, bool)
    def sweep(pts, r0, r1):
        nonlocal m
        pts = np.asarray(pts); n = len(pts)
        for i, (x, y) in enumerate(pts):
            m |= np.hypot(X - x, Y - y) <= r0 + (r1 - r0) * i / (n - 1)
    sweep([(0.150, 0.250 - 0.001 * i) for i in range(0, 90, 2)], 0.024, 0.026)          # shank
    c = np.array([0.150, 0.085]); R = 0.075
    a = np.radians(np.linspace(90, -180, 140))                                              # the hook itself, tapering to the tip
    arc = np.c_[c[0] - R + R * (1 - np.cos(a - np.pi / 2)) * 0 + c[0] * 0 + (c[0] + R * np.cos(a)) - c[0] + R * 0, c[1] + R * np.sin(a)]
    arc[:, 0] = c[0] + R * np.cos(a) * 1.0
    sweep(arc[::2], 0.030, 0.012)
    m |= np.hypot(X - 0.150, Y - 0.250) <= 0.034                                             # eye
    m &= ~(np.hypot(X - 0.150, Y - 0.250) <= 0.013)
    return VoxelSolid.extrude(m, px, 0.040, h=H, name="crane hook")
def rib():
    X, Y, Z = (int(round(v / H)) for v in (0.360, 0.150, 0.038))
    x, y, z = np.meshgrid((np.arange(X) + 0.5) * H, (np.arange(Y) + 0.5) * H, (np.arange(Z) + 0.5) * H, indexing="ij")
    t = 0.006
    base = z < 0.006
    wall = (x < t) | (x > 0.360 - t) | (y < t) | (y > 0.150 - t)
    for xs in (0.090, 0.180, 0.270): wall |= np.abs(x - xs) < t / 2
    wall |= (np.abs(y - 0.075) < t / 2)
    return VoxelSolid(base | wall, H, "stiffened rib").trimmed()
def elbow():
    X, Y, Z = (int(round(v / H)) for v in (0.250, 0.130, 0.190))
    x, y, z = np.meshgrid((np.arange(X) + 0.5) * H - 0.065, (np.arange(Y) + 0.5) * H - 0.065, (np.arange(Z) + 0.5) * H, indexing="ij")
    Rb, ro, ri = 0.110, 0.040, 0.030
    zc = 0.060                                         # straight stub, then a 90 degree bend towards +x
    stub = (z < zc) & (np.hypot(x, y) <= ro) & (np.hypot(x, y) >= ri)
    rho = np.hypot(x - Rb, z - zc)                     # distance from the bend axis (along y through (Rb, zc))
    d = np.hypot(rho - Rb, y)
    bend = (z >= zc) & (x <= Rb) & (d <= ro) & (d >= ri)
    fl1 = (z < 0.014) & (np.hypot(x, y) <= 0.060) & (np.hypot(x, y) >= ri)
    r2 = np.hypot(z - (zc + Rb), y)
    fl2 = (x > Rb) & (x < Rb + 0.014) & (r2 <= 0.060) & (r2 >= ri)
    out = (x >= Rb) & (x < Rb + 0.014) & (r2 <= ro) & (r2 >= ri)
    return VoxelSolid(stub | bend | fl1 | fl2 | out, H, "flanged elbow").trimmed()
PARTS = dict(nozzle=nozzle, hook=hook, rib=rib, elbow=elbow)
