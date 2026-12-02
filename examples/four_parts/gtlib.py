"""Ground-truth test parts as voxel solids (1.5 mm), and orthographic renders of them."""
import numpy as np, pybullet as pb
from openwaam.solids import VoxelSolid
H = 1.5e-3
def grid(X, Y, Z):
    nx, ny, nz = (int(round(v / H)) for v in (X, Y, Z))
    return np.meshgrid((np.arange(nx) + 0.5) * H - X / 2, (np.arange(ny) + 0.5) * H - Y / 2, (np.arange(nz) + 0.5) * H, indexing="ij")
def nozzle():
    z = np.array([0, 0.010, 0.010, 0.060, 0.100]); r = np.array([0.060, 0.060, 0.045, 0.030, 0.030])
    return VoxelSolid.revolve(z, r, np.full(5, 0.018), h=H, name="flanged nozzle")
def plate():
    x, y, z = grid(0.150, 0.100, 0.024)
    m = (np.abs(x) < 0.070) & (np.abs(y) < 0.045)
    m &= ~((np.abs(x) > 0.055) & (np.abs(y) > 0.030) & (np.hypot(np.abs(x) - 0.055, np.abs(y) - 0.030) > 0.015))
    for cx in (-0.045, 0.045): m &= np.hypot(x - cx, y) > 0.011
    m &= ~((np.abs(x) < 0.018) & (np.abs(y) < 0.007))
    return VoxelSolid(m, H, "plate with holes").trimmed()
def gusset():
    x, y, z = grid(0.120, 0.080, 0.090)
    base = z < 0.014; wall = x < -0.046
    gus = (np.abs(y) < 0.007) & (z < 0.014 + (0.076) * (1 - (x + 0.046) / 0.090)) & (x >= -0.046) & (x < 0.044)
    return VoxelSolid(base | wall | gus, H, "gusseted bracket").trimmed()
def tee():
    x, y, z = grid(0.150, 0.070, 0.120)
    xs = x + 0.040
    r1 = np.hypot(xs, y); stem = (r1 < 0.030) & (r1 > 0.020)
    r2 = np.hypot(y, z - 0.060); branch = (r2 < 0.025) & (r2 > 0.016) & (xs > 0.0) & (xs < 0.105) & (r1 >= 0.030)
    return VoxelSolid(stem | branch, H, "pipe tee").trimmed()
PARTS = dict(nozzle=nozzle, plate=plate, gusset=gusset, tee=tee)
def render(stl, view, W=700, Hh=700, span=0.19, target_z=0.05):
    c = pb.connect(pb.DIRECT)
    pb.createMultiBody(0, -1, pb.createVisualShape(pb.GEOM_MESH, fileName=stl, rgbaColor=[0.62, 0.64, 0.68, 1], specularColor=[0.3] * 3, physicsClientId=c), physicsClientId=c)
    D = 6.0; fov = np.degrees(2 * np.arctan(span / 2 / D)); t = [0, 0, target_z]
    eye, up = {"front": ([0, -D, target_z], [0, 0, 1]), "side": ([D, 0, target_z], [0, 0, 1]), "top": ([0, 0, D + target_z], [0, 1, 0]),
               "iso": ([0.6 * D, -0.6 * D, 0.45 * D + target_z], [0, 0, 1])}[view]
    V = pb.computeViewMatrix(eye, t, up, physicsClientId=c); P = pb.computeProjectionMatrixFOV(fov, W / Hh, D - 1, D + 1, physicsClientId=c)
    im = pb.getCameraImage(W, Hh, V, P, renderer=pb.ER_TINY_RENDERER, shadow=0, lightDirection=[0.3, -0.6, 1.0], physicsClientId=c)
    rgb = np.reshape(np.asarray(im[2], dtype=np.uint8), (Hh, W, 4))[:, :, :3].copy()
    rgb[np.reshape(np.asarray(im[3]), (Hh, W)) >= 0.99999] = 255
    pb.disconnect(c); return rgb
