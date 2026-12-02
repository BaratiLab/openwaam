"""The bracket in the photo, as read by eye: two arched rails over a base frame, cross struts,
a triangular web, mounting bosses. An interpretation of one photo, not a measurement."""
import numpy as np
from openwaam.solids import VoxelSolid
mm = 1e-3
L, D, Hh = 400, 170, 120          # box, mm
def arch(x0, x1, y0, y1, z0, zt, n=28, skew=0.45):
    s = np.linspace(0, 1, n)
    x = x0 + (x1 - x0) * s; y = y0 + (y1 - y0) * s
    z = z0 + (zt - z0) * np.sin(np.pi * s ** (1 - 0.35 * (skew - 0.5) * 2)) ** 0.85
    return np.c_[x, y, z]
yf, yb = 35, 135                  # front and back planes
zb = 11                           # centre height of the base members
front = arch(30, 372, yf, yf, zb, 100)
back = arch(30, 372, yb, yb, zb, 108)
at = lambda rail, x: rail[np.argmin(np.abs(rail[:, 0] - x))]
tubes = [(front, 11), (back, 11),
         # base frame
         ([(22, yf, zb), (378, yf, zb)], 7.5), ([(22, yb, zb), (378, yb, zb)], 7.5),
         ([(22, yf, zb), (22, yb, zb)], 8), ([(378, yf, zb), (378, yb, zb)], 8),
         ([(22, yf, zb), (200, 85, zb), (378, yb, zb)], 6), ([(22, yb, zb), (200, 85, zb), (378, yf, zb)], 6)]
# cross struts between the rails, and struts from the rails down to the base
for x in (110, 200, 290):
    tubes.append(([at(front, x), at(back, x)], 6.5))
for x, xb in ((110, 70), (150, 200), (250, 200), (300, 340)):
    for rail, y in ((front, yf), (back, yb)):
        tubes.append(([at(rail, x), (xb, y, zb)], 5.5))
# the fan of thin members on the right-hand side
for x, tgt in ((250, (330, 85, zb)), (300, (330, 85, zb))):
    for rail in (front, back):
        tubes.append(([at(rail, x), tgt], 4.5))
tubes.append(([(200, 85, zb), (330, 85, zb), (378, 85, zb)], 6))
plates = [((at(front, 150), at(front, 235), (200, yf, zb)), 7), ((at(back, 150), at(back, 235), (200, yb, zb)), 7)]
boss_xy = [(22, yf), (22, yb), (378, yf), (378, yb), (330, 85), (200, 85)]
bosses = [(x, y, 0, 22, 15) for x, y in boss_xy]
holes = [(x, y, 5.5) for x, y in boss_xy]
sc = lambda t: [(np.asarray(p, float) * mm, r * mm) for p, r in t]
def bracket(h=1.5e-3):
    return VoxelSolid.frame((L * mm, D * mm, Hh * mm), tubes=sc(tubes), bosses=[tuple(v * mm for v in b) for b in bosses],
                            plates=[(tuple(np.asarray(p, float) * mm for p in tri), th * mm) for tri, th in plates],
                            holes=[tuple(v * mm for v in hh) for hh in holes], h=h, name="bracket read from the photo")
if __name__ == "__main__":
    import pybullet as pb
    from PIL import Image
    s = bracket(); s.save_stl("bracket.stl")
    print("size mm", [round(1e3 * v) for v in s.size], "volume cm3", round(1e6 * s.volume()["total"], 1), "Ti kg", round(s.volume()["total"] * 4420, 2))
    b, up, tab = s.best_orientation()
    print("unsupported by build direction:", {u: round(v[0], 3) for u, v in tab.items()}, "best", up)
    c = pb.connect(pb.DIRECT)
    pb.createMultiBody(0, -1, pb.createVisualShape(pb.GEOM_MESH, fileName="bracket.stl", rgbaColor=[0.72, 0.74, 0.78, 1], specularColor=[0.5] * 3))
    V = pb.computeViewMatrix([-0.33, -0.62, 0.36], [0.02, 0.0, 0.035], [0, 0, 1]); P = pb.computeProjectionMatrixFOV(30, 1200 / 675, 0.05, 5)
    im = pb.getCameraImage(1200, 675, V, P, renderer=pb.ER_TINY_RENDERER, shadow=1, lightDirection=[-0.4, -0.7, 1.2])
    rgb = np.reshape(np.asarray(im[2], dtype=np.uint8), (675, 1200, 4))[:, :, :3].copy(); rgb[np.reshape(np.asarray(im[3]), (675, 1200)) >= 0.99999] = 255
    photo = Image.open("/mnt/user-data/uploads/047d830c-image.webp").convert("RGB").resize((1200, 675))
    Image.fromarray(np.concatenate([np.asarray(photo), rgb], 0)).save("bracket_vs_photo.png")
