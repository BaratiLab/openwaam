"""Render the impeller model: shaded views from the STL mesh plus the meridional drawing."""
import numpy as np, pickle
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image
import pybullet as p
from openwaam.parts import Impeller
P = pickle.load(open("plan.pkl", "rb")); imp = P["imp"]
tris = imp.save_stl("impeller.stl")
print("triangles", len(tris), "bbox mm", (tris.reshape(-1,3).max(0)-tris.reshape(-1,3).min(0))*1e3)
cid = p.connect(p.DIRECT)
vs = p.createVisualShape(p.GEOM_MESH, fileName="impeller.stl", rgbaColor=[0.74, 0.76, 0.79, 1], specularColor=[0.6, 0.6, 0.6])
p.createMultiBody(0, -1, vs, basePosition=[0, 0, 0])
def shot(yaw, pitch, dist=0.42, W=900, H=760):
    view = p.computeViewMatrixFromYawPitchRoll([0, 0, 0.028], dist, yaw, pitch, 0, 2)
    proj = p.computeProjectionMatrixFOV(34, W / H, 0.02, 5)
    im = p.getCameraImage(W, H, view, proj, renderer=p.ER_TINY_RENDERER, shadow=1, lightDirection=[0.5, -0.6, 1.2])
    return np.reshape(np.asarray(im[2], dtype=np.uint8), (H, W, 4))[:, :, :3]
a, b = shot(35, -38), shot(0, -89.9, 0.40)
Image.fromarray(np.concatenate([a, b], 1)).save("impeller_model.png")
fig, ax = plt.subplots(1, 2, figsize=(12, 5.2))
z = np.linspace(0, imp.height, 400); r = np.linspace(imp.r_nose, imp.radius, 300)
ax[0].fill_betweenx(z*1e3, imp.r_bore*1e3, imp.r_hub(z)*1e3, color="#9aa4b0", label="hub")
ax[0].fill_between(r*1e3, imp.z_hub(r)*1e3, imp.z_shroud(r)*1e3, color="#e2622b", alpha=0.55, label="blade")
ax[0].plot(r*1e3, imp.z_shroud(r)*1e3, color="#b3401a")
lh = P["lh"]
for k in range(0, 37, 4): ax[0].axhline(k*lh*1e3, color="k", lw=0.3, alpha=0.4)
ax[0].set_aspect("equal"); ax[0].set_xlabel("radius (mm)"); ax[0].set_ylabel("z (mm)"); ax[0].set_xlim(0, 105)
ax[0].set_title("Meridional section (thin lines: every 4th layer)"); ax[0].legend(loc="upper right")
L = imp.layers(lh, P["so"])
for k, c in ((1, "#9aa4b0"), (8, "#e2622b"), (22, "#2b6fe2")):
    for n, loop in enumerate(L[k]):
        ax[1].plot(loop[:, 0]*1e3, loop[:, 1]*1e3, color=c, lw=0.9, label=f"layer {k+1}, z = {(k+1)*lh*1e3:.0f} mm" if n == 0 else None)
ax[1].set_aspect("equal"); ax[1].set_title("Bead centrelines in three layers"); ax[1].legend(loc="upper right", fontsize=8)
ax[1].set_xlabel("x (mm)"); ax[1].set_ylabel("y (mm)")
fig.tight_layout(); fig.savefig("impeller_drawing.png", dpi=130)
