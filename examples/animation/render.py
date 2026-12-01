"""Render the robot-to-melt-pool animation from rec.npz (see record.py)."""
import subprocess, sys, os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image, ImageDraw, ImageFont
from openwaam.robot import get_arm
from openwaam.robot.bullet import BulletCell
from openwaam.robot.kinematics import translate

W, H, FPS = 1280, 720, 30
D = np.load(sys.argv[1] if len(sys.argv) > 1 else "rec.npz")
T_SIM = D["t"]; h = float(D["h"]); Ts = float(D["Ts"])
NX, NZ = D["T"].shape[1:]; NY = D["H"].shape[2]
X0, Y0, ZS = 5.1e-3, 6e-3, 3.9e-3
FRAME = translate(1.0, 0.0, 0.35)
T_ZOOM_END = 0.35            # sim time shown by the end of the zoom
FONT = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
FONTB = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
font = lambda s, b=False: ImageFont.truetype(FONTB if b else FONT, s) if os.path.exists(FONT) else ImageFont.load_default()

def snap(t):
    return int(np.clip(np.searchsorted(T_SIM, t), 0, len(T_SIM) - 1))

def smooth(x):
    x = np.clip(x, 0, 1); return x * x * (3 - 2 * x)

# ------------------------------------------------------------------ PyBullet
arm = get_arm("abb_irb2600")
cell = BulletCell(arm, part_frame=FRAME, plate_size=(0.16, 0.10, 0.012))
p = cell.p; cid = cell.cid
wire = p.createMultiBody(0, -1, p.createVisualShape(p.GEOM_CYLINDER, radius=0.0007, length=0.016, rgbaColor=[0.85, 0.65, 0.3, 1],
                                                    physicsClientId=cid), basePosition=[0, 0, -1], physicsClientId=cid)
glow = p.createMultiBody(0, -1, p.createVisualShape(p.GEOM_SPHERE, radius=0.0026, rgbaColor=[1, 0.95, 0.6, 1],
                                                    physicsClientId=cid), basePosition=[0, 0, -1], physicsClientId=cid)
beads = []

def set_scene(q, tip_part=None, arc=False):
    cell.set_joints(q)
    if tip_part is None or not arc:
        p.resetBasePositionAndOrientation(glow, [0, 0, -1], [0, 0, 0, 1], physicsClientId=cid)
        return
    tw = FRAME @ np.r_[tip_part, 1.0]
    p.resetBasePositionAndOrientation(glow, tw[:3].tolist(), [0, 0, 0, 1], physicsClientId=cid)
    p.resetBasePositionAndOrientation(wire, [tw[0], tw[1], tw[2] + 0.008], [0, 0, 0, 1], physicsClientId=cid)
    n = int(max(tip_part[0] - 0.0005, 0) / 0.001)             # one bead slice per mm laid
    while len(beads) < n:
        k = len(beads)
        c = FRAME @ np.array([k * 0.001 + 0.0005, 0, 0.001, 1.0])
        vs = p.createVisualShape(p.GEOM_BOX, halfExtents=[0.0006, 0.0036, 0.001], rgbaColor=[1, 0.6, 0.2, 1], physicsClientId=cid)
        beads.append(p.createMultiBody(0, -1, vs, basePosition=c[:3].tolist(), physicsClientId=cid))
    for k, b in enumerate(beads):
        age = np.clip((tip_part[0] - k * 0.001) / 0.008, 0, 1)
        col = np.array([1, 0.75, 0.3]) * (1 - age) + np.array([0.45, 0.2, 0.15]) * age
        p.changeVisualShape(b, -1, rgbaColor=col.tolist() + [1], physicsClientId=cid)

def bullet(target, dist, yaw, pitch, fov):
    view = p.computeViewMatrixFromYawPitchRoll(list(map(float, target)), float(dist), float(yaw), float(pitch), 0, 2, physicsClientId=cid)
    proj = p.computeProjectionMatrixFOV(float(fov), W / H, 0.01, 20.0, physicsClientId=cid)
    img = p.getCameraImage(W, H, view, proj, renderer=p.ER_TINY_RENDERER, shadow=0, physicsClientId=cid)
    out = np.reshape(np.asarray(img[2], dtype=np.uint8), (H, W, 4))[:, :, :3].copy()
    sky = (out == 255).all(axis=2)                       # the renderer's blank background
    grad = np.linspace(0, 1, H)[:, None]
    bgc = (np.array([196, 206, 216]) * (1 - grad[..., None]) + np.array([232, 236, 240]) * grad[..., None])
    out[sky] = np.broadcast_to(bgc, (H, W, 3))[sky].astype(np.uint8)
    return out


def zoom_about(img, factor, cx=W // 2, cy=H // 2, bg=(14, 20, 27)):
    """Scale an image about a point (factor > 1 magnifies, < 1 shrinks onto bg)."""
    im = Image.fromarray(img)
    if factor >= 1:
        w, hh = W / factor, H / factor
        x0 = min(max(cx - w / 2, 0), W - w); y0 = min(max(cy - hh / 2, 0), H - hh)
        return np.asarray(im.resize((W, H), Image.BILINEAR, box=(x0, y0, x0 + w, y0 + hh)))
    w, hh = int(W * factor), int(H * factor)
    canvas = Image.new("RGB", (W, H), bg)
    canvas.paste(im.resize((w, hh), Image.BILINEAR), ((W - w) // 2, (H - hh) // 2))
    return np.asarray(canvas)

def caption(img, title, sub=None, right=None):
    im = Image.fromarray(img); d = ImageDraw.Draw(im, "RGBA")
    d.rectangle([0, H - 86, W, H], fill=(12, 16, 22, 205))
    d.text((36, H - 74), title, font=font(26, True), fill=(255, 255, 255))
    if sub: d.text((36, H - 38), sub, font=font(17), fill=(200, 208, 216))
    if right: d.text((W - 36 - d.textlength(right, font=font(17)), H - 38), right, font=font(17), fill=(255, 150, 90))
    return np.asarray(im)

Q0 = D["plan_q"][0]
OVER = dict(target=np.array([0.5, 0.0, 0.72]), dist=3.2, yaw=62.0, pitch=-16.0, fov=42.0)

def frame_approach(f, n):
    s = f / (n - 1)
    q = arm.q_home + smooth(s / 0.78) * (Q0 - arm.q_home)
    set_scene(q)
    img = bullet(OVER["target"], 3.2 - 0.5 * smooth(s), 62 - 24 * smooth(s), -16, 42)
    return caption(img, "OpenWAAM: robot and melt pool, simulated together",
                   "ABB IRB 2600-12/1.65 in PyBullet. Link inertias from the meshes, elastic gearboxes, servo on the motor encoders.")

def frame_zoom(f, n):
    s = f / (n - 1)
    ts = T_ZOOM_END * s
    i = snap(ts)
    tip = D["tip"][i]
    set_scene(D["q"][i], tip, arc=True)
    e = smooth(s / 0.82)
    tipw = (FRAME @ np.r_[tip[0], 0.0, 0.002, 1.0])[:3]
    target = OVER["target"] * (1 - e) + tipw * e
    dist = np.exp(np.log(2.7) * (1 - e) + np.log(0.17) * e)
    img = bullet(target, dist, 38 * (1 - e), -16 * (1 - e) - 11 * e, 42 - 6 * e)
    if s > 0.8:                                   # keep pushing in digitally while the fluid view fades up
        img = zoom_about(img, 1 + 3.5 * smooth((s - 0.8) / 0.2) ** 2, W // 2, H // 2)
    img = caption(img, "Zooming in on the arc", "The arm weaves the torch 2 mm to each side at 3 Hz.",
                  f"t = {ts:5.3f} s   slowed 14x")
    if s > 0.8:                                   # crossfade into the fluid solver's view
        a = smooth((s - 0.8) / 0.2)
        pool = zoom_about(frame_pool_at(ts), 0.55 + 0.45 * a)
        img = (img * (1 - a) + pool * a).astype(np.uint8)
    return img

# ------------------------------------------------------------------ melt pool
BG = "#0e141b"
fig = plt.figure(figsize=(W / 100, H / 100), dpi=100, facecolor=BG)
xs = (np.arange(NX) + 0.5) * h * 1e3 - X0 * 1e3
zs = (np.arange(NZ) + 0.5) * h * 1e3 - ZS * 1e3
ys = (np.arange(NY) + 0.5) * h * 1e3 - Y0 * 1e3
EXT = [xs[0] - h * 500, xs[-1] + h * 500, zs[0] - h * 500, zs[-1] + h * 500]

def frame_pool_at(ts):
    i = snap(ts)
    fig.clf()
    ax = fig.add_axes([0.055, 0.365, 0.865, 0.53])
    a, T, u, w = D["a"][i], D["T"][i], D["u"][i], D["w"][i]
    ax.set_facecolor("#1b2733")
    im = ax.imshow(T.T, origin="lower", extent=EXT, cmap="inferno", vmin=300, vmax=2600,
                   interpolation="bilinear", aspect="equal")
    ap = np.pad(a, 1, mode="edge"); ap[:, -1] = 0.0
    xp = np.r_[xs[0] - h * 1e3, xs, xs[-1] + h * 1e3]; zp = np.r_[zs[0] - h * 1e3, zs, zs[-1] + h * 1e3]
    ax.contourf(xp, zp, ap.T, levels=[-1, 0.5], colors=["#1b2733"])         # gas covers everything that is not metal
    ax.contour(xp, zp, ap.T, levels=[0.5], colors="#7fd6ff", linewidths=1.6)
    liq = (a > 0.5) & (T > Ts)
    if liq.any():
        ax.contour(xs, zs, np.where(a > 0.5, T, 0).T, levels=[Ts], colors="white", linewidths=1.3)
        k = 2
        U = np.where(liq, u, np.nan).T[::k, ::k]; Wv = np.where(liq, w, np.nan).T[::k, ::k]
        ax.quiver(xs[::k], zs[::k], U, Wv, color="#9dff7a", scale=7, width=0.0022, headwidth=3.5)
    tip = D["tip"][i]
    tx, tz = tip[0] * 1e3, tip[2] * 1e3
    off = 1.0 - min(abs(tip[1]) / 0.004, 0.75)          # torch fades as the weave carries it out of the section plane
    ax.plot([tx, tx], [tz, tz + 15], color="#d8a657", lw=2.2, alpha=off, solid_capstyle="butt")        # wire
    ax.add_patch(plt.Polygon([(tx - 0.9, tz + 4.6), (tx + 0.9, tz + 4.6), (tx + 1.7, tz + 6.0), (tx + 1.7, tz + 20), (tx - 1.7, tz + 20), (tx - 1.7, tz + 6.0)],
                             closed=True, facecolor="#b87333", edgecolor="#e0a060", lw=0.8, alpha=off, zorder=3))   # contact tip
    ax.scatter([tx], [max(tz, D["H"][i][min(max(int((tip[0] + X0) / h), 0), NX - 1), NY // 2] * 1e3)], s=260, color="#fff3c4", alpha=0.55 * off, zorder=4, linewidths=0)
    ax.set_xlim(xs[0], xs[-1]); ax.set_ylim(-2.4, 7.6)
    ax.tick_params(colors="#9fb0c0", labelsize=9)
    for s_ in ax.spines.values(): s_.set_color("#3a4a5a")
    ax.set_ylabel("height above plate (mm)", color="#9fb0c0", fontsize=10)
    cax = fig.add_axes([0.932, 0.365, 0.012, 0.53]); cb = fig.colorbar(im, cax=cax); cb.ax.tick_params(colors="#9fb0c0", labelsize=8)
    cb.set_label("temperature (K)", color="#9fb0c0", fontsize=9)
    fig.text(0.055, 0.945, "Melt pool under the robot's torch: free-surface flow solver", color="white", fontsize=17, weight="bold")
    fig.text(0.92, 0.948, f"t = {T_SIM[i]:5.3f} s   slowed 11x", color="#ff965a", fontsize=11, ha="right")
    fig.text(0.055, 0.918, "section along the bead centreline, millimetres.  blue: free surface   white: melting front   arrows: liquid metal velocity", color="#9fb0c0", fontsize=9.5)
    # top view
    ax2 = fig.add_axes([0.055, 0.06, 0.36, 0.215]); ax2.set_facecolor("#1b2733")
    ax2.imshow(D["H"][i].T * 1e3, origin="lower", extent=[EXT[0], EXT[1], ys[0], ys[-1]], cmap="viridis", vmin=0, vmax=2.6, aspect="equal")
    if D["pool"][i].any(): ax2.contour(xs, ys, D["pool"][i].T.astype(float), levels=[0.5], colors="#ff5a4a", linewidths=1.2)
    ax2.plot(D["tip"][: i + 1, 0] * 1e3, D["tip"][: i + 1, 1] * 1e3, color="white", lw=0.9)
    ax2.plot([tip[0] * 1e3], [tip[1] * 1e3], "o", color="#fff3c4", ms=5)
    ax2.set_title("top view: deposit height, pool outline (red), torch path executed by the arm", color="#c8d2dc", fontsize=9, loc="left")
    ax2.tick_params(colors="#9fb0c0", labelsize=8)
    for s_ in ax2.spines.values(): s_.set_color("#3a4a5a")
    # signals
    ax3 = fig.add_axes([0.50, 0.075, 0.40, 0.19]); ax3.set_facecolor("#131c25")
    ax3.plot(T_SIM[: i + 1], D["ctwd"][: i + 1] * 1e3, color="#7fd6ff", lw=1.4)
    ax3.axhline(15, color="#7fd6ff", ls=":", lw=0.8)
    ax3.set_xlim(0, T_SIM[-1] if len(T_SIM) > 300 else 1.5); ax3.set_ylim(14.4, 17.4)
    ax3.set_ylabel("CTWD (mm)", color="#7fd6ff", fontsize=9); ax3.set_xlabel("t (s)", color="#9fb0c0", fontsize=9)
    ax3.tick_params(colors="#9fb0c0", labelsize=8)
    ax4 = ax3.twinx(); ax4.plot(T_SIM[: i + 1], D["cur"][: i + 1], color="#ff965a", lw=1.2); ax4.set_ylim(139, 153)
    ax4.set_ylabel("arc current (A)", color="#ff965a", fontsize=9); ax4.tick_params(colors="#9fb0c0", labelsize=8)
    for a_ in (ax3, ax4):
        for s_ in a_.spines.values(): s_.set_color("#3a4a5a")
    ax3.set_title("process to robot: pool surface sets the stick-out, the current follows, the arm corrects its height", color="#c8d2dc", fontsize=9, loc="left")
    fig.canvas.draw()
    return np.asarray(fig.canvas.buffer_rgba())[:, :, :3].copy()

def frame_pool(f, n):
    ts = T_ZOOM_END + (T_SIM[-1] - T_ZOOM_END) * f / (n - 1)
    return frame_pool_at(ts)

def frame_hold(f, n):
    return frame_pool_at(T_SIM[-1])

SCENES = [("s1", frame_approach, 135), ("s2", frame_zoom, 150), ("s3", frame_pool, 390), ("s4", frame_hold, 45)]

def encode(name, fn, n):
    tmp = f"{name}.tmp.mp4"
    ff = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(FPS),
                           "-i", "-", "-c:v", "libx264", "-crf", "18", "-preset", "veryfast", "-pix_fmt", "yuv420p", tmp], stdin=subprocess.PIPE)
    for f in range(n):
        ff.stdin.write(np.ascontiguousarray(fn(f, n)).tobytes())
    ff.stdin.close()
    if ff.wait() == 0:
        os.replace(tmp, f"{name}.mp4")

if __name__ == "__main__":
    if len(sys.argv) > 2 and sys.argv[2] == "test":
        for name, fn, n, f in (("k1", frame_approach, 135, 60), ("k2", frame_zoom, 150, 75), ("k3", frame_zoom, 150, 118), ("k3b", frame_zoom, 150, 135), ("k4", frame_pool, 390, 200)):
            Image.fromarray(fn(f, n)).save(f"{name}.png")
    else:
        for name, fn, n in SCENES:
            encode(name, fn, n); print(name, "done", flush=True)
        open("list.txt", "w").write("".join(f"file '{s[0]}.mp4'\n" for s in SCENES))
        subprocess.check_call(["ffmpeg", "-y", "-loglevel", "error", "-f", "concat", "-safe", "0", "-i", "list.txt", "-c", "copy", "openwaam_robot_to_meltpool.mp4"])
