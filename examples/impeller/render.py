"""Animation of the impeller build: model, robot cell, growing part coloured by temperature,
then the map of possible defects and the distortion estimate.

usage: python render.py thermal.npz [test | scene-name ...]
"""
import json, os, pickle, subprocess, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image, ImageDraw, ImageFont
from openwaam.robot import get_arm
from openwaam.robot.bullet import BulletCell

W, H, FPS = 1280, 720, 30
D = np.load(sys.argv[1] if len(sys.argv) > 1 else "ti64/thermal.npz")
os.chdir(os.path.dirname(os.path.abspath(sys.argv[1])) if len(sys.argv) > 1 else "ti64")   # the run's folder; plan and STL sit one level up
P = pickle.load(open("../plan.pkl", "rb"))
SUM = json.load(open("thermal_summary.json"))
AFT = json.load(open("after.json")); AF = np.load("after.npz")
traj, imp, FRAME, lh = P["traj"], P["imp"], P["frame"], P["lh"]
TS, TA, TQ = D["t"], D["t_act"], D["T"]
d, origin, box = D["d"], D["origin"], D["box"]
NX, NY, NZ = TA.shape
XC = origin[0] + (box[0] + np.arange(NX) + 0.5) * d[0]
YC = origin[1] + (box[2] + np.arange(NY) + 0.5) * d[1]
ZC = (np.arange(NZ) + 0.5) * d[2]
T_END = float(TS[-1])
N_LAYERS = int(traj.layer.max()) + 1
T_DEP = 2028.0
LIMIT = 473.15

# ---- wall-clock time <-> time along the trajectory (interpass waits stretch the build)
ls = traj.layer_start_times()
waits = {int(k): v for k, v in SUM["interpass_wait"].items()}
kr, kt, acc = [0.0], [0.0], 0.0
for k in sorted(ls):
    w = waits.get(k, 0.0)
    if w > 0:
        kr += [ls[k] + acc, ls[k] + acc + w]; kt += [ls[k], ls[k]]
        acc += w
kr.append(traj.duration + acc + 1e5); kt.append(traj.duration + 1e5)
KR, KT = np.array(kr), np.array(kt)
to_traj = lambda t: float(np.interp(t, KR, KT))
BUILD_END = traj.duration + acc

def waiting(t):
    i = np.searchsorted(KR, t) - 1
    return 0 <= i < len(KR) - 2 and KT[i] == KT[i + 1] and i > 0

FONT = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
FONTB = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
_fc = {}
def font(s, b=False):
    if (s, b) not in _fc:
        _fc[(s, b)] = ImageFont.truetype(FONTB if b else FONT, s)
    return _fc[(s, b)]

def smooth(x):
    x = np.clip(x, 0, 1); return x * x * (3 - 2 * x)

# ---- temperature colours: grey when cold so the cold part still reads as metal
STOPS = [(300, (150, 158, 170)), (420, (128, 104, 168)), (600, (176, 58, 128)), (850, (226, 72, 52)),
         (1150, (246, 140, 30)), (1500, (255, 214, 70)), (1900, (255, 255, 236))]
_t = 300 + np.arange(256) / 255 * 1600
LUT = np.stack([np.interp(_t, [s[0] for s in STOPS], [s[1][c] for s in STOPS]) for c in range(3)], 1)

def field(t):
    """Temperature (K) of every voxel of the part box at wall-clock time t, and the active mask."""
    i = int(np.clip(np.searchsorted(TS, t), 0, len(TS) - 1))
    T1 = TQ[i].astype(np.float32) / 255 * 1600 + 300
    t1 = TS[i]
    if i == 0:
        T0, t0 = np.full_like(T1, 300.0), 0.0
    else:
        T0, t0 = TQ[i - 1].astype(np.float32) / 255 * 1600 + 300, TS[i - 1]
    a = np.clip((t - t0) / max(t1 - t0, 1e-9), 0, 1)
    T = T0 + (T1 - T0) * a
    act = TA <= t
    fresh = act & (TA > t0)                 # born since the previous snapshot: it has no earlier value to interpolate from
    if fresh.any():
        T[fresh] = T1[fresh] + (T_DEP - T1[fresh]) * np.exp(-(t - TA[fresh]) / 5.0)
    return T, act

DIRS = [((0, 0, 1), 1.00), ((1, 0, 0), 0.80), ((-1, 0, 0), 0.80), ((0, 1, 0), 0.66), ((0, -1, 0), 0.66)]

def voxel_layer(t, view, proj, values=None, lut=LUT, vmin=300.0, vmax=1900.0, mask=None, disp=None):
    """Paint the exposed voxel faces. Returns (rgb image, depth image in the renderer's buffer units)."""
    T, act = field(t)
    if values is not None:
        T = values
    if mask is not None:
        act = act & mask
    V = np.array(view).reshape(4, 4).T; Pm = np.array(proj).reshape(4, 4).T
    M = Pm @ V
    cam = np.linalg.inv(V)[:3, 3] - FRAME[:3, 3]
    img = Image.new("RGB", (W, H)); dep = Image.new("F", (W, H), 2.0)
    di, dd = ImageDraw.Draw(img), ImageDraw.Draw(dep)
    polys, depths, cols = [], [], []
    pad = np.pad(act, 1)
    hx, hy, hz = d / 2
    for (nx, ny, nz), shade in DIRS:
        nb = pad[1 + nx:1 + nx + NX, 1 + ny:1 + ny + NY, 1 + nz:1 + nz + NZ]
        I, J, K = np.nonzero(act & ~nb)
        if not len(I):
            continue
        c = np.stack([XC[I] + nx * hx, YC[J] + ny * hy, ZC[K] + nz * hz], 1)
        vis = ((cam - c) @ np.array([nx, ny, nz])) > 0
        I, J, K, c = I[vis], J[vis], K[vis], c[vis]
        if not len(I):
            continue
        if disp is not None:
            c = c + disp[I, J, K]
        if nz:
            off = np.array([[-hx, -hy, 0], [hx, -hy, 0], [hx, hy, 0], [-hx, hy, 0]])
        elif nx:
            off = np.array([[0, -hy, -hz], [0, hy, -hz], [0, hy, hz], [0, -hy, hz]])
        else:
            off = np.array([[-hx, 0, -hz], [hx, 0, -hz], [hx, 0, hz], [-hx, 0, hz]])
        pts = c[:, None, :] + off[None] + FRAME[:3, 3]
        ph = np.concatenate([pts, np.ones(pts.shape[:2] + (1,))], -1) @ M.T
        ndc = ph[..., :3] / ph[..., 3:4]
        px = (ndc[..., 0] + 1) * 0.5 * W; py = (1 - ndc[..., 1]) * 0.5 * H
        polys.append(np.stack([px, py], -1)); depths.append((ndc[..., 2].mean(1) + 1) * 0.5)
        q = np.clip((T[I, J, K] - vmin) / (vmax - vmin) * 255, 0, 255).astype(int)
        cols.append((lut[q] * shade).astype(np.uint8))
    if not polys:
        return np.zeros((H, W, 3), np.uint8), np.full((H, W), 2.0, np.float32)
    polys, depths, cols = np.concatenate(polys), np.concatenate(depths), np.concatenate(cols)
    for n in np.argsort(-depths):
        xy = [tuple(v) for v in polys[n]]
        di.polygon(xy, fill=tuple(int(v) for v in cols[n]))
        dd.polygon(xy, fill=float(depths[n]))
    return np.asarray(img), np.asarray(dep)

# ---------------------------------------------------------------- the cell
arm = get_arm("abb_irb2600")
cell = BulletCell(arm, part_frame=FRAME, plate_size=(0.26, 0.26, 0.012))
p, cid = cell.p, cell.cid
wire = p.createMultiBody(0, -1, p.createVisualShape(p.GEOM_CYLINDER, radius=0.0009, length=0.015, rgbaColor=[0.85, 0.65, 0.3, 1],
                                                    physicsClientId=cid), basePosition=[0, 0, -1], physicsClientId=cid)
glow = p.createMultiBody(0, -1, p.createVisualShape(p.GEOM_SPHERE, radius=0.0045, rgbaColor=[1, 0.97, 0.75, 1],
                                                    physicsClientId=cid), basePosition=[0, 0, -1], physicsClientId=cid)
Q_OF = [lambda tt, j=j: np.interp(tt, traj.t, traj.q[:, j]) for j in range(traj.q.shape[1])]

def pose(tt):
    return np.array([f(tt) for f in Q_OF])

def set_scene(q, tip=None, arc=False):
    cell.set_joints(q)
    hide = [0, 0, -1]
    if tip is None:
        p.resetBasePositionAndOrientation(wire, hide, [0, 0, 0, 1], physicsClientId=cid)
        p.resetBasePositionAndOrientation(glow, hide, [0, 0, 0, 1], physicsClientId=cid)
        return
    tw = (FRAME @ np.r_[tip, 1.0])[:3]
    p.resetBasePositionAndOrientation(wire, [tw[0], tw[1], tw[2] + 0.0075], [0, 0, 0, 1], physicsClientId=cid)
    p.resetBasePositionAndOrientation(glow, tw.tolist() if arc else hide, [0, 0, 0, 1], physicsClientId=cid)

def camera(target, dist, yaw, pitch, fov):
    view = p.computeViewMatrixFromYawPitchRoll(list(map(float, target)), float(dist), float(yaw), float(pitch), 0, 2, physicsClientId=cid)
    proj = p.computeProjectionMatrixFOV(float(fov), W / H, 0.05, 12.0, physicsClientId=cid)
    return view, proj

_grad = np.linspace(0, 1, H)[:, None, None]
SKY = (np.array([26, 34, 44]) * (1 - _grad) + np.array([58, 68, 80]) * _grad) * np.ones((1, W, 1))

def bullet(view, proj):
    im = p.getCameraImage(W, H, view, proj, renderer=p.ER_TINY_RENDERER, shadow=0, physicsClientId=cid)
    rgb = np.reshape(np.asarray(im[2], dtype=np.uint8), (H, W, 4))[:, :, :3].copy()
    dep = np.reshape(np.asarray(im[3], dtype=np.float32), (H, W))
    sky = dep >= 0.99999
    rgb[sky] = SKY[sky].astype(np.uint8)
    return rgb, dep

def compose(t, cam, tip=None, arc=False, q=None, **kw):
    set_scene(pose(to_traj(t)) if q is None else q, tip, arc)
    view, proj = camera(*cam)
    rgb, dep = bullet(view, proj)
    vox, vdep = voxel_layer(t, view, proj, **kw)
    m = vdep < dep + 2e-5
    rgb[m] = vox[m]
    return rgb

# ------------------------------------------------------------------- overlays
def scalebar(dr, lut, ticks, title, x=W - 62, y0=64, y1=372):
    """ticks: [(fraction 0..1, label)]"""
    dr.rectangle([x - 78, y0 - 38, x + 30, y1 + 16], fill=(10, 14, 20, 190))
    for yy in range(y0, y1):
        dr.line([x, yy, x + 16, yy], fill=tuple(int(v) for v in lut[int(255 * (y1 - yy) / (y1 - y0))]))
    dr.rectangle([x, y0, x + 16, y1], outline=(200, 208, 216))
    for fr, s_ in ticks:
        yy = y1 - fr * (y1 - y0)
        dr.line([x - 5, yy, x, yy], fill=(200, 208, 216))
        dr.text((x - 10 - dr.textlength(s_, font=font(13)), yy - 8), s_, font=font(13), fill=(214, 220, 226))
    dr.text((x + 16 - dr.textlength(title, font=font(13)), y0 - 24), title, font=font(13), fill=(214, 220, 226))

def colourbar(dr, x=W - 62, y0=64, y1=372, title="temperature"):
    dr.rectangle([x - 78, y0 - 38, x + 30, y1 + 16], fill=(10, 14, 20, 190))
    for yy in range(y0, y1):
        q = int(255 * (y1 - yy) / (y1 - y0))
        dr.line([x, yy, x + 16, yy], fill=tuple(int(v) for v in LUT[q]))
    dr.rectangle([x, y0, x + 16, y1], outline=(200, 208, 216))
    for Tk in (300, 473, 800, 1200, 1600, 1900):
        yy = y1 - (Tk - 300) / 1600 * (y1 - y0)
        dr.line([x - 5, yy, x, yy], fill=(200, 208, 216))
        s = f"{Tk - 273:.0f} °C"
        dr.text((x - 10 - dr.textlength(s, font=font(13)), yy - 8), s, font=font(13), fill=(214, 220, 226))
    dr.text((x + 16 - dr.textlength(title, font=font(13)), y0 - 24), title, font=font(13), fill=(214, 220, 226))

def caption(img, title, sub=None, right=None):
    im = Image.fromarray(img); dr = ImageDraw.Draw(im, "RGBA")
    dr.rectangle([0, H - 84, W, H], fill=(10, 14, 20, 215))
    dr.text((36, H - 72), title, font=font(25, True), fill=(255, 255, 255))
    if sub: dr.text((36, H - 36), sub, font=font(16), fill=(200, 208, 216))
    if right: dr.text((W - 36 - dr.textlength(right, font=font(16)), H - 36), right, font=font(16), fill=(255, 150, 90))
    return im, dr

def hms(t):
    t = int(t); return f"{t // 3600}:{t % 3600 // 60:02d}:{t % 60:02d}"

# probe plot, drawn once and revealed up to the current time
PN = [str(s) for s in D["probe_names"]]
PCOL = ["#7fd6ff", "#ff965a", "#9dff7a", "#ff6fae", "#ffe066", "#b0b8c0"]
PW, PH = 470, 210
def make_probe_plot():
    fig = plt.figure(figsize=(PW / 100, PH / 100), dpi=100, facecolor=(0.04, 0.055, 0.08))
    ax = fig.add_axes([0.115, 0.2, 0.865, 0.68]); ax.set_facecolor((0.07, 0.09, 0.12))
    th = D["hist_t"] / 3600
    for n, c in zip(range(len(PN)), PCOL):
        ax.plot(th, D["probes"][n] - 273.15, color=c, lw=0.9, label=PN[n])
    ax.set_xlim(0, T_END / 3600); ax.set_ylim(0, 1400)
    ax.axhline(LIMIT - 273.15, color="w", ls=":", lw=0.7)
    ax.tick_params(colors="#aab6c2", labelsize=7.5)
    for s in ax.spines.values(): s.set_color("#3a4a5a")
    ax.set_xlabel("build time (h)", color="#aab6c2", fontsize=8, labelpad=1); ax.set_ylabel("°C", color="#aab6c2", fontsize=8, labelpad=1)
    ax.legend(fontsize=6.2, ncol=3, loc="upper center", frameon=False, labelcolor="#d0d8e0", handlelength=1.2, columnspacing=0.9)
    ax.set_title("temperature at six points of the part", color="#d0d8e0", fontsize=8.5, loc="left", pad=3)
    fig.canvas.draw()
    full = np.asarray(fig.canvas.buffer_rgba())[:, :, :3].copy()
    x0 = ax.transData.transform((0, 0))[0]; x1 = ax.transData.transform((T_END / 3600, 0))[0]
    yb = PH - ax.transData.transform((0, 0))[1]; yt = PH - ax.transData.transform((0, 1400))[1]
    fig.clf()
    ax = fig.add_axes([0.115, 0.2, 0.865, 0.68]); ax.set_facecolor((0.07, 0.09, 0.12))
    ax.set_xlim(0, T_END / 3600); ax.set_ylim(0, 1400); ax.axhline(LIMIT - 273.15, color="w", ls=":", lw=0.7)
    ax.tick_params(colors="#aab6c2", labelsize=7.5)
    for s in ax.spines.values(): s.set_color("#3a4a5a")
    ax.set_xlabel("build time (h)", color="#aab6c2", fontsize=8, labelpad=1); ax.set_ylabel("°C", color="#aab6c2", fontsize=8, labelpad=1)
    for n, c in zip(range(len(PN)), PCOL): ax.plot([], [], color=c, lw=0.9, label=PN[n])
    ax.legend(fontsize=6.2, ncol=3, loc="upper center", frameon=False, labelcolor="#d0d8e0", handlelength=1.2, columnspacing=0.9)
    ax.set_title("temperature at six points of the part", color="#d0d8e0", fontsize=8.5, loc="left", pad=3)
    fig.canvas.draw()
    empty = np.asarray(fig.canvas.buffer_rgba())[:, :, :3].copy()
    plt.close(fig)
    return full, empty, (x0, x1, int(yt), int(yb))
PFULL, PEMPTY, (PX0, PX1, PYT, PYB) = make_probe_plot()

def probe_inset(im, t):
    x = int(PX0 + (PX1 - PX0) * min(t / T_END, 1.0))
    a = PEMPTY.copy()
    a[PYT + 30:PYB, int(PX0):x] = PFULL[PYT + 30:PYB, int(PX0):x]      # below the legend rows
    a[PYT:PYT + 30, int(PX0):x] = np.where((PFULL[PYT:PYT + 30, int(PX0):x] != PEMPTY[PYT:PYT + 30, int(PX0):x]),
                                           PFULL[PYT:PYT + 30, int(PX0):x], a[PYT:PYT + 30, int(PX0):x])
    a[PYT:PYB, x:x + 1] = 255
    im.paste(Image.fromarray(a), (W - PW - 24, H - 84 - PH - 14))

# ----------------------------------------------------------------- time warp
def arc_end_of(k):
    i = np.nonzero(traj.arc[:-1] & (traj.layer[:-1] == k))[0]
    return float(np.interp(traj.t[i[-1]], KT[:-1] + np.arange(len(KT) - 1) * 1e-9, KR[:-1]))
SLOW = [(ls[3] + np.interp(ls[3], KT[:-1] + np.arange(len(KT) - 1) * 1e-9, KR[:-1]) - ls[3] + waits.get(3, 0) + 40, 50.0),
        (arc_end_of(11) - 70, 55.0), (arc_end_of(25) - 62, 55.0)]
S_SLOW, RAMP = 20.0, 60.0

def speed_profile(F, tg):
    ls_ = np.full_like(tg, np.log(F))
    for c, w in SLOW:
        x = np.clip((np.abs(tg - (c + w / 2)) - w / 2) / RAMP, 0, 1)
        ls_ = np.minimum(ls_, np.log(S_SLOW) + (np.log(F) - np.log(S_SLOW)) * smooth(x))
    return np.exp(ls_)

def build_times(n, video_s):
    tg = np.linspace(0, BUILD_END + 30, 200001)
    lo, hi = 50.0, 20000.0
    for _ in range(60):
        F = np.sqrt(lo * hi)
        dur = np.trapezoid(1 / speed_profile(F, tg), tg)
        lo, hi = (F, hi) if dur > video_s else (lo, F)
    s = speed_profile(F, tg)
    tau = np.r_[0, np.cumsum(0.5 * (1 / s[1:] + 1 / s[:-1]) * np.diff(tg))]
    fr = np.arange(n) / (n - 1) * tau[-1]
    return np.interp(fr, tau, tg), np.interp(fr, tau, s)

N_BUILD = 690
BT, BS = build_times(N_BUILD, N_BUILD / FPS)
PART = (FRAME @ np.array([0, 0, 0.03, 1.0]))[:3]
WIDE = (np.array([0.55, 0.0, 0.75]), 3.3, 58.0, -16.0, 42.0)

def build_cam(f, n):
    s = f / (n - 1)
    e = smooth(s / 0.07)
    et = smooth(s / 0.035)
    tgt = WIDE[0] * (1 - et) + (PART + [0, 0, -0.035]) * et
    dist = np.exp(np.log(WIDE[1]) * (1 - e) + np.log(0.64) * e)
    yaw = WIDE[2] * (1 - e) + 28 * e + 70 * s
    return tgt, dist, yaw, WIDE[3] * (1 - e) - 34 * e, WIDE[4] * (1 - e) + 36 * e

def frame_build(f, n=N_BUILD):
    t = float(BT[f]); tt = to_traj(t)
    hold = waiting(t)
    on = bool(traj.arc_on(tt)) and not hold and tt < traj.duration
    tip = traj.position(tt)
    img = compose(t, build_cam(f, n), tip, on)
    k = int(traj.layer_at(tt))
    pr = P["proc"]
    state = "waiting for the start point to cool to 200 °C" if hold else ("arc on" if on else "moving, arc off")
    T, act = field(t)
    im, dr = caption(img, "Wire arc deposition of the impeller, layer by layer",
                     f"ABB IRB 2600, {pr.current:.0f} A, {pr.voltage:.0f} V, {pr.wire_feed_speed * 60:.1f} m/min of wire, {pr.travel_speed * 1e3:.0f} mm/s. Colours: temperature from the part-scale thermal model.",
                     f"playback {BS[f]:.0f}x")
    dr.rectangle([24, 22, 440, 132], fill=(10, 14, 20, 190))
    dr.text((38, 30), f"build time  {hms(t)}", font=font(20, True), fill=(255, 255, 255))
    dr.text((38, 60), f"layer {k + 1} of {N_LAYERS}     z = {(k + 1) * lh * 1e3:.0f} mm", font=font(16), fill=(214, 220, 226))
    dr.text((38, 82), state, font=font(16), fill=(255, 150, 90) if on else (140, 200, 255))
    if act.any():
        dr.text((38, 104), f"part mean {T[act].mean() - 273:.0f} °C", font=font(16), fill=(214, 220, 226))
    colourbar(dr)
    probe_inset(im, t)
    return np.asarray(im)

# -------------------------------------------------------------------- scenes
def frame_approach(f, n):
    s = f / (n - 1)
    q = arm.q_home + smooth(s / 0.85) * (traj.q[0] - arm.q_home)
    set_scene(q)
    rgb, _ = bullet(*camera(*WIDE))
    i = traj.info
    im, _ = caption(rgb, "Planned for an ABB IRB 2600-12/1.65",
                    f"{len(traj.t):,} path points solved by inverse kinematics, all reachable. "
                    f"Closest joint limit {i['min_joint_limit_margin_deg']:.0f}° away, peak joint speed {100 * i['max_joint_speed_fraction']:.0f}% of the limit.")
    return np.asarray(im)

N_COOL = 105
def frame_cool(f, n=N_COOL):
    s = f / (n - 1)
    t = BUILD_END + 30 + (T_END - BUILD_END - 30) * s
    c = build_cam(N_BUILD - 1, N_BUILD)
    cam = (c[0], c[1] + 0.06 * s, c[2] + 40 * s, c[3], c[4])
    img = compose(t, cam, None, False)
    T, act = field(t)
    im, dr = caption(img, "Finished: cooling on the plate",
                     f"{N_LAYERS} layers, {P['tp'].deposited_volume(P['proc'].bead_area) * 4200:.1f} kg of Ti-6Al-4V wire, "
                     f"{hms(BUILD_END)} of which {hms(acc)} waiting between layers.", "playback 260x")
    dr.rectangle([24, 22, 372, 88], fill=(10, 14, 20, 190))
    dr.text((38, 30), f"build time  {hms(t)}", font=font(20, True), fill=(255, 255, 255))
    dr.text((38, 60), f"hottest point {T[act].max() - 273:.0f} °C", font=font(16), fill=(214, 220, 226))
    colourbar(dr); probe_inset(im, t)
    return np.asarray(im)

# ---- after the build: where defects are possible, and how the part distorts
KIND = AF["kind"]
KCOL = {0: (150, 158, 170), 1: (242, 104, 31), 2: (40, 120, 240), 3: (150, 60, 200)}
LUTK = np.array([KCOL[int(round(q / 85))] for q in range(256)], float)
ALL = TA < 1e29
XX, YY = np.meshgrid(XC, YC, indexing="ij")
END_CAM = build_cam(N_BUILD - 1, N_BUILD)
Q_PARK = arm.q_home + np.array([1.9, 0, 0, 0, 0, 0])      # arm swung clear of the part
N_DEF = 165
def frame_defects(f, n=N_DEF):
    s = f / (n - 1)
    cut = smooth((s - 0.12) / 0.45)                       # a vertical cut opens the part to its axis
    yaw = END_CAM[2] + 40 + 75 * s
    a = np.radians(yaw)                                    # remove the half facing the camera, as far as the cut has gone
    side = XX * np.sin(a) - YY * np.cos(a)                 # > 0 towards the camera
    lim = 0.11 - 0.11 * cut
    mask = np.broadcast_to((side < lim)[:, :, None], KIND.shape)
    cam = (END_CAM[0], END_CAM[1] - 0.10, yaw, END_CAM[3] + 8 * cut, END_CAM[4])
    img = compose(T_END, cam, None, False, q=Q_PARK, values=np.where(KIND < 0, 0, KIND).astype(float), lut=LUTK, vmin=0.0, vmax=3.0, mask=mask)
    im, dr = caption(img, "Where lack of fusion and porosity are possible",
                     "Screening map from the thermal history, cut open to the axis. Not calibrated: most porosity marks come from the model's overheated pool.")
    dr.rectangle([24, 22, 330, 150], fill=(10, 14, 20, 190))
    for i, (k, name) in enumerate(((0, "no indication"), (1, "possible lack of fusion"), (2, "possible porosity"), (3, "both"))):
        dr.rectangle([38, 34 + 28 * i, 58, 52 + 28 * i], fill=KCOL[k])
        dr.text((70, 33 + 28 * i), name, font=font(16), fill=(230, 234, 238))
    return np.asarray(im)

from scipy.interpolate import RegularGridInterpolator
def _disp():
    u, o, dd = AF["u"].copy(), AF["u_origin"], AF["u_d"]
    from scipy import ndimage
    ea = AF["u_active"]; nm = np.zeros(np.array(ea.shape) + 1, bool)          # nodes that belong to an active element
    for a in (0, 1):
        for b in (0, 1):
            for c in (0, 1):
                nm[a:a + ea.shape[0], b:b + ea.shape[1], c:c + ea.shape[2]] |= ea
    idx = ndimage.distance_transform_edt(~nm, return_distances=False, return_indices=True)
    u = u[idx[0], idx[1], idx[2]]                                            # empty nodes take their nearest neighbour's value
    ax = [o[i] + np.arange(u.shape[i]) * dd[i] for i in range(3)]
    zc = ZC if o[2] >= -1e-9 else ZC                       # part voxels sit on the plate top, z = 0
    g = np.stack(np.meshgrid(XC, YC, zc, indexing="ij"), -1)
    return np.stack([RegularGridInterpolator(ax, u[..., c], bounds_error=False, fill_value=None)(g) for c in range(3)], -1)
UV = _disp()
def _tidy(UV):
    """Single coarse elements in the thin blades give stray values: replace them by the local average."""
    from scipy import ndimage
    mag = np.linalg.norm(UV, axis=-1); med = np.median(mag[ALL])
    ok = ALL & (mag > 0.2 * med) & (mag < np.percentile(mag[ALL], 99.0))
    w = ndimage.gaussian_filter(ok.astype(float), 2.0)
    sm = np.stack([ndimage.gaussian_filter(np.where(ok, UV[..., c], 0.0), 2.0) for c in range(3)], -1) / np.maximum(w, 1e-6)[..., None]
    UV = np.where(ok[..., None], UV, sm)
    for _ in range(2):                                                       # then anything far from its neighbourhood
        w = ndimage.gaussian_filter(ALL.astype(float), 2.0)
        sm = np.stack([ndimage.gaussian_filter(np.where(ALL, UV[..., c], 0.0), 2.0) for c in range(3)], -1) / np.maximum(w, 1e-6)[..., None]
        far = np.linalg.norm(UV - sm, axis=-1) > 0.25 * med
        UV = np.where(far[..., None], sm, UV)
    return UV
UV = _tidy(UV); UMAG = np.linalg.norm(UV, axis=-1) * 1e3; UMAX = float(UMAG[ALL].max())
MAG = 0.012 / max(UMAX * 1e-3, 1e-9)
_v = matplotlib.colormaps["viridis"](np.linspace(0, 1, 256))[:, :3] * 255
LUTU = _v
N_DIS = 150
def frame_distortion(f, n=N_DIS):
    s = f / (n - 1)
    g = smooth((s - 0.1) / 0.5)
    cam = (END_CAM[0], END_CAM[1] - 0.10, END_CAM[2] + 115 + 50 * s, END_CAM[3] + 8 - 6 * s, END_CAM[4])
    img = compose(T_END, cam, None, False, q=Q_PARK, values=UMAG, lut=LUTU, vmin=0.0, vmax=UMAX, disp=UV * MAG * g)
    d_ = AFT["distortion"]
    im, dr = caption(img, "Distortion after the clamps are released",
                     f"Inherent-strain estimate: about {UMAX:.0f} mm at most, drawn {max(MAG * g, 1):.1f} times larger. Order of magnitude only; the strain settings were calibrated on steel.")
    scalebar(dr, LUTU, [(fr, f"{fr * UMAX:.2f} mm") for fr in (0, 0.25, 0.5, 0.75, 1.0)], "displacement")
    return np.asarray(im)

# model turntable (separate renderer client so the cell stays untouched)
import pybullet as pb
mc = pb.connect(pb.DIRECT)
pb.createMultiBody(0, -1, pb.createVisualShape(pb.GEOM_MESH, fileName="../impeller.stl", rgbaColor=[0.78, 0.8, 0.84, 1],
                                               specularColor=[0.5, 0.5, 0.5], physicsClientId=mc), physicsClientId=mc)
def frame_model(f, n):
    s = f / (n - 1)
    view = pb.computeViewMatrixFromYawPitchRoll([0, 0, 0.026], 0.47, 20 + 120 * s, -36 + 8 * np.sin(np.pi * s), 0, 2, physicsClientId=mc)
    proj = pb.computeProjectionMatrixFOV(34, W / H, 0.02, 5, physicsClientId=mc)
    im = pb.getCameraImage(W, H, view, proj, renderer=pb.ER_TINY_RENDERER, shadow=1, lightDirection=[0.4, -0.7, 1.3], physicsClientId=mc)
    rgb = np.reshape(np.asarray(im[2], dtype=np.uint8), (H, W, 4))[:, :, :3].copy()
    sky = np.reshape(np.asarray(im[3], dtype=np.float32), (H, W)) >= 0.99999
    rgb[sky] = SKY[sky].astype(np.uint8)
    v = imp.volume()
    im, dr = caption(rgb, "Centrifugal impeller, modelled from its parameters",
                     f"Ø{2e3 * imp.radius:.0f} × {1e3 * imp.height:.0f} mm, {imp.n_blades} blades and {imp.n_splitters} splitters, "
                     f"{np.degrees(imp.backsweep):.0f}° backsweep, {1e6 * v['total']:.0f} cm³. Blade thickness is one weld bead.")
    return np.asarray(im)

def make_summary():
    fig = plt.figure(figsize=(W / 100, H / 100), dpi=100, facecolor="#0e141b")
    def style(ax):
        ax.set_facecolor("#131c25"); ax.tick_params(colors="#aab6c2", labelsize=9)
        for s in ax.spines.values(): s.set_color("#3a4a5a")
    ax = fig.add_axes([0.06, 0.47, 0.6, 0.38]); style(ax)
    th = D["hist_t"] / 3600
    for n, c in zip(range(len(PN)), PCOL): ax.plot(th, D["probes"][n] - 273.15, color=c, lw=1.0, label=PN[n])
    ax.axhline(LIMIT - 273.15, color="w", ls=":", lw=0.8); ax.set_xlim(0, T_END / 3600); ax.set_ylim(0, 1900)
    ax.set_ylabel("temperature (°C)", color="#aab6c2"); ax.set_xlabel("build time (h)", color="#aab6c2")
    ax.legend(fontsize=8.5, ncol=3, frameon=False, labelcolor="#d0d8e0", loc="upper center")
    ax.set_title("Thermal history at six points", color="white", fontsize=12, loc="left")
    ax2 = fig.add_axes([0.06, 0.1, 0.27, 0.25]); style(ax2)
    ks = np.arange(N_LAYERS); ax2.bar(ks + 1, [waits.get(int(k), 0) for k in ks], color="#7fd6ff")
    ax2.set_xlabel("layer", color="#aab6c2"); ax2.set_ylabel("wait (s)", color="#aab6c2")
    ax2.set_title("Wait before each layer (200 °C interpass)", color="white", fontsize=11, loc="left")
    ax3 = fig.add_axes([0.39, 0.1, 0.27, 0.25]); style(ax3)
    means = []
    for k in ks:
        t0 = ls[int(k)] + sum(w for j, w in waits.items() if j <= k)        # wall-clock time the arc strikes
        T, act = field(max(t0 - 1.0, 0.0))
        means.append(T[act].mean() - 273.15 if act.any() else np.nan)
    ax3.plot(ks + 1, means, "o-", color="#ff965a", ms=3, lw=1)
    ax3.set_xlabel("layer", color="#aab6c2"); ax3.set_ylabel("°C", color="#aab6c2")
    ax3.set_title("Mean part temperature just before each layer", color="white", fontsize=11, loc="left")
    ax4 = fig.add_axes([0.72, 0.1, 0.25, 0.25]); style(ax4)
    dt_ = np.diff(traj.t); arc_k = [dt_[traj.arc[:-1] & (traj.layer[:-1] == k)].sum() / 60 for k in ks]
    ax4.bar(ks + 1, arc_k, color="#ff965a", label="arc on")
    ax4.bar(ks + 1, [waits.get(int(k), 0) / 60 for k in ks], bottom=arc_k, color="#7fd6ff", label="waiting")
    ax4.legend(fontsize=8.5, frameon=False, labelcolor="#d0d8e0")
    ax4.set_xlabel("layer", color="#aab6c2"); ax4.set_ylabel("min", color="#aab6c2")
    ax4.set_title("Time per layer", color="white", fontsize=11, loc="left")
    fig.text(0.06, 0.915, "Impeller build: what the simulation says", color="white", fontsize=20, weight="bold")
    lines = [("build time", hms(BUILD_END)), ("arc-on time", hms(traj.arc_time())), ("waiting between layers", hms(acc)),
             ("bead length", f"{SUM_TP['weld_length']:.1f} m"), ("wire deposited", f"{WIRE_KG:.2f} kg"),
             ("arc energy", f"{SUM['energy_in'] / 3.6e6:.1f} kWh"), ("mean melt pool", f"{SUM['mean_pool_length'] * 1e3:.0f} × {SUM['mean_pool_width'] * 1e3:.0f} mm"),
             ("distortion, rough", f"{UMAX:.1f} mm"), ("defect map", "screening only")]
    for n, (a, b) in enumerate(lines):
        fig.text(0.70, 0.84 - 0.038 * n, a, color="#aab6c2", fontsize=11.5)
        fig.text(0.97, 0.84 - 0.038 * n, b, color="white", fontsize=11.5, ha="right", weight="bold")
    fig.canvas.draw()
    out = np.asarray(fig.canvas.buffer_rgba())[:, :, :3].copy(); plt.close(fig)
    return out
SUM_TP = P["tp"].summary()
WIRE_KG = P["tp"].deposited_volume(P["proc"].bead_area) * 4200.0
_summary = None
def frame_summary(f, n):
    global _summary
    if _summary is None:
        _summary = make_summary()
    a = smooth(f / 20)
    last = frame_distortion(N_DIS - 1) if a < 1 else _summary
    return (last * (1 - a) + _summary * a).astype(np.uint8)

SCENES = {"s0": (frame_model, 135), "s1": (frame_approach, 90), "s2": (frame_build, N_BUILD), "s3": (frame_cool, N_COOL),
          "s4": (frame_defects, N_DEF), "s5": (frame_distortion, N_DIS), "s6": (frame_summary, 180)}

def encode(name, fn, n, lo=0, hi=None):
    hi = n if hi is None else hi
    tag = name if (lo, hi) == (0, n) else f"{name}_{lo:04d}"
    tmp = f"{tag}.tmp.mp4"
    ff = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(FPS),
                           "-i", "-", "-c:v", "libx264", "-crf", "18", "-preset", "veryfast", "-pix_fmt", "yuv420p", tmp], stdin=subprocess.PIPE)
    for f in range(lo, hi):
        ff.stdin.write(np.ascontiguousarray(fn(f, n)).tobytes())
        if f % 50 == 0: print(tag, f, flush=True)
    ff.stdin.close()
    if ff.wait() == 0:
        os.replace(tmp, f"{tag}.mp4")

if __name__ == "__main__":
    args = sys.argv[2:]
    if args and args[0] == "test":
        for name, f in (("s0", 60), ("s1", 70), ("s2", 30), ("s2", 150), ("s2", 330), ("s2", 520), ("s2", 689), ("s3", 100), ("s4", 30), ("s4", 110), ("s4", 160), ("s5", 20), ("s5", 140), ("s6", 100)):
            fn, n = SCENES[name]
            Image.fromarray(fn(f, n)).save(f"k_{name}_{f}.png"); print(name, f, flush=True)
    elif args and args[0] == "part":            # render.py file part s2 lo hi
        fn, n = SCENES[args[1]]; encode(args[1], fn, n, int(args[2]), int(args[3]))
    else:
        for name in (args or SCENES):
            fn, n = SCENES[name]; encode(name, fn, n)
