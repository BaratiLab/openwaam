"""One alloy's column of the three-alloy impeller film: build, cooling, defect map, distortion.

usage: python panel.py TAG "Alloy name" MATERIAL (stats | test | scene [lo hi])
Frames are 426 x 720; compose.py puts three columns side by side and adds the captions.
"""
import json, os, pickle, subprocess, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
from PIL import Image, ImageDraw, ImageFont
from scipy import ndimage
from scipy.interpolate import RegularGridInterpolator
from openwaam import get_material
from openwaam.robot import get_arm
from openwaam.robot.bullet import BulletCell

TAG, LABEL, MATN = sys.argv[1], sys.argv[2], sys.argv[3]
W, H, FPS = 426, 720, 30
D = np.load(f"{TAG}/thermal.npz")
P = pickle.load(open("plan.pkl", "rb"))
SUM = json.load(open(f"{TAG}/thermal_summary.json"))
AFT = json.load(open(f"{TAG}/after.json")); AF = np.load(f"{TAG}/after.npz")
MAT = get_material(MATN)
traj, imp, FRAME, lh = P["traj"], P["imp"], P["frame"], P["lh"]
TS, TA, TQ = D["t"], D["t_act"], D["T"]
d, origin, box = D["d"], D["origin"], D["box"]
NX, NY, NZ = TA.shape
XC = origin[0] + (box[0] + np.arange(NX) + 0.5) * d[0]
YC = origin[1] + (box[2] + np.arange(NY) + 0.5) * d[1]
ZC = (np.arange(NZ) + 0.5) * d[2]
T_END = float(TS[-1])
N_LAYERS = int(traj.layer.max()) + 1
T_DEP = MAT.T_liquidus + 100.0

# ---- time along the trajectory -> this alloy's clock (its own interpass waits added)
ls = traj.layer_start_times()
waits = {int(k): v for k, v in SUM["interpass_wait"].items()}
LK = np.array(sorted(ls)); LT = np.array([ls[k] for k in LK]); LW = np.array([waits.get(int(k), 0.0) for k in LK])
def waited(tt):
    return float(LW[LT <= tt + 1e-9].sum())
ACC = float(LW.sum()); BUILD_END = traj.duration + ACC

FONT = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
FONTB = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
_fc = {}
def font(s, b=False):
    if (s, b) not in _fc:
        _fc[(s, b)] = ImageFont.truetype(FONTB if b else FONT, s)
    return _fc[(s, b)]
def smooth(x):
    x = np.clip(x, 0, 1); return x * x * (3 - 2 * x)
def hms(t):
    t = int(t); return f"{t // 3600}:{t % 3600 // 60:02d}:{t % 60:02d}"

STOPS = [(300, (150, 158, 170)), (420, (128, 104, 168)), (600, (176, 58, 128)), (850, (226, 72, 52)),
         (1150, (246, 140, 30)), (1500, (255, 214, 70)), (1900, (255, 255, 236))]
_t = 300 + np.arange(256) / 255 * 1600
LUT = np.stack([np.interp(_t, [s[0] for s in STOPS], [s[1][c] for s in STOPS]) for c in range(3)], 1)

def field(t):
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
    fresh = act & (TA > t0)
    if fresh.any():
        T[fresh] = T1[fresh] + (T_DEP - T1[fresh]) * np.exp(-(t - TA[fresh]) / 5.0)
    return T, act

DIRS = [((0, 0, 1), 1.00), ((1, 0, 0), 0.80), ((-1, 0, 0), 0.80), ((0, 1, 0), 0.66), ((0, -1, 0), 0.66)]
def voxel_layer(t, view, proj, values=None, lut=LUT, vmin=300.0, vmax=1900.0, mask=None, disp=None):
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
Q_PARK = arm.q_home + np.array([1.9, 0, 0, 0, 0, 0])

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
    set_scene(q, tip, arc)
    view, proj = camera(*cam)
    rgb, dep = bullet(view, proj)
    vox, vdep = voxel_layer(t, view, proj, **kw)
    m = vdep < dep + 2e-5
    rgb[m] = vox[m]
    return rgb

def header(img, lines):
    """lines: [(text, size, bold, colour)]"""
    im = Image.fromarray(img); dr = ImageDraw.Draw(im, "RGBA")
    hh = 14 + sum(s + 8 for _, s, _, _ in lines)
    dr.rectangle([10, 12, W - 10, 12 + hh], fill=(10, 14, 20, 200))
    y = 20
    for text, s, b, col in lines:
        dr.text((22, y), text, font=font(s, b), fill=col); y += s + 8
    return np.asarray(im)
WHITE, GREY, ORANGE, BLUE = (255, 255, 255), (214, 220, 226), (255, 150, 90), (140, 200, 255)

# ---- the build, the same instant of the path in every column
N_BUILD = 690
def _traj_times(n):
    """Trajectory time of each frame: fast, with two slow passages to watch the arc."""
    tg = np.linspace(0, traj.duration, 200001)
    def arc_mid(k):
        i = np.nonzero(traj.arc[:-1] & (traj.layer[:-1] == k))[0]
        return float(traj.t[i[len(i) // 2]])
    slow = [(arc_mid(4) - 25, 50.0), (arc_mid(14) - 25, 50.0), (arc_mid(26) - 25, 50.0)]
    def prof(F):
        l = np.full_like(tg, np.log(F))
        for c, w in slow:
            x = np.clip((np.abs(tg - (c + w / 2)) - w / 2) / 60.0, 0, 1)
            l = np.minimum(l, np.log(20.0) + (np.log(F) - np.log(20.0)) * smooth(x))
        return np.exp(l)
    lo, hi = 50.0, 20000.0
    for _ in range(60):
        F = np.sqrt(lo * hi)
        lo, hi = (F, hi) if np.trapezoid(1 / prof(F), tg) > n / FPS else (lo, F)
    s = prof(F)
    tau = np.r_[0, np.cumsum(0.5 * (1 / s[1:] + 1 / s[:-1]) * np.diff(tg))]
    fr = np.arange(n) / (n - 1) * tau[-1]
    return np.interp(fr, tau, tg), np.interp(fr, tau, s)
BTT, BS = _traj_times(N_BUILD)
PART = (FRAME @ np.array([0, 0, 0.03, 1.0]))[:3]
def build_cam(f, n=N_BUILD):
    s = f / (n - 1)
    return PART + [0, 0, 0.02], 0.80, 28 + 70 * s, -34, 36
END_CAM = build_cam(N_BUILD - 1)

def frame_build(f, n=N_BUILD):
    tt = float(BTT[f]); t = tt + waited(tt)
    on = bool(traj.arc_on(tt)) and tt < traj.duration
    img = compose(t, build_cam(f), traj.position(tt), on, q=pose(tt))
    k = int(traj.layer_at(tt))
    T, act = field(t)
    return header(img, [(LABEL, 21, True, WHITE), (f"clock {hms(t)}", 17, True, WHITE),
                        (f"layer {k + 1} of {N_LAYERS}", 15, False, GREY),
                        (f"waited so far {hms(waited(tt))}", 15, False, BLUE),
                        (f"part mean {T[act].mean() - 273:.0f} °C" if act.any() else "", 15, False, GREY)])

N_COOL = 90
def frame_cool(f, n=N_COOL):
    s = f / (n - 1)
    t = BUILD_END + 30 + (T_END - BUILD_END - 30) * s
    c = END_CAM
    img = compose(t, (c[0], c[1], c[2] + 40 * s, c[3], c[4]), None, False, q=pose(traj.duration))
    T, act = field(t)
    return header(img, [(LABEL, 21, True, WHITE), (f"built in {hms(BUILD_END)}", 17, True, WHITE),
                        (f"of which {hms(ACC)} waiting", 15, False, BLUE),
                        (f"{P['tp'].deposited_volume(P['proc'].bead_area) * MAT.rho:.1f} kg of wire", 15, False, GREY),
                        (f"hottest point {T[act].max() - 273:.0f} °C", 15, False, GREY)])

KIND = AF["kind"]
KCOL = {0: (150, 158, 170), 1: (242, 104, 31), 2: (40, 120, 240), 3: (150, 60, 200)}
LUTK = np.array([KCOL[int(round(q / 85))] for q in range(256)], float)
ALL = TA < 1e29
XX, YY = np.meshgrid(XC, YC, indexing="ij")
N_DEF = 165
DS = AFT["defect_map"]
def frame_defects(f, n=N_DEF):
    s = f / (n - 1)
    cut = smooth((s - 0.12) / 0.45)
    yaw = END_CAM[2] + 40 + 75 * s
    a = np.radians(yaw)
    side = XX * np.sin(a) - YY * np.cos(a)
    mask = np.broadcast_to((side < 0.11 - 0.11 * cut)[:, :, None], KIND.shape)
    cam = (END_CAM[0], END_CAM[1] - 0.06, yaw, END_CAM[3] + 8 * cut, END_CAM[4])
    img = compose(T_END, cam, None, False, q=Q_PARK, values=np.where(KIND < 0, 0, KIND).astype(float), lut=LUTK, vmin=0.0, vmax=3.0, mask=mask)
    return header(img, [(LABEL, 21, True, WHITE), (f"marked lack of fusion {100 * DS['lack_of_fusion']['fraction']:.1f} %", 15, False, (255, 170, 120)),
                        (f"marked porosity {100 * DS['porosity']['fraction']:.1f} %", 15, False, (130, 180, 255)),
                        (f"model's hottest pool {SUM['peak_temperature'] - 273:.0f} °C", 15, False, GREY),
                        (f"boiling point {MAT.T_boil - 273:.0f} °C", 15, False, GREY)])

def _disp():
    u, o, dd = AF["u"].copy(), AF["u_origin"], AF["u_d"]
    ea = AF["u_active"]; nm = np.zeros(np.array(ea.shape) + 1, bool)
    for a in (0, 1):
        for b in (0, 1):
            for c in (0, 1):
                nm[a:a + ea.shape[0], b:b + ea.shape[1], c:c + ea.shape[2]] |= ea
    idx = ndimage.distance_transform_edt(~nm, return_distances=False, return_indices=True)
    u = u[idx[0], idx[1], idx[2]]
    ax = [o[i] + np.arange(u.shape[i]) * dd[i] for i in range(3)]
    g = np.stack(np.meshgrid(XC, YC, ZC, indexing="ij"), -1)
    UV = np.stack([RegularGridInterpolator(ax, u[..., c], bounds_error=False, fill_value=None)(g) for c in range(3)], -1)
    mag = np.linalg.norm(UV, axis=-1); med = np.median(mag[ALL])
    ok = ALL & (mag > 0.2 * med) & (mag < np.percentile(mag[ALL], 99.0))
    w = ndimage.gaussian_filter(ok.astype(float), 2.0)
    sm = np.stack([ndimage.gaussian_filter(np.where(ok, UV[..., c], 0.0), 2.0) for c in range(3)], -1) / np.maximum(w, 1e-6)[..., None]
    UV = np.where(ok[..., None], UV, sm)
    for _ in range(2):
        w = ndimage.gaussian_filter(ALL.astype(float), 2.0)
        sm = np.stack([ndimage.gaussian_filter(np.where(ALL, UV[..., c], 0.0), 2.0) for c in range(3)], -1) / np.maximum(w, 1e-6)[..., None]
        far = np.linalg.norm(UV - sm, axis=-1) > 0.25 * med
        UV = np.where(far[..., None], sm, UV)
    return UV
UV = _disp(); UMAG = np.linalg.norm(UV, axis=-1) * 1e3; UMAX = float(UMAG[ALL].max())
LUTU = matplotlib.colormaps["viridis"](np.linspace(0, 1, 256))[:, :3] * 255
N_DIS = 150
def frame_distortion(f, n=N_DIS):
    C = json.load(open("common.json"))                    # one colour scale and one magnification for all three
    s = f / (n - 1)
    g = smooth((s - 0.1) / 0.5)
    cam = (END_CAM[0], END_CAM[1] - 0.06, END_CAM[2] + 115 + 50 * s, END_CAM[3] + 8 - 6 * s, END_CAM[4])
    img = compose(T_END, cam, None, False, q=Q_PARK, values=UMAG, lut=LUTU, vmin=0.0, vmax=C["umax"], disp=UV * C["mag"] * g)
    return header(img, [(LABEL, 21, True, WHITE), (f"largest displacement about {UMAX:.1f} mm", 15, False, GREY),
                        (f"plate bow {AFT['distortion']['substrate_bow'] * 1e3:.1f} mm", 15, False, GREY),
                        ("order of magnitude only", 15, False, ORANGE)])

SCENES = {"build": (frame_build, N_BUILD), "cool": (frame_cool, N_COOL), "defects": (frame_defects, N_DEF), "distortion": (frame_distortion, N_DIS)}

def encode(name, fn, n, lo=0, hi=None):
    hi = n if hi is None else hi
    tag = f"{TAG}/p_{name}" if (lo, hi) == (0, n) else f"{TAG}/p_{name}_{lo:04d}"
    tmp = f"{tag}.tmp.mp4"
    ff = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(FPS),
                           "-i", "-", "-c:v", "libx264", "-crf", "10", "-preset", "veryfast", "-pix_fmt", "yuv444p", tmp], stdin=subprocess.PIPE)
    for f in range(lo, hi):
        ff.stdin.write(np.ascontiguousarray(fn(f, n)).tobytes())
        if f % 100 == 0: print(tag, f, flush=True)
    ff.stdin.close()
    if ff.wait() == 0:
        os.replace(tmp, f"{tag}.mp4")

if __name__ == "__main__":
    args = sys.argv[4:]
    if args[0] == "stats":
        json.dump(dict(umax=UMAX, build_end=BUILD_END, waited=ACC, speed=[float(BS.min()), float(BS.max())]), open(f"{TAG}/stats.json", "w"))
        np.save("bs.npy", BS); print(TAG, UMAX)
    elif args[0] == "test":
        for name, f in (("build", 120), ("build", 400), ("cool", 60), ("defects", 110), ("distortion", 140)):
            fn, n = SCENES[name]; Image.fromarray(fn(f, n)).save(f"{TAG}/k_{name}_{f}.png")
    else:
        fn, n = SCENES[args[0]]
        encode(args[0], fn, n, *(int(a) for a in args[1:3]))
