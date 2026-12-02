"""One part, five alloys: the film.

usage: python mfilm.py test name:frame ...   |   python mfilm.py NAME [lo hi]
"""
import json, os, pickle, subprocess, sys
import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont
import pybullet as pb

W, H, FPS = 1280, 720, 30
SW = "/home/claude/matsweep/"
MATS = ["ER70S-6", "316L", "IN718", "Ti-6Al-4V", "Al-5356"]
LONG = {"ER70S-6": "ER70S-6 mild steel", "316L": "316L stainless steel", "IN718": "Inconel 718", "Ti-6Al-4V": "Ti-6Al-4V", "Al-5356": "Al-5356 aluminium"}
MELT = {"ER70S-6": 9.0, "316L": 8.2, "IN718": 7.7, "Ti-6Al-4V": 5.8, "Al-5356": 2.5}
FONT = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
FONTB = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
_fc = {}
def font(s, b=False):
    if (s, b) not in _fc: _fc[(s, b)] = ImageFont.truetype(FONTB if b else FONT, s)
    return _fc[(s, b)]
def smooth(x):
    x = np.clip(x, 0, 1); return x * x * (3 - 2 * x)
_g = np.linspace(0, 1, H)[:, None, None]
SKY = ((np.array([14, 19, 27]) * (1 - _g) + np.array([36, 45, 57]) * _g) * np.ones((1, W, 1))).astype(np.uint8)
ORANGE, BLUE, GREY, WHITE, DIM = (255, 150, 90), (120, 190, 255), (196, 205, 214), (255, 255, 255), (120, 132, 146)

def caption(img, title, sub=None, right=None):
    im = Image.fromarray(np.ascontiguousarray(img)); dr = ImageDraw.Draw(im, "RGBA")
    dr.rectangle([0, H - 78, W, H], fill=(8, 11, 16, 235))
    dr.rectangle([0, H - 78, 6, H], fill=(226, 98, 43, 255))
    dr.text((30, H - 68), title, font=font(25, True), fill=WHITE)
    if sub: dr.text((30, H - 33), sub, font=font(16), fill=GREY)
    if right: dr.text((W - 30 - dr.textlength(right, font=font(16)), H - 33), right, font=font(16), fill=ORANGE)
    return im, dr

mc = pb.connect(pb.DIRECT)
def look(eye, target, fov, w, h):
    view = pb.computeViewMatrix(list(map(float, eye)), list(map(float, target)), [0, 0, 1], physicsClientId=mc)
    proj = pb.computeProjectionMatrixFOV(float(fov), w / h, 0.02, 8.0, physicsClientId=mc)
    return np.array(proj).reshape(4, 4).T @ np.array(view).reshape(4, 4).T, np.array(eye, dtype=float)
def orbit(target, dist, az, el):
    az, el = np.radians(az), np.radians(el)
    return np.asarray(target) + dist * np.array([np.cos(el) * np.cos(az), np.cos(el) * np.sin(az), np.sin(el)])
def project(pts, M, w, h):
    ph = np.concatenate([pts, np.ones(pts.shape[:-1] + (1,))], -1) @ M.T
    ndc = ph[..., :3] / ph[..., 3:4]
    return np.stack([(ndc[..., 0] + 1) * 0.5 * w, (1 - ndc[..., 1]) * 0.5 * h], -1), (ndc[..., 2] + 1) * 0.5

SHADE = {(0, 0, 1): 1.0, (1, 0, 0): 0.78, (-1, 0, 0): 0.6, (0, 1, 0): 0.68, (0, -1, 0): 0.68}
def paint(img, act, vals, grid, M, eye, lut, vmin, vmax, nan_rgb=(92, 98, 108)):
    x, y, z, d = grid
    nx, ny, nz = act.shape
    w, h = img.size
    dr = ImageDraw.Draw(img)
    pad = np.pad(act, 1)
    hx, hy, hz = d / 2
    polys, depths, cols = [], [], []
    for (ax, ay, az), sh in SHADE.items():
        nb = pad[1 + ax:1 + ax + nx, 1 + ay:1 + ay + ny, 1 + az:1 + az + nz]
        I, J, K = np.nonzero(act & ~nb)
        if not len(I): continue
        c = np.stack([x[I] + ax * hx, y[J] + ay * hy, z[K] + az * hz], 1)
        vis = ((eye - c) @ np.array([ax, ay, az])) > 0
        I, J, K, c = I[vis], J[vis], K[vis], c[vis]
        if not len(I): continue
        if az: off = np.array([[-hx, -hy, 0], [hx, -hy, 0], [hx, hy, 0], [-hx, hy, 0]])
        elif ax: off = np.array([[0, -hy, -hz], [0, hy, -hz], [0, hy, hz], [0, -hy, hz]])
        else: off = np.array([[-hx, 0, -hz], [hx, 0, -hz], [hx, 0, hz], [-hx, 0, hz]])
        p2, dep = project(c[:, None, :] + off[None], M, w, h)
        v = vals[I, J, K]
        q = np.clip((np.nan_to_num(v, nan=vmin) - vmin) / (vmax - vmin) * 255, 0, 255).astype(int)
        col = lut[q] * sh
        col[np.isnan(v)] = np.array(nan_rgb) * sh
        polys.append(p2); depths.append(dep.mean(1)); cols.append(col.astype(np.uint8))
    if not polys: return
    polys, depths, cols = np.concatenate(polys), np.concatenate(depths), np.concatenate(cols)
    for n in np.argsort(-depths):
        dr.polygon([tuple(v) for v in polys[n]], fill=tuple(int(v) for v in cols[n]))

def make_lut(stops):
    t = np.linspace(0, 1, 256)
    return np.stack([np.interp(t, [s[0] for s in stops], [s[1][c] for s in stops]) for c in range(3)], 1)
# closeness to melting: 0 = room temperature, 1 = liquidus, shown up to 1.4
TH_MAX = 1.4
HEAT = make_lut([(0, (132, 140, 152)), (0.035, (122, 110, 168)), (0.11, (168, 62, 134)), (0.24, (224, 74, 56)),
                 (0.42, (246, 142, 34)), (1.0 / TH_MAX, (255, 226, 92)), (1.0, (255, 255, 244))])
RISK = make_lut([(0, (112, 122, 136)), (0.5, (226, 98, 43)), (1.0, (255, 232, 130))])
PEAK = make_lut([(0, (60, 20, 90)), (0.35, (190, 55, 82)), (0.7, (250, 150, 40)), (1.0, (255, 250, 200))])

# ------------------------------------------------------------------ data
_snap, _res = {}, {}
def snap(m):
    if m not in _snap:
        z = np.load(f"snap_{m}.npz"); d = {k: z[k] for k in z.files}
        d["tt_act"] = np.interp(np.clip(d["t_act"], 0, d["t"][-1]), d["t"], d["tt"])       # deposition time on the common clock
        d["tt_act"][d["t_act"] > 1e29] = np.inf
        _snap[m] = d
    return _snap[m]
def res(m, state):
    tag = {"x0.5": "p50", "x0.7": "p70", "x1": "p100", "x1.3": "p130", "split": "p130w70" if m != "Al-5356" else "p100w50"}[state]
    key = f"{m}_{tag}"
    if key not in _res:
        if not os.path.exists(SW + key + ".npz"): return None
        z = np.load(SW + key + ".npz"); d = {k: z[k] for k in z.files}; d["meta"] = json.load(open(SW + key + ".json"))
        b = d["born"]; ii = np.nonzero(b.any(axis=(1, 2)))[0]; jj = np.nonzero(b.any(axis=(0, 2)))[0]
        sl = (slice(ii[0], ii[-1] + 1), slice(jj[0], jj[-1] + 1))
        for k, v in list(d.items()):
            if isinstance(v, np.ndarray) and v.ndim == 3: d[k] = v[sl]
        d["x"], d["y"] = d["x"][sl[0]], d["y"][sl[1]]
        d["flag"] = np.nanmax(np.stack([np.nan_to_num(d["risk_" + k]) for k in IND]), 0)
        _res[key] = d
    return _res[key]
IND = ["lack_of_fusion", "vaporisation", "melt_residence", "slow_cooling", "time_critical"]

def theta_field(m, tau):
    """(T - T_room) / (T_liquidus - T_room) at trajectory time tau, and the mask of deposited voxels."""
    d = snap(m)
    i = int(np.clip(np.searchsorted(d["tt"], tau), 0, len(d["tt"]) - 1))
    Tl = float(d["T_liquidus"])
    T1 = d["T"][i].astype(np.float32) / 255 * 1.5 * Tl
    if i == 0: T0, t0 = np.full_like(T1, 300.0), 0.0
    else: T0, t0 = d["T"][i - 1].astype(np.float32) / 255 * 1.5 * Tl, d["tt"][i - 1]
    a = np.clip((tau - t0) / max(d["tt"][i] - t0, 1e-9), 0, 1)
    T = np.maximum(T0, 300.0) + (np.maximum(T1, 300.0) - np.maximum(T0, 300.0)) * a
    act = d["tt_act"] <= tau
    fresh = act & (d["tt_act"] > t0)
    if fresh.any():
        T[fresh] = np.maximum(T1[fresh], 300.0) + (Tl + 100 - np.maximum(T1[fresh], 300.0)) * np.exp(-(tau - d["tt_act"][fresh]) / 5.0)
    return (T - 300.0) / (Tl - 300.0), act

# -------------------------------------------------------------- layout
CW, CH = 640, 214                       # six cells, 2 x 3, above the caption bar
CELLS = [(c * CW, r * CH) for r in range(3) for c in range(2)]
TGT = np.array([0.0, 0.0, 0.030])
def cell_cam(az=8.0, el=40.0, dist=0.67):
    return look(orbit(TGT, dist, az, el), TGT, 20, CW, CH)
def cell_bg(i):
    x0, y0 = CELLS[i]
    return Image.fromarray(SKY[y0:y0 + CH, x0:x0 + CW].copy())
def frame_cells(full, dr):
    for i in range(1, 3): dr.line([0, i * CH, W, i * CH], fill=(52, 62, 76, 255), width=1)
    dr.line([CW, 0, CW, 3 * CH], fill=(52, 62, 76, 255), width=1)
def cbar(dr, x, y, w, lut, labels, title):
    for i in range(w):
        dr.line([x + i, y, x + i, y + 12], fill=tuple(int(v) for v in lut[int(255 * i / (w - 1))]))
    dr.rectangle([x, y, x + w, y + 12], outline=(170, 180, 192))
    for frac, s in labels:
        dr.line([x + frac * w, y + 12, x + frac * w, y + 17], fill=(170, 180, 192))
        dr.text((x + frac * w - dr.textlength(s, font=font(12)) / 2, y + 19), s, font=font(12), fill=GREY)
    dr.text((x, y - 22), title, font=font(14, True), fill=WHITE)

# ----------------------------------------------------------------- A title
def frame_title(f, n):
    im = Image.fromarray(SKY.copy()); dr = ImageDraw.Draw(im, "RGBA")
    a = smooth(f / 14)
    dr.text((80, 170), "One part.", font=font(84, True), fill=tuple(int(v * a) for v in WHITE))
    b = smooth((f - 16) / 14)
    dr.text((80, 270), "Five alloys.", font=font(84, True), fill=(int(226 * b), int(98 * b), int(43 * b)))
    c = smooth((f - 34) / 16)
    dr.text((84, 392), "The same robot path and the same arc settings, simulated in steel, stainless,", font=font(24), fill=tuple(int(v * c) for v in GREY))
    dr.text((84, 426), "Inconel, titanium and aluminium. What does each one do with the heat?", font=font(24), fill=tuple(int(v * c) for v in GREY))
    dr.text((84, 600), "OpenWAAM", font=font(22, True), fill=tuple(int(v * c) for v in DIM))
    return np.asarray(im)

# ------------------------------------------------------------------ B part
_pd = {}
def part_data():
    if not _pd:
        from openwaam import Process
        from openwaam.robot import BeadModel
        from openwaam.solids import VoxelSolid
        proc = Process(current=140, voltage=18, efficiency=0.75, wire_feed_speed=0.06, wire_diameter=0.0012, travel_speed=0.006)
        bead = BeadModel.from_process(proc); lh, so = bead.layer_height_multibead, bead.step_over
        s = VoxelSolid(np.load("rec_rib.npy"), 1.5e-3)
        L = s.layers(lh, so)
        _pd.update(L=[[np.c_[l, np.full(len(l), (k + 1) * lh)] for l in loops] for k, loops in enumerate(L)], lh=lh, so=so, bead=bead,
                   length=sum(np.linalg.norm(np.diff(l, axis=0), axis=1).sum() for loops in L for l in loops), size=s.size)
    return _pd
def frame_part(f, n):
    d = part_data(); L = d["L"]; N = len(L)
    s = f / (n - 1)
    prog = smooth((s - 0.05) / 0.72) * N
    im = Image.fromarray(SKY.copy()); dr = ImageDraw.Draw(im, "RGBA")
    M, eye = look(orbit([0, 0, 0.015], 0.66, -22 + 44 * s, 34), [0, 0, 0.015], 30, W, H)
    for k in range(min(int(np.ceil(prog)), N)):
        cur = (k == int(prog)) and prog < N
        base = k < 3
        col = WHITE if cur else ((92, 150, 226) if base else (236, 128, 62))
        loops = L[k]; tot = sum(len(l) for l in loops); lim = int(tot * min(prog - k, 1.0)); done = 0
        for l in loops:
            m = min(len(l), lim - done)
            if m >= 2:
                p2, _ = project(l[:m], M, W, H)
                dr.line([tuple(v) for v in p2], fill=col + (255 if cur else 190,), width=2 if cur else 1)
            done += len(l)
    k = min(int(prog), N - 1)
    dr.text((44, 36), "A stiffened rib", font=font(34, True), fill=WHITE)
    dr.text((46, 84), f"{1e3 * d['size'][1]:.0f} × {1e3 * d['size'][0]:.0f} × {1e3 * d['size'][2]:.0f} mm", font=font(19), fill=GREY)
    for i, (t, col) in enumerate(((f"a plate, filled with rings of bead {d['so'] * 1e3:.1f} mm apart", (92, 150, 226)),
                                  ("walls and stiffeners, one bead thick", (236, 128, 62)))):
        a = smooth((f - 30 - 40 * i) / 16)
        dr.rectangle([46, 128 + 30 * i, 62, 144 + 30 * i], fill=col + (int(255 * a),))
        dr.text((74, 124 + 30 * i), t, font=font(18), fill=tuple(int(v * a) for v in GREY))
    dr.text((W - 44 - dr.textlength(f"layer {k + 1} of {N}", font=font(22, True)), 40), f"layer {k + 1} of {N}", font=font(22, True), fill=WHITE)
    s2 = f"{d['length']:.0f} m of bead"
    dr.text((W - 44 - dr.textlength(s2, font=font(18)), 72), s2, font=font(18), fill=ORANGE)
    im, dr = caption(np.asarray(im), "The part, and the path the torch follows",
                     "Thick and thin sections in one part: the plate can soak up heat, the walls cannot.")
    return np.asarray(im)

# ------------------------------------------------------- D five builds
N_BUILD = 480
def build_tau(f):
    D = float(snap(MATS[0])["duration"])
    s = f / (N_BUILD - 1)
    return D * (0.012 * s + 0.988 * s ** 2.4)
def frame_builds(f, n):
    tau = build_tau(f); dtau = build_tau(min(f + 1, n - 1)) - tau
    full = SKY.copy()
    M, eye = cell_cam(az=8 + 10 * np.sin(2 * np.pi * f / n * 0.5))
    d0 = snap(MATS[0])
    pos = np.array([np.interp(tau, d0["traj_t"], d0["traj_pos"][:, c]) for c in range(3)])
    arc_on = bool(d0["traj_arc"][min(np.searchsorted(d0["traj_t"], tau, side="right") - 1, len(d0["traj_arc"]) - 1)]) and tau < d0["duration"]
    layer = int(d0["traj_layer"][min(np.searchsorted(d0["traj_t"], tau, side="right") - 1, len(d0["traj_layer"]) - 1)])
    stats = []
    for i, m in enumerate(MATS):
        d = snap(m); th, act = theta_field(m, tau)
        img = cell_bg(i)
        paint(img, act, th, (d["x"], d["y"], d["z"], d["d"]), M, eye, HEAT, 0.0, TH_MAX)
        if arc_on and dtau < 6.0:
            p2, _ = project(pos[None], M, CW, CH)
            glow = Image.new("RGBA", (CW, CH), (0, 0, 0, 0)); g = ImageDraw.Draw(glow)
            x, y = p2[0]
            g.ellipse([x - 13, y - 13, x + 13, y + 13], fill=(255, 220, 140, 120)); g.ellipse([x - 4, y - 4, x + 4, y + 4], fill=(255, 255, 240, 255))
            img = Image.alpha_composite(img.convert("RGBA"), glow.filter(ImageFilter.GaussianBlur(2.2))).convert("RGB")
        x0, y0 = CELLS[i]; full[y0:y0 + CH, x0:x0 + CW] = np.asarray(img)
        j = int(np.clip(np.searchsorted(d["tt"], tau), 0, len(d["tt"]) - 1))
        win = d["Tmax"][max(0, j - 25):j + 26] / float(d["T_liquidus"])
        stats.append(float(np.median(win[win > 1.0])) if (win > 1.0).any() else 1.0)
    im, dr = caption(full, "Same path, same arc, five alloys",
                     "Colour shows how close the metal is to melting: 0 is room temperature, 1 is the alloy's own melting point.",
                     f"playback {dtau * FPS:.0f}x")
    frame_cells(full, dr)
    for i, m in enumerate(MATS):
        x0, y0 = CELLS[i]; Tl = float(snap(m)["T_liquidus"])
        dr.text((x0 + 16, y0 + 10), LONG[m], font=font(20, True), fill=WHITE)
        dr.text((x0 + 16, y0 + 36), f"melts at {Tl - 273:,.0f} °C", font=font(14), fill=GREY)
        bx, by, bw = x0 + CW - 196, y0 + 16, 150
        dr.text((bx - 40, by - 4), "melt pool peak ÷ melting point", font=font(12), fill=DIM)
        dr.rectangle([bx - 40, by + 14, bx + bw - 40, by + 22], fill=(40, 50, 62, 255))
        v = min((stats[i] - 1.0) / 1.6, 1.0)
        dr.rectangle([bx - 40, by + 14, bx - 40 + bw * v, by + 22], fill=(246, 142, 34, 255) if stats[i] < 1.7 else (255, 226, 92, 255))
        dr.text((bx + bw - 32, by + 8), f"{stats[i]:.2f}×", font=font(15, True), fill=WHITE)
    x0, y0 = CELLS[5]
    hrs = tau / 3600
    dr.text((x0 + 30, y0 + 16), f"arc time  {int(hrs)}:{int(hrs * 60) % 60:02d}", font=font(26, True), fill=WHITE)
    dr.text((x0 + 30, y0 + 52), f"layer {layer + 1} of 19    ·    1,890 W at 6 mm/s", font=font(16), fill=GREY)
    cbar(dr, x0 + 30, y0 + 122, 420, HEAT, [(0, "room"), (0.25 / TH_MAX, "a quarter"), (0.5 / TH_MAX, "half way"), (1 / TH_MAX, "melting"), (1.0, "1.4×")], "how close to melting")
    return np.asarray(im)

# -------------------------------------------------------- E result maps
N_MAPS = 300
def frame_maps(f, n):
    mix = smooth((f - 130) / 26)
    full = SKY.copy()
    M, eye = cell_cam(az=8 + 8 * np.sin(2 * np.pi * f / n))
    for i, m in enumerate(MATS):
        d = res(m, "x1"); grid = (d["x"], d["y"], d["z"], d["d"])
        a = cell_bg(i); paint(a, d["born"], d["peak_temperature"] / d["T_liquidus"], grid, M, eye, PEAK, 1.0, 2.4)
        if mix > 0:
            b = cell_bg(i); paint(b, d["born"], d["flag"], grid, M, eye, RISK, 0, 1)
            a = Image.blend(a, b, float(mix))
        x0, y0 = CELLS[i]; full[y0:y0 + CH, x0:x0 + CW] = np.asarray(a)
    second = mix > 0.5
    im, dr = caption(full, "What the build left behind" if not second else "Where the defect indicators fire",
                     "Every piece of metal remembers the hottest it got, as a multiple of the melting point." if not second else
                     "Orange and yellow: at least one indicator says this metal is at risk. Blue bar: lack of fusion. Orange bar: overheating.")
    frame_cells(full, dr)
    g = smooth((f - 150) / 40)
    for i, m in enumerate(MATS):
        x0, y0 = CELLS[i]; d = res(m, "x1"); md = d["meta"]
        dr.text((x0 + 16, y0 + 10), LONG[m], font=font(20, True), fill=WHITE)
        if not second:
            t_ = f"typical peak {md['median']['peak_over_liquidus']:.2f} × melting point"
            dr.text((x0 + CW - 16 - dr.textlength(t_, font=font(15, True)), y0 + 12), t_, font=font(15, True), fill=ORANGE)
        else:
            for j, (k, col, lab) in enumerate((("lack_of_fusion", BLUE, "not fused"), ("vaporisation", ORANGE, "overheated"))):
                v = md["fraction"][k]; bx, by = x0 + CW - 250, y0 + 12 + 22 * j
                dr.text((bx, by), lab, font=font(13), fill=GREY)
                dr.rectangle([bx + 84, by + 3, bx + 84 + 220 * v * g + 1, by + 13], fill=col + (255,))
                dr.text((bx + 90 + 220 * v * g, by - 1), f"{100 * v * g:.0f}%", font=font(13, True), fill=WHITE)
    x0, y0 = CELLS[5]
    if not second:
        cbar(dr, x0 + 30, y0 + 70, 420, PEAK, [(0, "1.0×"), (0.4 / 1.4, "1.4×"), (0.8 / 1.4, "1.8×"), (1.0, "2.4×")], "hottest each point got ÷ melting point")
    else:
        cbar(dr, x0 + 30, y0 + 70, 420, RISK, [(0, "fine"), (0.5, "at risk"), (1.0, "worst")], "highest of five defect indicators")
        dr.text((x0 + 30, y0 + 136), "screening indicators with uncalibrated thresholds", font=font(13), fill=DIM)
    return np.asarray(im)

# ------------------------------------------------------------ F ranking
def frame_rank(f, n):
    im = Image.fromarray(SKY.copy()); dr = ImageDraw.Draw(im, "RGBA")
    dr.text((70, 40), "The less energy an alloy needs to melt,", font=font(36, True), fill=WHITE)
    a0 = smooth((f - 12) / 14)
    dr.text((70, 88), "the hotter it runs on the same arc.", font=font(36, True), fill=(int(226 * a0), int(98 * a0), int(43 * a0)))
    cx = 640
    dr.text((cx - 60 - dr.textlength("energy to melt a cubic centimetre", font=font(16)), 168), "energy to melt a cubic centimetre", font=font(16), fill=BLUE)
    dr.text((cx + 60, 168), "typical peak temperature ÷ melting point", font=font(16), fill=ORANGE)
    for i, m in enumerate(MATS):
        y = 210 + 76 * i
        g1 = smooth((f - 20 - 8 * i) / 26); g2 = smooth((f - 70 - 8 * i) / 26)
        pk = res(m, "x1")["meta"]["median"]["peak_over_liquidus"]
        nm = LONG[m]
        dr.text((cx - dr.textlength(nm, font=font(19, True)) / 2, y - 26), nm, font=font(19, True), fill=WHITE)
        w1 = 420 * MELT[m] / 9.0 * g1; w2 = 420 * (pk - 1.0) / 1.3 * g2
        dr.rectangle([cx - 60 - w1, y, cx - 60, y + 26], fill=(92, 150, 226, 255))
        dr.text((cx - 70 - w1 - dr.textlength(f"{MELT[m] * g1:.1f} kJ", font=font(16, True)), y + 3), f"{MELT[m] * g1:.1f} kJ", font=font(16, True), fill=WHITE)
        dr.rectangle([cx + 60, y, cx + 60 + w2, y + 26], fill=(236, 128, 62, 255))
        dr.text((cx + 70 + w2, y + 3), f"{1 + (pk - 1) * g2:.2f}×", font=font(16, True), fill=WHITE)
    im, dr = caption(np.asarray(im), "Why they differ",
                     "Arc settings do not carry over from one alloy to another. Titanium and aluminium need far less heat than steel.")
    return np.asarray(im)

# -------------------------------------------------------------- G power
STATES = [("x1", "starting power", "Fusion and overheating are both flagged: the plate is too cold at the bead edges, the walls too hot."),
          ("x0.7", "30 % less power", "Overheating all but disappears. The plate is now unfused across most of its area."),
          ("x1.3", "30 % more power", "The plate fuses. The walls, one bead thick with nowhere to send the heat, overheat."),
          ("split", "more on the plate, less on the walls", "Each feature gets what it needs. Both flags roughly halve where they matter; aluminium is nearly clean.")]
N_STATE = 135
def state_of(m, st):
    if m == "Al-5356" and st == "x1.3": return "x1", True
    return st, False
def frame_power(f, n):
    si = min(f // N_STATE, len(STATES) - 1); loc = f - si * N_STATE
    mix = smooth(loc / 22) if si > 0 else 1.0
    st, title, note = STATES[si]; prev = STATES[si - 1][0] if si > 0 else st
    full = SKY.copy()
    M, eye = cell_cam(az=8 + 8 * np.sin(2 * np.pi * f / n))
    vals = []
    for i, m in enumerate(MATS):
        s_now, miss = state_of(m, st); s_prev, _ = state_of(m, prev)
        d = res(m, s_now); grid = (d["x"], d["y"], d["z"], d["d"])
        a = cell_bg(i); paint(a, d["born"], d["flag"], grid, M, eye, RISK, 0, 1)
        dp = res(m, s_prev)
        if mix < 1:
            b = cell_bg(i); paint(b, dp["born"], dp["flag"], grid, M, eye, RISK, 0, 1)
            a = Image.blend(b, a, float(mix))
        x0, y0 = CELLS[i]; full[y0:y0 + CH, x0:x0 + CW] = np.asarray(a)
        vals.append([(dp["meta"]["fraction"][k] * (1 - mix) + d["meta"]["fraction"][k] * mix) for k in ("lack_of_fusion", "vaporisation")] + [miss])
    im, dr = caption(full, "Turn the power: " + title, note)
    frame_cells(full, dr)
    for i, m in enumerate(MATS):
        x0, y0 = CELLS[i]
        dr.text((x0 + 16, y0 + 10), LONG[m], font=font(20, True), fill=WHITE)
        if vals[i][2]: dr.text((x0 + 16, y0 + 36), "not run at this power: starting power shown", font=font(13), fill=DIM)
        for j, (col, lab) in enumerate(((BLUE, "not fused"), (ORANGE, "overheated"))):
            v = vals[i][j]; bx, by = x0 + CW - 250, y0 + 12 + 22 * j
            dr.text((bx, by), lab, font=font(13), fill=GREY)
            dr.rectangle([bx + 84, by + 3, bx + 84 + 220 * min(v, 0.62) + 1, by + 13], fill=col + (255,))
            dr.text((bx + 90 + 220 * min(v, 0.62), by - 1), f"{100 * v:.0f}%", font=font(13, True), fill=WHITE)
    x0, y0 = CELLS[5]
    dr.text((x0 + 30, y0 + 14), "arc power", font=font(15, True), fill=WHITE)
    for j, (s_, t_, _) in enumerate(STATES):
        on = j == si
        yy = y0 + 42 + 30 * j
        dr.rounded_rectangle([x0 + 30, yy, x0 + 380, yy + 24], radius=6, fill=(226, 98, 43, int(255 * (mix if on else 0))) if on else (40, 50, 62, 255))
        dr.text((x0 + 42, yy + 3), t_, font=font(15, on), fill=WHITE if on else GREY)
    cbar(dr, x0 + 410, y0 + 60, 200, RISK, [(0, "fine"), (1.0, "worst")], "highest indicator")
    return np.asarray(im)

# ---------------------------------------------------------------- I end
def frame_end(f, n):
    im = Image.fromarray(SKY.copy()); dr = ImageDraw.Draw(im, "RGBA")
    a = smooth(f / 15)
    dr.text((70, 44), "What the simulation says", font=font(40, True), fill=tuple(int(v * a) for v in WHITE))
    al0, al1 = res("Al-5356", "x1")["meta"]["score"], res("Al-5356", "split")["meta"]["score"]
    rows = ["Arc settings do not transfer between alloys: the lower the energy to melt, the hotter the part runs.",
            "One power setting cannot serve a thick plate and thin walls at once.",
            f"Power per feature helps where it matters, and nearly clears aluminium (score {al0:.2f} to {al1:.2f}).",
            "Unfused and overheated metal in the same section points at a heat source that is too concentrated:",
            "spreading it, with a weave or a tighter step-over, is the next thing to try. Not yet run."]
    y = 130
    for i, t in enumerate(rows):
        b = smooth((f - 14 - 12 * i) / 16)
        if i != 4: dr.ellipse([76, y + 9, 86, y + 19], fill=(226, 98, 43, int(255 * b)))
        dr.text((102, y), t, font=font(21), fill=tuple(int(c * b) for c in WHITE))
        y += 34 if i == 3 else 52
    b = smooth((f - 90) / 20)
    dr.rectangle([70, 440, W - 70, 590], outline=tuple(int(c * b) for c in (226, 98, 43)), width=2)
    for i, s in enumerate(["19 builds of one part on a 4 mm grid. Read the ranking of the alloys, not the percentages.",
                           "The defect indicators are screening tools with uncalibrated thresholds.",
                           "Hydrogen porosity, the main defect in aluminium, is not a thermal effect and is not captured.",
                           "Nothing here has been compared with a real build."]):
        dr.text((92, 456 + 32 * i), s, font=font(18), fill=tuple(int(c * b) for c in GREY))
    dr.text((70, 626), "github.com/BaratiLab/openwaam", font=font(22, True), fill=tuple(int(c * b) for c in ORANGE))
    return np.asarray(im)

SCENES = [("a_title", frame_title, 105), ("b_part", frame_part, 195), ("c_robot", None, 0), ("d_builds", frame_builds, N_BUILD),
          ("e_maps", frame_maps, N_MAPS), ("f_rank", frame_rank, 195), ("g_power", frame_power, N_STATE * len(STATES)), ("i_end", frame_end, 240)]
def scene(name):
    for nm, fn, n in SCENES:
        if nm == name:
            if nm == "c_robot":
                import robot_scene
                return robot_scene.frame, robot_scene.N
            return fn, n
    raise KeyError(name)
def encode(name, lo=0, hi=None):
    fn, n = scene(name); hi = n if hi is None else hi
    tag = name if (lo, hi) == (0, n) else f"{name}_{lo:04d}"; tmp = f"{tag}.tmp.mp4"
    ff = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(FPS),
                           "-i", "-", "-c:v", "libx264", "-crf", "17", "-preset", "veryfast", "-pix_fmt", "yuv420p", tmp], stdin=subprocess.PIPE)
    for f in range(lo, hi):
        ff.stdin.write(np.ascontiguousarray(fn(f, n)).tobytes())
        if f % 60 == 0: print(tag, f, flush=True)
    ff.stdin.close()
    if ff.wait() == 0: os.replace(tmp, f"{tag}.mp4")
if __name__ == "__main__":
    a = sys.argv[1:]
    if a[0] == "test":
        for name, f in [(x.split(":")[0], int(x.split(":")[1])) for x in a[1:]]:
            fn, n = scene(name); Image.fromarray(fn(f, n)).save(f"k_{name}_{f}.png"); print(name, f, flush=True)
    else:
        encode(a[0], *(int(v) for v in a[1:3]))
