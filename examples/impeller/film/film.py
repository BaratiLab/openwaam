"""The whole chain as one film: photo -> model -> toolpath -> robot build -> sections -> tuning -> alloys.

usage: python film.py test            # key frames as PNG
       python film.py NAME [lo hi]    # encode one scene (or a frame range of it)
"""
import json, os, pickle, subprocess, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image, ImageDraw, ImageFont
from scipy import ndimage as ndi
import pybullet as pb

W, H, FPS = 1280, 720, 30
IMG = "/mnt/user-data/uploads/635d2c8e-image.png"
FP = pickle.load(open("film_plan.pkl", "rb"))
PLAN, EST = FP["plan"], FP["est"]
imp, lh, so = PLAN.part, PLAN.layer_height, PLAN.step_over
FONT = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
FONTB = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
_fc = {}
def font(s, b=False):
    if (s, b) not in _fc:
        _fc[(s, b)] = ImageFont.truetype(FONTB if b else FONT, s)
    return _fc[(s, b)]
def smooth(x):
    x = np.clip(x, 0, 1); return x * x * (3 - 2 * x)
_grad = np.linspace(0, 1, H)[:, None, None]
SKY = ((np.array([18, 24, 32]) * (1 - _grad) + np.array([44, 54, 66]) * _grad) * np.ones((1, W, 1))).astype(np.uint8)
ORANGE, BLUE, GREY, WHITE = (255, 150, 90), (140, 200, 255), (200, 208, 216), (255, 255, 255)

def caption(img, title, sub=None, right=None):
    im = Image.fromarray(np.ascontiguousarray(img)); dr = ImageDraw.Draw(im, "RGBA")
    dr.rectangle([0, H - 84, W, H], fill=(10, 14, 20, 225))
    dr.text((36, H - 72), title, font=font(25, True), fill=WHITE)
    if sub: dr.text((36, H - 36), sub, font=font(16), fill=GREY)
    if right: dr.text((W - 36 - dr.textlength(right, font=font(16)), H - 36), right, font=font(16), fill=ORANGE)
    return im, dr

_R = None
def R():
    global _R
    if _R is None:
        import render_base
        _R = render_base
    return _R

mc = pb.connect(pb.DIRECT)
def look(eye, target, fov, w, h, near=0.02, far=8.0):
    view = pb.computeViewMatrix(list(map(float, eye)), list(map(float, target)), [0, 0, 1], physicsClientId=mc)
    proj = pb.computeProjectionMatrixFOV(float(fov), w / h, near, far, physicsClientId=mc)
    return np.array(proj).reshape(4, 4).T @ np.array(view).reshape(4, 4).T, np.array(eye, dtype=float)

def orbit(target, dist, az, el):
    az, el = np.radians(az), np.radians(el)
    return np.asarray(target) + dist * np.array([np.cos(el) * np.cos(az), np.cos(el) * np.sin(az), np.sin(el)])

def project(pts, M, w, h):
    ph = np.concatenate([pts, np.ones(pts.shape[:-1] + (1,))], -1) @ M.T
    ndc = ph[..., :3] / ph[..., 3:4]
    return np.stack([(ndc[..., 0] + 1) * 0.5 * w, (1 - ndc[..., 1]) * 0.5 * h], -1), (ndc[..., 2] + 1) * 0.5

# ------------------------------------------------------------ voxel painter
SHADE = {(0, 0, 1): 0.92, (1, 0, 0): 0.74, (-1, 0, 0): 0.74, (0, 1, 0): 1.0, (0, -1, 0): 0.62}
def paint(img, act, vals, grid, M, eye, lut, vmin, vmax, nan_rgb=(92, 98, 108), shade=SHADE):
    """Draw the exposed faces of the voxels in `act` onto the PIL image, coloured by vals through lut."""
    x, y, z, d = grid
    nx, ny, nz = act.shape
    w, h = img.size
    dr = ImageDraw.Draw(img)
    pad = np.pad(act, 1)
    hx, hy, hz = d / 2
    polys, depths, cols = [], [], []
    for (ax, ay, az), sh in shade.items():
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

_RISK = np.stack([np.interp(np.linspace(0, 1, 256), [0, 0.5, 1.0], c) for c in ((124, 226, 255), (132, 98, 232), (144, 43, 130))], 1)
def lut_of(name):
    if name == "risk": return _RISK
    return (plt.get_cmap(name)(np.linspace(0, 1, 256))[:, :3] * 255)

def bar(dr, x, y0, y1, lut, lo, hi, label, fmt="{:.0f}", ticks=5):
    if hi == 1 and lo == 0: ticks = 3
    dr.rectangle([x - 86, y0 - 40, x + 30, y1 + 16], fill=(10, 14, 20, 200))
    for yy in range(y0, y1):
        dr.line([x, yy, x + 16, yy], fill=tuple(int(v) for v in lut[int(255 * (y1 - yy) / (y1 - y0))]))
    dr.rectangle([x, y0, x + 16, y1], outline=GREY)
    for i in range(ticks):
        v = lo + (hi - lo) * i / (ticks - 1); yy = y1 - (y1 - y0) * i / (ticks - 1)
        s = fmt.format(v); dr.line([x - 5, yy, x, yy], fill=GREY)
        dr.text((x - 10 - dr.textlength(s, font=font(13)), yy - 8), s, font=font(13), fill=GREY)
    dr.text((x + 16 - dr.textlength(label, font=font(13)), y0 - 26), label, font=font(13), fill=GREY)

# ----------------------------------------------------------------- A. title
STEPS = ["a photo", "a parametric model", "a robot program", "the build and its temperatures", "sections and defect indicators",
         "tuned settings", "another alloy"]
def frame_title(f, n):
    im = Image.fromarray(SKY.copy()); dr = ImageDraw.Draw(im, "RGBA")
    a = smooth(f / 15)
    dr.text((80, 150), "OPEN", font=font(92, True), fill=(int(230 * a),) * 3)
    dr.text((80 + dr.textlength("OPEN", font=font(92, True)), 150), "WAAM", font=font(92, True), fill=(int(226 * a), int(98 * a), int(43 * a)))
    dr.text((84, 270), "From a photograph of a part to a tuned wire-arc build", font=font(30), fill=tuple(int(v * a) for v in GREY))
    for i, s in enumerate(STEPS):
        b = smooth((f - 18 - 6 * i) / 12)
        dr.text((84, 350 + 36 * i), f"{i + 1}", font=font(22, True), fill=tuple(int(v * b) for v in ORANGE))
        dr.text((120, 350 + 36 * i), s, font=font(22), fill=tuple(int(v * b) for v in WHITE))
    return np.asarray(im)

# ----------------------------------------------------------------- B. photo
_ph = {}
def photo_data():
    if _ph: return _ph
    from openwaam.vision import find_parts
    rgb = np.asarray(Image.open(IMG).convert("RGB")); g = rgb.astype(float).mean(2)
    parts = find_parts(g)
    box, mask = parts[0]
    crop = g[box[0]:box[1], box[2]:box[3]]
    ys, xs = np.nonzero(mask); cy, cx = ys.mean(), xs.mean()
    ev, evec = np.linalg.eigh(np.cov(np.c_[xs - cx, ys - cy].T))
    a, b = 2 * np.sqrt(ev[1]), 2 * np.sqrt(ev[0]); ang = np.arctan2(evec[1, 1], evec[0, 1])
    nth = 720; th = np.linspace(0, 2 * np.pi, nth, endpoint=False)
    sm = ndi.gaussian_filter(crop, 1.0); spec = np.zeros(nth // 2 + 1)
    def ring(rho):
        u, v = rho * a * np.cos(th), rho * b * np.sin(th)
        return cx + u * np.cos(ang) - v * np.sin(ang), cy + u * np.sin(ang) + v * np.cos(ang)
    for rho in np.linspace(0.5, 0.88, 14):
        x, y = ring(rho); s = ndi.map_coordinates(sm, [y, x], order=1, mode="nearest")
        s = s - ndi.uniform_filter1d(s, nth // 8, mode="wrap"); spec += np.abs(np.fft.rfft(s * np.hanning(nth))) ** 2
    rhos = np.linspace(0.3, 0.95, 70)
    strip = np.stack([ndi.map_coordinates(crop, [ring(r)[1], ring(r)[0]], order=1, mode="nearest") for r in rhos[::-1]])
    _ph.update(rgb=rgb, parts=parts, box=box, crop=crop, ring=ring, spec=spec, strip=strip, n=EST.blade_count)
    return _ph

def frame_photo(f, n):
    d = photo_data()
    im = Image.fromarray(SKY.copy()); dr = ImageDraw.Draw(im, "RGBA")
    S = 590; sc = S / d["rgb"].shape[0]; ox, oy = 44, 24
    a = smooth(f / 20)
    ph = Image.fromarray(d["rgb"]).resize((S, S), Image.LANCZOS)
    im.paste(Image.blend(Image.fromarray(SKY[oy:oy + S, ox:ox + S].copy()), ph, float(a)), (ox, oy))
    sel = smooth((f - 95) / 20)
    for i, (box, _) in enumerate(d["parts"]):
        b = smooth((f - 35 - 5 * i) / 10)
        if b <= 0: continue
        r = [ox + box[2] * sc, oy + box[0] * sc, ox + box[3] * sc, oy + box[1] * sc]
        if i == 0:
            dr.rectangle(r, outline=ORANGE + (int(255 * b),), width=3)
        else:
            dr.rectangle(r, outline=(140, 200, 255, int(255 * b * (1 - 0.6 * sel))), width=2)
            if sel > 0: dr.rectangle(r, fill=(18, 24, 32, int(150 * sel)))
        dr.text((r[0] + 6, r[1] + 4), str(i + 1), font=font(16, True), fill=(20, 26, 34, int(255 * b)))
    px = 690
    if f > 28:
        dr.text((px, 30), f"{len(d['parts'])} parts found against the background", font=font(19, True), fill=WHITE)
    if sel > 0:
        Z = 250; c = d["crop"]; zs = Z / max(c.shape)
        cim = Image.fromarray(np.clip(c, 0, 255).astype(np.uint8)).convert("RGB").resize((int(c.shape[1] * zs), int(c.shape[0] * zs)), Image.LANCZOS)
        cx0, cy0 = px, 66
        im.paste(Image.blend(Image.fromarray(SKY[cy0:cy0 + cim.size[1], cx0:cx0 + cim.size[0]].copy()), cim, float(sel)), (cx0, cy0))
        e = smooth((f - 115) / 30)
        for k, rho in enumerate(np.linspace(0.5, 0.88, 5)):
            if e * 5 > k:
                x, y = d["ring"](rho)
                dr.line([(cx0 + xx * zs, cy0 + yy * zs) for xx, yy in zip(np.r_[x, x[0]], np.r_[y, y[0]])], fill=ORANGE + (220,), width=1)
        tx = px + 270
        if f > 110:
            dr.text((tx, 74), "part 1 selected", font=font(17, True), fill=ORANGE)
            dr.text((tx, 102), f"tilt to the camera  {EST.view_tilt_deg:.0f}°", font=font(16), fill=GREY)
            dr.text((tx, 126), "rings sampled around", font=font(16), fill=GREY)
            dr.text((tx, 148), "the hub", font=font(16), fill=GREY)
    u = smooth((f - 150) / 25)
    if u > 0:
        st = d["strip"]; sw, sh = 540, 70
        sim = Image.fromarray(np.clip(st, 0, 255).astype(np.uint8)).convert("RGB").resize((sw, sh), Image.LANCZOS)
        rev = int(sw * u)
        im.paste(sim.crop((0, 0, rev, sh)), (px, 350))
        dr.text((px, 326), "the same rings unrolled, 0 to 360°: blades become stripes", font=font(15), fill=GREY)
    v = smooth((f - 185) / 25)
    if v > 0:
        spec = d["spec"][5:46]; k = np.arange(5, 46); top = spec.max()
        bx, by, bw, bh = px, 560, 540, 100
        dr.text((px, 436), "how often the pattern repeats per turn", font=font(15), fill=GREY)
        for kk, s in zip(k, spec):
            x0 = bx + (kk - 5) * bw / 41
            hgt = bh * s / top * v
            dr.rectangle([x0, by - hgt, x0 + bw / 41 - 3, by], fill=ORANGE if kk == d["n"] else (110, 124, 140))
        for kk in (5, 10, 15, 20, 25, 30, 35, 40, 45):
            dr.text((bx + (kk - 5) * bw / 41, by + 4), str(kk), font=font(12), fill=GREY)
        if f > 205:
            dr.text((px, 590), f"{d['n']} blades", font=font(24, True), fill=ORANGE)
            dr.text((px + 150, 596), f"taken as {imp.n_blades} full blades + {imp.n_splitters} splitters", font=font(16), fill=WHITE)
    im, dr = caption(np.asarray(im), "Step 1. Read the part from a photo",
                     "The photo gives the outline, the tilt and the blade count. Diameter (200 mm) is given; "
                     "hub curve, backsweep and lean come from a template.")
    return np.asarray(im)

# ------------------------------------------------------------- D. toolpath
_tp = {}
def path_data():
    if _tp: return _tp
    L = imp.layers(lh, so)
    _tp["L"] = [[np.c_[l, np.full(len(l), (k + 1) * lh)] for l in loops] for k, loops in enumerate(L)]
    return _tp

def frame_path(f, n):
    L = path_data()["L"]; N = len(L)
    s = f / (n - 1)
    prog = smooth((s - 0.04) / 0.8) * N
    im = Image.fromarray(SKY.copy()); dr = ImageDraw.Draw(im, "RGBA")
    M, eye = look(orbit([0.03, 0, 0.022], 0.40, -60 + 50 * s, 36), [0.03, 0, 0.022], 36, W, H)
    lutc = lut_of("viridis")
    for k in range(min(int(np.ceil(prog)), N)):
        part = min(prog - k, 1.0)
        cur = (k == int(prog)) and prog < N
        col = WHITE if cur else tuple(int(v) for v in lutc[int(70 + 180 * k / (N - 1))])
        loops = L[k]
        tot = sum(len(l) for l in loops); lim = int(tot * part); done = 0
        for l in loops:
            m = min(len(l), lim - done)
            if m < 2: break
            p2, _ = project(l[:m], M, W, H)
            dr.line([tuple(v) for v in p2], fill=col + (255,), width=2 if cur else 1)
            done += len(l)
    k = min(int(prog), N - 1)
    dr.rectangle([24, 22, 420, 148], fill=(10, 14, 20, 190))
    dr.text((38, 30), f"layer {k + 1} of {N}", font=font(20, True), fill=WHITE)
    dr.text((38, 60), f"bead {PLAN.bead.width * 1e3:.1f} mm wide, layers {lh * 1e3:.2f} mm", font=font(16), fill=GREY)
    dr.text((38, 82), f"rings fill the hub, {so * 1e3:.1f} mm apart", font=font(16), fill=GREY)
    dr.text((38, 104), "one bead per blade", font=font(16), fill=GREY)
    dr.text((38, 126), f"{PLAN.toolpath.weld_length:.1f} m of bead in all", font=font(16), fill=ORANGE)
    im, dr = caption(np.asarray(im), "Step 3. A robot program: slice the part into beads",
                     "Planar layers sized to the weld bead the arc settings produce. No layer overhangs the one below except the blade lean.")
    return np.asarray(im)

# ------------------------------------------------- H. sections (thermal history, defects)
_fd = {}
def fields(tag):
    if tag not in _fd:
        z = np.load(f"{tag}.npz"); _fd[tag] = {k: z[k] for k in z.files if k not in ("T",)}
        _fd[tag]["meta"] = json.load(open(f"{tag}.json"))
    return _fd[tag]

def part_view(F, vals, lut, vmin, vmax, w, h, cut=0.0, az=62, el=20, dist=0.29):
    """Cut the part at y = cut (metres from the axis; everything on the camera side is removed) and render it."""
    grid = (F["x"], F["y"], F["z"], F["d"])
    act = F["born"] & (F["y"][None, :, None] <= cut)
    open_ = float(np.clip(cut / 0.1, 0, 1))
    tgt = np.array([0.0, -0.022 * (1 - open_), 0.036])
    M, eye = look(orbit(tgt, dist + 0.07 * open_, az, el), tgt, 34, w, h)
    img = Image.fromarray(SKY[:h, :w].copy())
    paint(img, act, vals, grid, M, eye, lut, vmin, vmax)
    return img

def sec_maps(F):
    liq = float(F["T_liquidus"])
    return [("peak temperature", "°C", F["peak_temperature"] - 273.15, "inferno", (1400, 2900), "How hot each piece of metal got."),
            ("time liquid", "s", F["time_liquid"], "viridis", (0, 8), "Longest in the thin blades and the nose, where heat cannot escape."),
            ("cooling rate at solidification", "K/s", F["cooling_rate"], "cividis", (0, 600), "Fast near the cold plate, slow in the blades."),
            ("indicator: lack of fusion", "risk", F["risk_lack_of_fusion"], "risk", (0, 1), "Metal inside the part that a later bead never remelted."),
            ("indicator: vaporisation", "risk", F["risk_vaporisation"], "risk", (0, 1), "Peak temperature close to boiling: porosity and spatter."),
            ("indicator: slow cooling", "risk", F["risk_slow_cooling"], "risk", (0, 1), "Heat building up: coarse structure, bead flattening.")]

N_CUT, N_MAP = 60, 62
def frame_sections(f, n):
    F = fields("in718"); maps = sec_maps(F)
    R_ = float(F["y"][-1]) + 0.01
    if f < N_CUT:
        u = smooth(f / (N_CUT - 8)); cut = R_ * (1 - u); i = 0; mix = 0.0
    else:
        cut = 0.0; g = f - N_CUT; i = min(g // N_MAP, len(maps) - 1); mix = smooth((g - i * N_MAP) / 10) if i > 0 else 0.0
    name, unit, vals, cm, (lo, hi), note = maps[i]
    az = 62 + 10 * np.sin(2 * np.pi * f / n)
    img = part_view(F, vals, lut_of(cm), lo, hi, W, H - 84, cut, az=az)
    if 0 < i and mix < 1:
        p = maps[i - 1]
        img = Image.blend(part_view(F, p[2], lut_of(p[3]), p[4][0], p[4][1], W, H - 84, cut, az=az), img, float(mix))
    full = SKY.copy(); full[:H - 84] = np.asarray(img)
    step = "Step 5. Section the part: thermal-history maps" if i < 3 else "Step 5. Section the part: defect indicators"
    im, dr = caption(full, step, note if f >= N_CUT else "Every voxel keeps its own history through the build. Cut the part open to read it.")
    dr.rectangle([24, 22, 470, 92], fill=(10, 14, 20, 190))
    dr.text((38, 30), name, font=font(22, True), fill=WHITE)
    dr.text((38, 62), f"Inconel 718, section through the axis", font=font(15), fill=GREY)
    bar(dr, W - 62, 70, 380, lut_of(cm), lo, hi, unit, "{:.1f}" if hi <= 10 else "{:.0f}")
    if i >= 3:
        k = name.split(": ")[1].replace(" ", "_")
        dr.text((38, 104), f"{100 * F['meta']['fraction'][k]:.1f} % of the part flagged", font=font(17, True), fill=ORANGE)
    return np.asarray(im)

# ---------------------------------------------------------------- I. tuning
IND = ["lack_of_fusion", "vaporisation", "slow_cooling"]
def frame_tuning(f, n):
    A, B = fields("in718"), fields("in718_tuned")
    hw, hh = W // 2, H - 84 - 150
    lut = lut_of("risk")
    full = SKY.copy()
    az = 62 + 8 * np.sin(2 * np.pi * f / n)
    for j, F in enumerate((A, B)):
        flag = np.nanmax(np.stack([np.nan_to_num(F["risk_" + k]) for k in IND]), 0)
        full[:hh, j * hw:(j + 1) * hw] = np.asarray(part_view(F, flag, lut, 0, 1, hw, hh, 0.0, az=az, dist=0.40))
    im, dr = caption(full, "Step 6. Tune the arc settings against the indicators",
                     "A search over hub power, blade power and interpass temperature. The blades wanted 30 % less arc power than the hub.")
    dr.text((30, 22), "starting settings", font=font(20, True), fill=WHITE)
    dr.text((30, 50), "same arc power everywhere", font=font(15), fill=GREY)
    dr.text((hw + 30, 22), "tuned", font=font(20, True), fill=ORANGE)
    dr.text((hw + 30, 50), "blade arc power × 0.7", font=font(15), fill=GREY)
    dr.line([hw, 0, hw, hh], fill=(60, 72, 86), width=1)
    y0 = hh + 6
    dr.rectangle([0, y0, W, H - 84], fill=(10, 14, 20, 235))
    g = smooth((f - 20) / 40)
    names = ["lack of fusion", "vaporisation", "slow cooling", "all three"]
    va = [A["meta"]["fraction"][k] for k in IND]; vb = [B["meta"]["fraction"][k] for k in IND]
    va.append(sum(va)); vb.append(sum(vb)); top = max(va + vb)
    for i, nm in enumerate(names):
        x0 = 60 + i * 300
        dr.text((x0, y0 + 10), nm, font=font(16, True), fill=WHITE)
        for j, (v, col, lab) in enumerate(((va[i], (138, 148, 160), "start"), (vb[i], (226, 98, 43), "tuned"))):
            yy = y0 + 40 + j * 36
            dr.rectangle([x0, yy, x0 + 170 * v / top * g + 2, yy + 24], fill=col)
            dr.text((x0 + 170 * v / top * g + 10, yy + 3), f"{100 * v * g:.1f} %", font=font(15), fill=WHITE)
    dr.text((W - 330, 30), "colour: highest of the three indicators", font=font(13), fill=GREY)
    return np.asarray(im)

# ---------------------------------------------------------------- J. alloys
def alloy_maps(F):
    return [("peak temperature ÷ liquidus", F["peak_temperature"] / F["T_liquidus"], "inferno", (1.0, 2.0), "{:.2f}"),
            (f"time above {F['T_critical'] - 273.15:.0f} °C since last melt (s)", F["time_above_critical"], "magma", (0, 25), "{:.0f}"),
            ("cooling rate at solidification (K/s)", F["cooling_rate"], "cividis", (0, 700), "{:.0f}")]
NOTES = ["Titanium runs hotter on the same settings: it needs less energy to melt and conducts heat away more slowly.",
         "Ti-6Al-4V sits above its beta transus far longer than IN718 sits in its liquation range: coarser grains.",
         "Titanium freezes faster; Inconel cools slowly in the blades, where Laves phase coarsens."]
N_AL = 85
def frame_alloys(f, n):
    A, B = fields("in718"), fields("ti64")
    hw, hh = W // 2, H - 84
    i = min(f // N_AL, 2); mix = smooth((f - i * N_AL) / 10) if i > 0 else 1.0
    full = SKY.copy()
    az = 62 + 8 * np.sin(2 * np.pi * f / n)
    meds = []
    for j, F in enumerate((A, B)):
        nm, vals, cm, (lo, hi), fmt = alloy_maps(F)[i]
        img = part_view(F, vals, lut_of(cm), lo, hi, hw, hh, 0.0, az=az, dist=0.40)
        if mix < 1:
            p = alloy_maps(F)[i - 1]
            img = Image.blend(part_view(F, p[1], lut_of(p[2]), p[3][0], p[3][1], hw, hh, 0.0, az=az, dist=0.40), img, float(mix))
        full[:hh, j * hw:(j + 1) * hw] = np.asarray(img)
        meds.append((nm, fmt.format(float(np.nanmedian(vals[F["born"]])))))
    im, dr = caption(full, "Step 7. Same part, same settings, another alloy", NOTES[i])
    dr.line([hw, 0, hw, hh], fill=(60, 72, 86), width=1)
    for j, (lab, F) in enumerate((("Inconel 718", A), ("Ti-6Al-4V", B))):
        dr.rectangle([j * hw + 20, 18, j * hw + 470, 104], fill=(10, 14, 20, 190))
        dr.text((j * hw + 32, 24), lab, font=font(22, True), fill=WHITE if j == 0 else ORANGE)
        dr.text((j * hw + 32, 54), meds[j][0], font=font(15), fill=GREY)
        dr.text((j * hw + 32, 76), f"median {meds[j][1]}", font=font(16, True), fill=WHITE)
    nm, vals, cm, (lo, hi), fmt = alloy_maps(A)[i]
    lut = lut_of(cm); bx, bw, by = hw - 170, 340, hh - 44
    dr.rectangle([bx - 14, by - 10, bx + bw + 14, by + 38], fill=(10, 14, 20, 210))
    for xx in range(bw):
        dr.line([bx + xx, by, bx + xx, by + 12], fill=tuple(int(v) for v in lut[int(255 * xx / (bw - 1))]))
    for t in range(5):
        v = lo + (hi - lo) * t / 4; s_ = ("{:.2f}" if hi <= 3 else "{:.0f}").format(v)
        dr.text((bx + bw * t / 4 - dr.textlength(s_, font=font(13)) / 2, by + 16), s_, font=font(13), fill=GREY)
    return np.asarray(im)

# ------------------------------------------------------------------- K. end
def frame_end(f, n):
    A, B, T = fields("in718")["meta"], fields("in718_tuned")["meta"], fields("ti64")["meta"]
    im = Image.fromarray(SKY.copy()); dr = ImageDraw.Draw(im, "RGBA")
    a = smooth(f / 15)
    dr.text((70, 46), "What came out", font=font(40, True), fill=tuple(int(v * a) for v in WHITE))
    hms = lambda t: f"{int(t) // 3600} h {int(t) % 3600 // 60:02d} min"
    wire = PLAN.toolpath.deposited_volume(PLAN.process.bead_area)
    rows = [("part read from the photo", f"{EST.blade_count} blades, Ø200 mm (given)"),
            ("robot program", f"{PLAN.toolpath.n_layers} layers, {PLAN.toolpath.weld_length:.1f} m of bead, all points reachable"),
            ("Inconel 718 build", f"{hms(A['build_time'])}, {wire * A['rho']:.1f} kg of wire, {A['energy_in'] / 3.6e6:.1f} kWh"),
            ("flagged by the indicators", f"{100 * sum(A['fraction'][k] for k in IND):.1f} %  →  {100 * sum(B['fraction'][k] for k in IND):.1f} % after tuning"),
            ("same settings in Ti-6Al-4V", f"{100 * T['fraction']['vaporisation']:.0f} % flagged for overheating, against {100 * A['fraction']['vaporisation']:.0f} %")]
    for i, (k, v) in enumerate(rows):
        b = smooth((f - 12 - 9 * i) / 14)
        dr.text((74, 140 + 62 * i), k, font=font(19), fill=tuple(int(c * b) for c in GREY))
        dr.text((74, 164 + 62 * i), v, font=font(24, True), fill=tuple(int(c * b) for c in WHITE))
    b = smooth((f - 70) / 20)
    dr.rectangle([70, 470, W - 70, 580], outline=tuple(int(c * b) for c in (226, 98, 43)), width=2)
    for i, s in enumerate(["The indicators are screening tools with uncalibrated thresholds, not defect rates.",
                           "Nothing here has been compared with a real build. Percentages depend on the voxel size (3 mm here).",
                           "Absolute peak temperatures are high: the model has no evaporative cooling."]):
        dr.text((90, 484 + 30 * i), s, font=font(18), fill=tuple(int(c * b) for c in GREY))
    dr.text((70, 630), "github.com/BaratiLab/openwaam", font=font(22, True), fill=tuple(int(c * b) for c in ORANGE))
    return np.asarray(im)

# ---------------------------------------------------------------- registry
def rb(name):
    return lambda f, n: getattr(R(), name)(f, n)
SCENES = [("a_title", frame_title, 75), ("b_photo", frame_photo, 255), ("c_model", rb("frame_model"), 135),
          ("d_path", frame_path, 180), ("e_approach", rb("frame_approach"), 90), ("f_build", None, 0),
          ("g_cool", None, 0), ("h_sections", frame_sections, N_CUT + 6 * N_MAP), ("i_tuning", frame_tuning, 210),
          ("j_alloys", frame_alloys, 3 * N_AL), ("k_end", frame_end, 210)]

def scene(name):
    for nm, fn, n in SCENES:
        if nm == name:
            if nm == "f_build": return R().frame_build, R().N_BUILD
            if nm == "g_cool": return R().frame_cool, R().N_COOL
            return fn, n
    raise KeyError(name)

def encode(name, lo=0, hi=None):
    fn, n = scene(name)
    hi = n if hi is None else hi
    tag = name if (lo, hi) == (0, n) else f"{name}_{lo:04d}"
    tmp = f"{tag}.tmp.mp4"
    ff = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(FPS),
                           "-i", "-", "-c:v", "libx264", "-crf", "18", "-preset", "veryfast", "-pix_fmt", "yuv420p", tmp], stdin=subprocess.PIPE)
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
