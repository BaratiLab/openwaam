"""Film of the bracket: photo -> my reading -> printability -> slices -> robot build -> sections -> lower power.

usage: python bfilm.py test name:frame ...   |   python bfilm.py NAME [lo hi]
"""
import json, os, subprocess, sys
import numpy as np
from PIL import Image, ImageDraw
import pybullet as pb
import film as F                      # shared helpers: painter, camera, captions (loads film_plan.pkl from this folder)
from film import W, H, FPS, SKY, ORANGE, BLUE, GREY, WHITE, font, smooth, caption, look, orbit, project, paint, lut_of, bar, R

PHOTO = "/mnt/user-data/uploads/047d830c-image.webp"
PLAN = F.PLAN
part, lh, so = PLAN.part, PLAN.layer_height, PLAN.step_over
AN = F.FP["analysis"]
TGT = np.array([0.0, 0.0, 0.05])

# ----------------------------------------------------------------- title
STEPS = ["a photo", "the part, read from it by eye", "can a vertical torch build it?", "slices and a robot program",
         "the build and its temperatures", "sections and defect indicators", "lower arc power"]
def frame_title(f, n):
    im = Image.fromarray(SKY.copy()); dr = ImageDraw.Draw(im, "RGBA")
    a = smooth(f / 15)
    dr.text((80, 150), "OPEN", font=font(92, True), fill=(int(230 * a),) * 3)
    dr.text((80 + dr.textlength("OPEN", font=font(92, True)), 150), "WAAM", font=font(92, True), fill=(int(226 * a), int(98 * a), int(43 * a)))
    dr.text((84, 270), "A topology-optimised bracket, from one photograph", font=font(30), fill=tuple(int(v * a) for v in GREY))
    for i, s in enumerate(STEPS):
        b = smooth((f - 18 - 6 * i) / 12)
        dr.text((84, 350 + 36 * i), f"{i + 1}", font=font(22, True), fill=tuple(int(v * b) for v in ORANGE))
        dr.text((120, 350 + 36 * i), s, font=font(22), fill=tuple(int(v * b) for v in WHITE))
    return np.asarray(im)

# ------------------------------------------------------- photo and reading
_cache = {}
def stl_view(w, h, eye, target, fov, color=(0.74, 0.76, 0.80)):
    key = (w, h, tuple(np.round(eye, 4)), fov)
    if key not in _cache:
        if "mc" not in _cache:
            c = pb.connect(pb.DIRECT)
            pb.createMultiBody(0, -1, pb.createVisualShape(pb.GEOM_MESH, fileName="impeller.stl", rgbaColor=list(color) + [1],
                                                           specularColor=[0.5] * 3, physicsClientId=c), physicsClientId=c)
            _cache["mc"] = c
        c = _cache["mc"]
        V = pb.computeViewMatrix(list(map(float, eye)), list(map(float, target)), [0, 0, 1], physicsClientId=c)
        P = pb.computeProjectionMatrixFOV(fov, w / h, 0.05, 5, physicsClientId=c)
        im = pb.getCameraImage(w, h, V, P, renderer=pb.ER_TINY_RENDERER, shadow=1, lightDirection=[-0.4, -0.7, 1.2], physicsClientId=c)
        rgb = np.reshape(np.asarray(im[2], dtype=np.uint8), (h, w, 4))[:, :, :3].copy()
        sky = np.reshape(np.asarray(im[3], dtype=np.float32), (h, w)) >= 0.99999
        _cache[key] = (rgb, sky)
        if len(_cache) > 40:
            for k in [k for k in _cache if k != "mc"][:10]: _cache.pop(k)
    return _cache[key]

READ = ["two arched rails, side by side", "a flat frame underneath, with diagonals", "struts from the rails down to the frame",
        "a triangular web under each rail", "bosses with bolt holes at the ends and the middle"]
def frame_photo(f, n):
    im = Image.fromarray(SKY.copy()); dr = ImageDraw.Draw(im, "RGBA")
    pw, phh = 600, 337
    ph = Image.open(PHOTO).convert("RGB").resize((pw, phh), Image.LANCZOS)
    a = smooth(f / 20)
    im.paste(Image.blend(Image.fromarray(SKY[60:60 + phh, 30:30 + pw].copy()), ph, float(a)), (30, 60))
    dr.text((30, 30), "the photo", font=font(18, True), fill=WHITE)
    for i, s in enumerate(READ):
        b = smooth((f - 40 - 22 * i) / 14)
        dr.text((40, 420 + 30 * i), "•  " + s, font=font(18), fill=tuple(int(c * b) for c in GREY))
    m = smooth((f - 150) / 30)
    if m > 0:
        az = -125 + 14 * np.sin(2 * np.pi * (f - 150) / 240)
        eye = orbit([0, 0, 0.04], 0.62, az, 24)
        rgb, sky = stl_view(pw, phh, eye, [0, 0, 0.04], 26)
        rgb = rgb.copy(); rgb[sky] = SKY[60:60 + phh, 650:650 + pw][sky]
        im.paste(Image.blend(Image.fromarray(SKY[60:60 + phh, 650:650 + pw].copy()), Image.fromarray(rgb), float(m)), (650, 60))
        dr.text((650, 30), "the same structure as a solid", font=font(18, True), fill=tuple(int(c * m) for c in ORANGE))
        for i, s in enumerate([f"{1e3 * part.size[0]:.0f} × {1e3 * part.size[1]:.0f} × {1e3 * part.size[2]:.0f} mm (the length is assumed)",
                               f"{1e6 * part.volume()['total']:.0f} cm³, {part.volume()['total'] * 4420:.1f} kg in Ti-6Al-4V",
                               "simplified: fewer members than the real part"]):
            dr.text((660, 420 + 30 * i), s, font=font(18), fill=tuple(int(c * m) for c in GREY))
    im, dr = caption(np.asarray(im), "Steps 1 and 2. A photo, and the part read from it by eye",
                     "No learned 3-D model here: the structure in the photo was interpreted and drawn as tubes, webs and bosses. Not a measurement.")
    return np.asarray(im)

# ----------------------------------------------------------- printability
_pr = {}
def print_data():
    if not _pr:
        occ = part.occ
        sup, _ = part.supported()
        n = [s - s % 2 for s in occ.shape]
        pool = lambda a: a[:n[0], :n[1], :n[2]].reshape(n[0] // 2, 2, n[1] // 2, 2, n[2] // 2, 2).any(axis=(1, 3, 5))
        o2, u2 = pool(occ), pool(occ & ~sup)
        h = 2 * part.h
        x0, y0 = part._xy0()
        grid = (x0 + (np.arange(o2.shape[0]) + 0.5) * h, y0 + (np.arange(o2.shape[1]) + 0.5) * h, (np.arange(o2.shape[2]) + 0.5) * h, np.full(3, h))
        _pr.update(occ=o2, un=u2.astype(float), grid=grid, table=part.best_orientation()[2])
    return _pr
_PLUT = np.stack([np.interp(np.linspace(0, 1, 256), [0, 1], c) for c in ((150, 240), (158, 120), (170, 50))], 1)
def frame_print(f, n):
    d = print_data()
    s = f / (n - 1)
    M, eye = look(orbit(TGT, 0.80, -110 + 60 * s, 22), TGT, 34, W, H - 84)
    img = Image.fromarray(SKY[:H - 84].copy())
    k = int(np.clip((s / 0.55), 0, 1) * d["occ"].shape[2])          # reveal bottom-up
    act = d["occ"].copy(); act[:, :, k:] = False
    paint(img, act, d["un"], d["grid"], M, eye, _PLUT, 0, 1)
    full = SKY.copy(); full[:H - 84] = np.asarray(img)
    im, dr = caption(full, "Step 3. Can a vertical torch build it in flat layers?",
                     "Grey rests on metal below it. Orange leans out more than 30° from the layer below, or hangs in the air.")
    dr.rectangle([24, 22, 520, 150], fill=(10, 14, 20, 190))
    dr.text((38, 30), f"{100 * AN['unsupported_fraction']:.0f} % of the part overhangs", font=font(22, True), fill=ORANGE)
    dr.text((38, 62), "with the base on the plate", font=font(16), fill=GREY)
    if s > 0.6:
        t = d["table"]; best = min(t, key=lambda u: t[u][0])
        dr.text((38, 90), f"best of six build directions: {100 * t[best][0]:.0f} %  (standing on its end)", font=font(16), fill=WHITE)
        dr.text((38, 114), "this shape needs a positioner or supports", font=font(16), fill=BLUE)
    return np.asarray(im)

# --------------------------------------------------------------- slices
_tp = {}
def frame_path(f, n):
    if not _tp:
        L = part.layers(lh, so)
        _tp["L"] = [[np.c_[l, np.full(len(l), (k + 1) * lh)] for l in loops] for k, loops in enumerate(L)]
    L = _tp["L"]; N = len(L)
    s = f / (n - 1)
    prog = smooth((s - 0.04) / 0.8) * N
    im = Image.fromarray(SKY.copy()); dr = ImageDraw.Draw(im, "RGBA")
    M, eye = look(orbit(TGT, 0.80, -115 + 50 * s, 30), TGT, 34, W, H)
    lutc = lut_of("viridis")
    for k in range(min(int(np.ceil(prog)), N)):
        cur = (k == int(prog)) and prog < N
        col = WHITE if cur else tuple(int(v) for v in lutc[int(70 + 180 * k / (N - 1))])
        loops = L[k]; tot = sum(len(l) for l in loops); lim = int(tot * min(prog - k, 1.0)); done = 0
        for l in loops:
            m = min(len(l), lim - done)
            if m >= 2:
                p2, _ = project(l[:m], M, W, H)
                dr.line([tuple(v) for v in p2], fill=col + (255,), width=2 if cur else 1)
            done += len(l)
    k = min(int(prog), N - 1)
    dr.rectangle([24, 22, 440, 128], fill=(10, 14, 20, 190))
    dr.text((38, 30), f"layer {k + 1} of {N}", font=font(20, True), fill=WHITE)
    dr.text((38, 60), f"bead {PLAN.bead.width * 1e3:.1f} mm wide, layers {lh * 1e3:.2f} mm", font=font(16), fill=GREY)
    dr.text((38, 82), "each member becomes rings; thin ones a single bead", font=font(16), fill=GREY)
    dr.text((38, 104), f"{PLAN.toolpath.weld_length:.1f} m of bead in all", font=font(16), fill=ORANGE)
    im, dr = caption(np.asarray(im), "Step 4. Slice it anyway, to see what the build would do",
                     "Above the base frame every layer is a set of separate islands, one per member.")
    return np.asarray(im)

# --------------------------------------------------------------- sections
_fd = {}
def fields(tag):
    if tag not in _fd:
        z = np.load(f"../{tag}/fields.npz"); d = {k: z[k] for k in z.files}
        d["meta"] = json.load(open(f"../{tag}/report.json"))
        _fd[tag] = d
    return _fd[tag]
CUT_SHADE = {(0, 0, 1): 0.9, (1, 0, 0): 0.72, (-1, 0, 0): 0.72, (0, -1, 0): 1.0, (0, 1, 0): 0.6}
Y_RAIL = -0.050
def part_view(Fd, vals, lut, vmin, vmax, w, h, cut, az=-72, el=17, dist=0.74):
    """Remove everything in front of the plane y = cut and look at the cut from the front."""
    grid = (Fd["x"], Fd["y"], Fd["z"], Fd["d"])
    act = Fd["born"] & (Fd["y"][None, :, None] >= cut)
    M, eye = look(orbit(TGT, dist, az, el), TGT, 34, w, h)
    img = Image.fromarray(SKY[:h, :w].copy())
    paint(img, act, vals, grid, M, eye, lut, vmin, vmax, shade=CUT_SHADE)
    return img

def sec_maps(Fd):
    return [("peak temperature", "°C", Fd["peak_temperature"] - 273.15, "inferno", (1700, 3200), "How hot each piece of metal got. Slender members have nowhere to send the heat."),
            ("time liquid", "s", Fd["time_liquid"], "viridis", (0, 8), "Longest in the webs and the base rails."),
            ("time above the beta transus", "s", Fd["time_above_critical"], "magma", (0, 30), "Time above 995 °C after the last melting: this is what coarsens the grains."),
            ("indicator: vaporisation", "risk", Fd["risk_vaporisation"], "risk", (0, 1), "Peak temperature close to boiling: porosity and spatter."),
            ("indicator: melt residence", "risk", Fd["risk_melt_residence"], "risk", (0, 1), "A large, slow pool: the bead sags, worst on members that lean."),
            ("indicator: time critical", "risk", Fd["risk_time_critical"], "risk", (0, 1), "Too long above the beta transus.")]
N_CUT, N_MAP = 60, 62
def frame_sections(f, n):
    Fd = fields("base"); maps = sec_maps(Fd)
    y_lo = float(Fd["y"][0]) - 0.01
    if f < N_CUT:
        cut = y_lo + (Y_RAIL - y_lo) * smooth(f / (N_CUT - 8)); i = 0; mix = 1.0
    else:
        cut = Y_RAIL; g = f - N_CUT; i = min(g // N_MAP, len(maps) - 1); mix = smooth((g - i * N_MAP) / 10) if i > 0 else 1.0
    name, unit, vals, cm, (lo, hi), note = maps[i]
    az = -72 + 9 * np.sin(2 * np.pi * f / n)
    img = part_view(Fd, vals, lut_of(cm), lo, hi, W, H - 84, cut, az=az)
    if mix < 1:
        p = maps[i - 1]
        img = Image.blend(part_view(Fd, p[2], lut_of(p[3]), p[4][0], p[4][1], W, H - 84, cut, az=az), img, float(mix))
    full = SKY.copy(); full[:H - 84] = np.asarray(img)
    step = "Step 6. Section the part: thermal-history maps" if i < 3 else "Step 6. Section the part: defect indicators"
    im, dr = caption(full, step, note if f >= N_CUT else "Cut through the front rail. Every voxel kept its own history through the build.")
    dr.rectangle([24, 22, 480, 92], fill=(10, 14, 20, 190))
    dr.text((38, 30), name, font=font(22, True), fill=WHITE)
    dr.text((38, 62), "Ti-6Al-4V, starting settings, section along the front rail", font=font(15), fill=GREY)
    bar(dr, W - 62, 70, 380, lut_of(cm), lo, hi, unit, "{:.1f}" if hi <= 10 else "{:.0f}")
    if i >= 3:
        k = name.split(": ")[1].replace(" ", "_")
        dr.text((38, 104), f"{100 * Fd['meta']['defect_fraction'][k]:.0f} % of the part flagged", font=font(17, True), fill=ORANGE)
    return np.asarray(im)

# ----------------------------------------------------------------- tuning
IND = ["vaporisation", "melt_residence", "slow_cooling", "time_critical", "lack_of_fusion"]
def frame_tuning(f, n):
    A, B = fields("base"), fields("tuned")
    hw, hh = W // 2, H - 84 - 150
    full = SKY.copy()
    az = -72 + 8 * np.sin(2 * np.pi * f / n)
    for j, Fd in enumerate((A, B)):
        flag = np.nanmax(np.stack([np.nan_to_num(Fd["risk_" + k]) for k in IND]), 0)
        full[:hh, j * hw:(j + 1) * hw] = np.asarray(part_view(Fd, flag, lut_of("risk"), 0, 1, hw, hh, float(Fd["y"][0]) - 0.01, az=az, el=24, dist=0.84))
    im, dr = caption(full, "Step 7. Lower arc power",
                     "Settings carried over from the titanium impeller. The score halves, but a third of the part is still flagged: it wants less power still.")
    dr.text((30, 22), "starting settings", font=font(20, True), fill=WHITE)
    dr.text((hw + 30, 22), "arc power × 0.8  (× 0.7 on single beads)", font=font(20, True), fill=ORANGE)
    dr.line([hw, 0, hw, hh], fill=(60, 72, 86), width=1)
    y0 = hh + 6
    dr.rectangle([0, y0, W, H - 84], fill=(10, 14, 20, 235))
    g = smooth((f - 20) / 40)
    names = ["vaporisation", "melt residence", "slow cooling", "time critical", "lack of fusion"]
    va = [A["meta"]["defect_fraction"][k] for k in IND]; vb = [B["meta"]["defect_fraction"][k] for k in IND]
    top = max(va + vb)
    for i, nm in enumerate(names):
        x0 = 40 + i * 248
        dr.text((x0, y0 + 10), nm, font=font(16, True), fill=WHITE)
        for j, (v, col) in enumerate(((va[i], (138, 148, 160)), (vb[i], (226, 98, 43)))):
            yy = y0 + 40 + j * 36
            dr.rectangle([x0, yy, x0 + 150 * v / top * g + 2, yy + 24], fill=col)
            dr.text((x0 + 150 * v / top * g + 10, yy + 3), f"{100 * v * g:.1f} %", font=font(15), fill=WHITE)
    dr.text((W - 300, hh - 24), "colour: highest of the five indicators", font=font(13), fill=GREY)
    return np.asarray(im)

# -------------------------------------------------------------------- end
def frame_end(f, n):
    A, B = fields("base")["meta"], fields("tuned")["meta"]
    im = Image.fromarray(SKY.copy()); dr = ImageDraw.Draw(im, "RGBA")
    a = smooth(f / 15)
    dr.text((70, 46), "What came out", font=font(40, True), fill=tuple(int(v * a) for v in WHITE))
    hms = lambda t: f"{int(t) // 3600} h {int(t) % 3600 // 60:02d} min"
    rb = A["plan"]["robot"]
    rows = [("the part", f"read by eye from one photo: {1e3 * part.size[0]:.0f} mm long (assumed), {part.volume()['total'] * 4420:.1f} kg of Ti-6Al-4V"),
            ("printability", f"{100 * AN['unsupported_fraction']:.0f} % overhangs with a vertical torch: it needs a positioner or supports"),
            ("robot program", f"{A['plan']['layers']} layers, {A['plan']['weld_length']:.1f} m of bead, all points reachable"),
            ("build, starting settings", f"{hms(A['build_time'])}, {A['energy_kwh']:.1f} kWh, {100 * A['defect_fraction']['vaporisation']:.0f} % flagged for overheating"),
            ("with lower arc power", f"{hms(B['build_time'])}, {B['energy_kwh']:.1f} kWh, {100 * B['defect_fraction']['vaporisation']:.0f} % flagged")]
    for i, (k, v) in enumerate(rows):
        b = smooth((f - 12 - 9 * i) / 14)
        dr.text((74, 130 + 62 * i), k, font=font(19), fill=tuple(int(c * b) for c in GREY))
        dr.text((74, 154 + 62 * i), v, font=font(23, True), fill=tuple(int(c * b) for c in WHITE))
    b = smooth((f - 70) / 20)
    dr.rectangle([70, 462, W - 70, 604], outline=tuple(int(c * b) for c in (226, 98, 43)), width=2)
    for i, s in enumerate(["The model is an interpretation of one photo, simplified. It is not the real part's geometry.",
                           "The thermal results assume the metal stays where it is put, which flat layers would not manage here.",
                           "The indicators are screening tools with uncalibrated thresholds. Nothing was compared with a real build.",
                           "Absolute peak temperatures are high: the model has no evaporative cooling. Grid: 4 mm."]):
        dr.text((90, 474 + 30 * i), s, font=font(17), fill=tuple(int(c * b) for c in GREY))
    dr.text((70, 630), "github.com/BaratiLab/openwaam", font=font(22, True), fill=tuple(int(c * b) for c in ORANGE))
    return np.asarray(im)

# ---------------------------------------------------------------- registry
SCENES = [("a_title", frame_title, 75), ("b_photo", frame_photo, 330), ("p_print", frame_print, 210), ("d_path", frame_path, 180),
          ("e_approach", None, 90), ("f_build", None, 0), ("g_cool", None, 0), ("h_sections", frame_sections, N_CUT + 6 * N_MAP),
          ("i_tuning", frame_tuning, 210), ("k_end", frame_end, 240)]
def scene(name):
    for nm, fn, n in SCENES:
        if nm == name:
            if nm == "e_approach": return R().frame_approach, n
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
