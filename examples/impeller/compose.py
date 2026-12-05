"""Three alloy columns side by side, captions, and the comparison chart.

usage: python compose.py prep | chart | scene NAME | all
"""
import json, os, pickle, subprocess, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image, ImageDraw, ImageFont

W, H, FPS, PW = 1280, 720, 30, 426
MATS = [("in718", "Inconel 718", "IN718", "#ff965a"), ("ti64", "Ti-6Al-4V", "Ti-6Al-4V", "#7fd6ff"), ("ss316", "316L stainless", "316L", "#9dff7a")]
FONT = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"; FONTB = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
_fc = {}
def font(s, b=False):
    if (s, b) not in _fc: _fc[(s, b)] = ImageFont.truetype(FONTB if b else FONT, s)
    return _fc[(s, b)]
def smooth(x):
    x = np.clip(x, 0, 1); return x * x * (3 - 2 * x)
def hms(t):
    t = int(t); return f"{t // 3600}:{t % 3600 // 60:02d}:{t % 60:02d}"

STOPS = [(300, (150, 158, 170)), (420, (128, 104, 168)), (600, (176, 58, 128)), (850, (226, 72, 52)),
         (1150, (246, 140, 30)), (1500, (255, 214, 70)), (1900, (255, 255, 236))]
_t = 300 + np.arange(256) / 255 * 1600
LUT = np.stack([np.interp(_t, [s[0] for s in STOPS], [s[1][c] for s in STOPS]) for c in range(3)], 1)
LUTU = matplotlib.colormaps["viridis"](np.linspace(0, 1, 256))[:, :3] * 255
KCOL = {0: (150, 158, 170), 1: (242, 104, 31), 2: (40, 120, 240), 3: (150, 60, 200)}

def load():
    out = {}
    for tag, label, matn, col in MATS:
        out[tag] = dict(sum=json.load(open(f"{tag}/thermal_summary.json")), aft=json.load(open(f"{tag}/after.json")),
                        st=json.load(open(f"{tag}/stats.json")) if os.path.exists(f"{tag}/stats.json") else None)
    return out

def scalebar(dr, lut, ticks, title, x=W - 58, y0=196, y1=440):
    dr.rectangle([x - 76, y0 - 36, x + 26, y1 + 14], fill=(10, 14, 20, 200))
    for yy in range(y0, y1):
        dr.line([x, yy, x + 14, yy], fill=tuple(int(v) for v in lut[int(255 * (y1 - yy) / (y1 - y0))]))
    dr.rectangle([x, y0, x + 14, y1], outline=(200, 208, 216))
    for fr, s_ in ticks:
        yy = y1 - fr * (y1 - y0)
        dr.line([x - 5, yy, x, yy], fill=(200, 208, 216))
        dr.text((x - 9 - dr.textlength(s_, font=font(12)), yy - 7), s_, font=font(12), fill=(214, 220, 226))
    dr.text((x + 14 - dr.textlength(title, font=font(12)), y0 - 24), title, font=font(12), fill=(214, 220, 226))

def reader(path):
    return subprocess.Popen(["ffmpeg", "-loglevel", "error", "-i", path, "-f", "rawvideo", "-pix_fmt", "rgb24", "-"], stdout=subprocess.PIPE)

def scene(name, n, title, sub, overlay, right=None):
    rd = [reader(f"{tag}/p_{name}.mp4") for tag, *_ in MATS]
    tmp = f"c_{name}.tmp.mp4"
    ff = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(FPS),
                           "-i", "-", "-c:v", "libx264", "-crf", "18", "-preset", "veryfast", "-pix_fmt", "yuv420p", tmp], stdin=subprocess.PIPE)
    for f in range(n):
        canvas = np.full((H, W, 3), (14, 20, 27), np.uint8)
        for i, r in enumerate(rd):
            buf = r.stdout.read(PW * H * 3)
            canvas[:, 1 + i * PW:1 + (i + 1) * PW] = np.frombuffer(buf, np.uint8).reshape(H, PW, 3)
        canvas[:, [PW, PW + 1, 2 * PW, 2 * PW + 1]] = (14, 20, 27)
        im = Image.fromarray(canvas); dr = ImageDraw.Draw(im, "RGBA")
        dr.rectangle([0, H - 84, W, H], fill=(10, 14, 20, 225))
        dr.text((36, H - 72), title, font=font(25, True), fill=(255, 255, 255))
        dr.text((36, H - 36), sub, font=font(16), fill=(200, 208, 216))
        if right:
            s_ = right(f); dr.text((W - 36 - dr.textlength(s_, font=font(16)), H - 68), s_, font=font(16), fill=(255, 150, 90))
        overlay(dr, f)
        ff.stdin.write(np.asarray(im).tobytes())
    ff.stdin.close()
    for r in rd: r.stdout.close(); r.wait()
    if ff.wait() == 0: os.replace(tmp, f"c_{name}.mp4")

def temp_bar(dr, f):
    scalebar(dr, LUT, [((Tk - 300) / 1600, f"{Tk - 273:.0f} °C") for Tk in (300, 473, 800, 1200, 1600, 1900)], "temperature")
def legend(dr, f):
    items = ((0, "no indication"), (1, "possible lack of fusion"), (2, "possible porosity"), (3, "both"))
    x = 36; dr.rectangle([24, H - 84 - 44, 24 + 700, H - 84 - 8], fill=(10, 14, 20, 200))
    for k, name in items:
        dr.rectangle([x, H - 84 - 35, x + 18, H - 84 - 17], fill=KCOL[k]); dr.text((x + 26, H - 84 - 36), name, font=font(15), fill=(230, 234, 238))
        x += 44 + dr.textlength(name, font=font(15))

def style(ax):
    ax.set_facecolor("#131c25"); ax.tick_params(colors="#aab6c2", labelsize=9)
    for s in ax.spines.values(): s.set_color("#3a4a5a")

def chart():
    D = load(); P = pickle.load(open("plan.pkl", "rb")); traj = P["traj"]
    from openwaam import get_material
    fig = plt.figure(figsize=(W / 100, H / 100), dpi=100, facecolor="#0e141b")
    fig.text(0.045, 0.925, "One impeller, three alloys: what the simulation says", color="white", fontsize=20, weight="bold")
    fig.text(0.045, 0.885, "Same toolpath and settings (157 A, 18 V, 3.6 m/min of wire, 6 mm/s, 200 °C interpass limit). Nothing here is compared with a real build.",
             color="#aab6c2", fontsize=10.5)
    names = [m[1] for m in MATS]; cols = [m[3] for m in MATS]; x = np.arange(3)
    def ax_(i, title):
        ax = fig.add_axes([0.06 + 0.325 * (i % 3), 0.50 - 0.42 * (i // 3), 0.26, 0.27]); style(ax)
        ax.set_title(title, color="white", fontsize=11, loc="left"); return ax
    arc = traj.duration / 3600
    ax = ax_(0, "Build time (h)")
    wt = [D[m[0]]["sum"]["total_interpass_wait"] / 3600 for m in MATS]
    ax.bar(x, [arc] * 3, color=cols, width=0.6); ax.bar(x, wt, bottom=[arc] * 3, color=cols, alpha=0.45, width=0.6, hatch="//", edgecolor="#0e141b")
    for i in range(3): ax.text(i, arc + wt[i] + 0.08, f"{hms((arc + wt[i]) * 3600)[:-3]}", color="white", ha="center", fontsize=9.5)
    ax.text(0.02, -0.2, "solid: following the path    hatched: waiting for 200 °C", color="#ff965a", fontsize=8.5, transform=ax.transAxes)
    ax.set_xticks(x, names); ax.set_ylim(0, (arc + max(wt)) * 1.18)
    ax = ax_(1, "Wait before each layer (s)")
    for m in MATS:
        w = D[m[0]]["sum"]["interpass_wait"]; ks = np.arange(36)
        ax.plot(ks + 1, [w.get(str(k), 0.0) for k in ks], color=m[3], lw=1.3, label=m[1])
    ax.set_xlabel("layer", color="#aab6c2", fontsize=9); ax.legend(fontsize=8.5, frameon=False, labelcolor="#d0d8e0")
    ax = ax_(2, "Hub core temperature once it is laid (°C)")
    for m in MATS:
        T = np.load(f"{m[0]}/thermal.npz"); n = [str(s) for s in T["probe_names"]].index("hub core")
        ax.plot(T["hist_t"] / 3600, T["probes"][n] - 273.15, color=m[3], lw=0.8, label=m[1])
    ax.set_ylim(0, 1500); ax.set_xlabel("each alloy's own clock (h)", color="#aab6c2", fontsize=9)
    ax = ax_(3, "Hottest pool in the model vs boiling point (°C)")
    pk = [D[m[0]]["sum"]["peak_temperature"] - 273.15 for m in MATS]; tb = [get_material(m[2]).T_boil - 273.15 for m in MATS]
    ax.bar(x, pk, color=cols, width=0.6)
    for i in range(3): ax.plot([i - 0.38, i + 0.38], [tb[i]] * 2, color="white", lw=1.6, ls="--")
    ax.text(0.02, -0.2, "dashed: boiling point. The part-scale pool overheats.", color="#ff965a", fontsize=8.5, transform=ax.transAxes)
    ax.set_xticks(x, names)
    ax = ax_(4, "Marked on the defect map (% of the part)")
    lo = [100 * D[m[0]]["aft"]["defect_map"]["lack_of_fusion"]["fraction"] for m in MATS]; po = [100 * D[m[0]]["aft"]["defect_map"]["porosity"]["fraction"] for m in MATS]
    ax.bar(x - 0.2, lo, 0.38, color="#f2681f", label="possible lack of fusion"); ax.bar(x + 0.2, po, 0.38, color="#2878f0", label="possible porosity")
    for i in range(3):
        ax.text(i - 0.2, lo[i] + 0.6, f"{lo[i]:.1f}", color="white", ha="center", fontsize=9); ax.text(i + 0.2, po[i] + 0.6, f"{po[i]:.0f}", color="white", ha="center", fontsize=9)
    ax.set_xticks(x, names); ax.legend(fontsize=8.5, frameon=False, labelcolor="#d0d8e0"); ax.set_ylim(0, max(po + lo) * 1.35 + 1)
    ax.text(0.02, -0.2, "uncalibrated screening: not defect fractions", color="#ff965a", fontsize=8.5, transform=ax.transAxes)
    ax = ax_(5, "Distortion estimate (mm)")
    um = [D[m[0]]["st"]["umax"] for m in MATS]; bow = [D[m[0]]["aft"]["distortion"]["substrate_bow"] * 1e3 for m in MATS]
    ax.bar(x - 0.2, um, 0.38, color=cols, label="largest in the part"); ax.bar(x + 0.2, bow, 0.38, color=cols, alpha=0.45, hatch="//", edgecolor="#0e141b")
    for i in range(3):
        ax.text(i - 0.2, um[i] + 0.08, f"{um[i]:.1f}", color="white", ha="center", fontsize=9); ax.text(i + 0.2, bow[i] + 0.08, f"{bow[i]:.1f}", color="white", ha="center", fontsize=9)
    ax.set_xticks(x, names); ax.set_ylim(0, max(um + bow) * 1.25)
    ax.text(0.02, -0.2, "solid: part    hatched: plate bow    order of magnitude only", color="#ff965a", fontsize=8.5, transform=ax.transAxes)
    fig.canvas.draw(); out = np.asarray(fig.canvas.buffer_rgba())[:, :, :3].copy(); plt.close(fig)
    Image.fromarray(out).save("three_alloys_summary.png")
    return out

def chart_scene(n=210):
    img = chart()
    Image.fromarray(img).save("c_chart.png")
    subprocess.check_call(["ffmpeg", "-y", "-loglevel", "error", "-framerate", "30", "-i", "c_chart.png", "-vf", f"format=yuv420p,loop=-1:1,trim=duration={n / FPS},fade=t=in:st=0:d=0.5",
                           "-c:v", "libx264", "-crf", "18", "-preset", "veryfast", "-pix_fmt", "yuv420p", "-r", "30", "c_chart.tmp.mp4"])
    os.replace("c_chart.tmp.mp4", "c_chart.mp4")

if __name__ == "__main__":
    a = sys.argv[1:]
    if a[0] == "prep":
        um = max(json.load(open(f"{m[0]}/stats.json"))["umax"] for m in MATS)
        json.dump(dict(umax=um, mag=0.012 / (um * 1e-3)), open("common.json", "w")); print(open("common.json").read())
    elif a[0] == "chart":
        chart_scene()
    else:
        C = json.load(open("common.json")); BS = np.load("bs.npy")
        S = {"build": (690, "One impeller, one toolpath, three alloys",
                       "157 A, 18 V, 3.6 m/min of wire, 6 mm/s. The torch is at the same point of the path in every column; each alloy keeps its own clock.",
                       temp_bar, lambda f: f"playback {BS[f]:.0f}x"),
             "cool": (90, "Finished: cooling on the plate", "Time on the path is the same; the builds differ by the waiting for 200 °C between layers.", temp_bar, None),
             "defects": (165, "Where lack of fusion and porosity are possible",
                         "Screening maps, cut open to the axis. Not calibrated: the porosity marks follow the model's overheated pool. Compare where, not how much.", legend, None),
             "distortion": (150, "Distortion after the clamps are released",
                            f"Inherent-strain estimates on one colour scale, drawn {C['mag']:.1f} times larger. Order of magnitude only; the settings were calibrated on steel.",
                            lambda dr, f: scalebar(dr, LUTU, [(fr, f"{fr * C['umax']:.1f} mm") for fr in (0, 0.25, 0.5, 0.75, 1.0)], "displacement"), None)}
        for name in (S if a[0] == "all" else a[1:]):
            n, title, sub, ov, right = S[name]; scene(name, n, title, sub, ov, right)
