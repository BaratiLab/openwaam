import json, numpy as np
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from openwaam.defects import assess, criteria_for, INDICATORS
fig, axs = plt.subplots(1, 3, figsize=(15, 4.2), gridspec_kw=dict(width_ratios=[1.25, 1, 1]))
ax = axs[0]
for tag, name, c in (("tune_in718", "IN718", "#3b6fb6"), ("tune_ti64", "Ti-6Al-4V", "#d9622b")):
    d = json.load(open(f"{tag}.json"))
    for r in d["log"]:
        s, i = r["settings"], r["info"]
        best = s == d["best"]
        ax.scatter(i["build_h"], 100 * r["objective"], s=110 if best else 45, color=c, edgecolor="k" if best else "none",
                   label=name if r is d["log"][0] else None, zorder=3)
        ax.annotate(f"hub {s['hub_power']:.2g}, blade {s['blade_power']:.2g}, {s['interpass']-273.15:.0f} °C", (i["build_h"], 100 * r["objective"]),
                    fontsize=6.5, xytext=(4, 4), textcoords="offset points")
ax.set_xlabel("build time (h)"); ax.set_ylabel("defect score (% of part flagged, summed)"); ax.legend()
ax.set_title("Every setting tried (4 mm grid); outlined = chosen", loc="left", fontsize=10); ax.grid(alpha=0.3)
for ax, (name, tb, tt) in zip(axs[1:], (("IN718", "in718_base", "in718_tuned"), ("Ti-6Al-4V", "ti64_base", "ti64_tuned"))):
    R = []
    for tag in (tb, tt):
        f = np.load(f"{tag}_fields.npz"); R.append(assess({k: f[k] for k in f.files}, criteria_for(name)))
    w = 0.38
    ax.bar(np.arange(5) - w / 2, [100 * R[0].fraction[k] for k in INDICATORS], w, label="starting settings", color="#8a94a0")
    ax.bar(np.arange(5) + w / 2, [100 * R[1].fraction[k] for k in INDICATORS], w, label="tuned", color="#e2622b")
    ax.set_xticks(range(5)); ax.set_xticklabels([k.replace("_", "\n") for k in INDICATORS], fontsize=8)
    s = json.load(open(f"{tt}.json"))["settings"]
    ax.set_title(f"{name}, checked on the 3 mm grid\ntuned: hub power x{s['hub_power']:.2g}, blade power x{s['blade_power']:.2g}", loc="left", fontsize=10)
    ax.set_ylabel("% of the part flagged"); ax.legend(fontsize=8)
    print(name, "base", round(R[0].score, 4), {k: round(v, 4) for k, v in R[0].fraction.items()}, "tuned", round(R[1].score, 4), {k: round(v, 4) for k, v in R[1].fraction.items()})
fig.tight_layout(); fig.savefig("tuning.png", dpi=130)
