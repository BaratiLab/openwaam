"""Compare selected predictions with the measured TC3 records and dimensions."""

import json

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from paths import CAMPAIGN, DATA, FIGURES

data = DATA / "posthoc"
observations = CAMPAIGN / "pioneer_thermal/data_v2"
results = pd.read_csv(data / "results.csv").set_index(["Case", "Metric"])
temps = pd.read_csv(data / "selected_temperature.csv.gz")
dwells = (0, 30, 60, 90, 120, 240)
ink, blue, red = "#1C2B3B", "#006998", "#BA441B"
mpl.rcParams.update(
    {
        "font.size": 9,
        "pdf.fonttype": 42,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.edgecolor": "#9AA9B4",
        "axes.labelcolor": ink,
        "text.color": ink,
        "xtick.color": ink,
        "ytick.color": ink,
        "xtick.labelsize": 8,
        "ytick.labelsize": 8,
        "axes.axisbelow": True,
        "grid.color": "#DFE6EA",
        "grid.linewidth": 0.5,
    }
)


def selected(case, metric):
    row = results.loc[(case, metric)]
    return float(row[str(int(row.Selected))])


def history(dwell):
    wall = f"M1_{dwell}"
    measured = pd.read_csv(observations / f"{wall}_tc_1Hz.csv")
    events = json.loads((observations / f"{wall}_events.json").read_text())["events"]
    start = events[0]["t_on"]
    end = events[-1]["t_off"] - start
    t = measured.t.to_numpy() - start
    y = measured.TC3_degC.to_numpy()
    pred = temps[temps.wall == wall]
    mask = (t >= 0) & (t <= end + 1200)
    t, y = t[mask], y[mask]
    z = np.interp(t, pred.t, pred.V_K) - 273.15
    error = np.nanmean(np.abs(y - z))
    if not np.isclose(selected(wall, "V record MAE K"), error, atol=0.0051, rtol=0):
        raise ValueError(f"{wall}: inconsistent TC3 MAE ({error:.4f} K)")
    return t / 60, y, z, error, end / 60


fig, axes = plt.subplots(3, 2, figsize=(7.15, 6.15), sharey=True)
fig.subplots_adjust(left=0.09, bottom=0.095, right=0.975, top=0.887, hspace=0.56, wspace=0.15)
errors = []
for ax, dwell, letter in zip(axes.flat, dwells, "abcdef"):
    t, y, z, error, end = history(dwell)
    errors.append(error)
    ax.axvspan(end, t[-1], color="#EFF2F4", lw=0)
    ax.plot(t, y, lw=1.1, color=blue, label="TC3 measurement")
    ax.plot(t, z, lw=0.94, color=red, label="Selected model (V)", linestyle=(0, (4, 1.5)))
    ax.set_xlim(0, t[-1])
    ax.set_ylim(0, 1.06 * max(ax.get_ylim()[1] / 1.06, np.nanmax(y), np.nanmax(z)))
    ax.locator_params(axis="x", nbins=6)
    ax.grid(axis="y")
    ax.set_title(f"({letter})  {dwell} s dwell", loc="left", weight="bold", fontsize=9, pad=6)
    ax.set_title(f"MAE {error:.2f} K", loc="right", fontsize=8.5, pad=6)
if round(np.mean(errors), 2) != selected("PIONEER", "mean V MAE K"):
    raise ValueError("Inconsistent mean wall MAE")
print(f"TC3 mean wall MAE {np.mean(errors):.2f} K")
fig.legend(*axes[0, 0].get_legend_handles_labels(), ncol=2, loc="upper center", frameon=False, handlelength=3)
fig.supylabel("Plate temperature (°C)", x=0.003, fontsize=10)
fig.supxlabel("Time since first arc strike (min)", y=0.014, fontsize=10)
fig.savefig(FIGURES / "selected_tc3.pdf", metadata={"CreationDate": None})
plt.close(fig)

fig, axes = plt.subplots(1, 3, figsize=(7.15, 2.72), gridspec_kw={"width_ratios": [1.44, 1, 1]})
fig.subplots_adjust(left=0.066, right=0.985, bottom=0.205, top=0.725, wspace=0.32)
for i, (ax, metric, title, tol) in enumerate(
    zip(
        axes,
        ("height mm", "width mm", "height mm"),
        ("(a)  Layer height (mm)", "(b)  Width (mm)", "(c)  Height (mm)"),
        (0.0, 0.5, 0.2),
    )
):
    cases = [f"M1_{d}" for d in dwells] if not i else ["Bead 1", "Bead 2", "Bead 3"]
    y = np.array([float(results.loc[(case, metric), "Reference"]) for case in cases])
    z = np.array([selected(case, metric) for case in cases])
    x = np.arange(len(y))
    ax.vlines(x, y, z, lw=1.4, color="#9CAEB8")
    if tol:
        ax.errorbar(x, y, yerr=tol, fmt="none", capsize=4, ecolor=blue, lw=1)
    ax.scatter(x, y, s=34, facecolor="white", edgecolor=blue, lw=1.4, zorder=3)
    ax.scatter(x, z, marker="x", s=30, color=red, lw=1.6, zorder=4)
    ax.set_xticks(x, dwells if not i else (1, 2, 3))
    ax.set_xlim(-0.55, len(x) - 0.45)
    ax.set_ylim(*[(1.20, 1.66), (4.2, 9.8), (0.95, 3.4)][i])
    ax.grid(axis="y")
    ax.set_title(title, loc="left", weight="bold", fontsize=9)
    ax.set_xlabel("Dwell (s)" if not i else "Bead")
    if not i:
        ax.annotate(
            "Anchor",
            (2, z[2]),
            xytext=(0, 17),
            textcoords="offset points",
            ha="center",
            arrowprops={"arrowstyle": "-", "color": ink},
            fontsize=7.5,
        )
fig.legend(
    handles=[
        Line2D(
            [],
            [],
            marker="o",
            markersize=6,
            markerfacecolor="white",
            mew=1.4,
            color=blue,
            ls="",
            label="Measured",
        ),
        Line2D([], [], marker="x", markersize=6, mew=1.6, color=red, ls="", label="Selected model"),
    ],
    loc="upper center",
    frameon=False,
    ncol=2,
)
fig.savefig(FIGURES / "selected_geometry.pdf", metadata={"CreationDate": None})
