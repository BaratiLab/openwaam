"""Matplotlib figures for every model. All functions save a PNG and return its path."""
from __future__ import annotations

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


# ------------------------------------------------------------------ melt pool
def plot_meltpool(sim, path, x_section=None, title=None):
    """Symmetry-plane slice, cross-section and top view of a MeltPoolSim."""
    cfg, mat, h = sim.cfg, sim.mat, sim.cfg.h
    a = sim.interior(sim.alpha)
    T = sim.interior(sim.T)
    vel = sim.cell_velocity()
    xt, _ = sim.torch_position()
    x = (np.arange(sim.nx) + 0.5) * h * 1e3
    z = (np.arange(sim.nz) + 0.5) * h * 1e3
    vmax = min(mat.T_boil, mat.T_liquidus + 900)
    liquid = (a > 0.5) & (T > mat.T_solidus)
    two_d = cfg.two_d
    fig = plt.figure(figsize=(13, 4.2 if two_d else 8.5), constrained_layout=True)
    gs = fig.add_gridspec(1 if two_d else 2, 3)
    ax = fig.add_subplot(gs[0, :])

    def panel(ax, aa, TT, uu, ww, mask, xs, zs, skip):
        ext = [xs[0] - 0.5 * h * 1e3, xs[-1] + 0.5 * h * 1e3, zs[0] - 0.5 * h * 1e3, zs[-1] + 0.5 * h * 1e3]
        im = ax.imshow(np.where(aa > 0.5, TT, np.nan).T, origin="lower", extent=ext,
                       cmap="inferno", vmin=cfg.T_ambient, vmax=vmax, aspect="equal")
        ax.contour(xs, zs, aa.T, levels=[0.5], colors="deepskyblue", linewidths=1.0)
        if mask.any():
            ax.contour(xs, zs, np.where(aa > 0.5, TT, 0).T, levels=[mat.T_solidus],
                       colors="white", linewidths=1.0)
            U = np.where(mask, uu, np.nan).T
            W = np.where(mask, ww, np.nan).T
            ax.quiver(xs[::skip], zs[::skip], U[::skip, ::skip], W[::skip, ::skip],
                      color="lime", scale=6, width=0.002)
        ax.set_facecolor("#dfe6ee")
        return im

    # lengthwise section: the symmetry plane, or the plane through the bead centre
    j0 = 0 if (two_d or cfg.symmetry_y) else min(max(int(cfg.torch_y0 / h), 0), sim.ny - 1)
    im = panel(ax, a[:, j0, :], T[:, j0, :], vel[:, j0, :, 0], vel[:, j0, :, 2],
               liquid[:, j0, :], x, z, max(1, sim.nx // 60))
    ax.axvline(xt * 1e3, color="k", ls=":", lw=0.8)
    ax.set_xlabel("x, travel direction (mm)")
    ax.set_ylabel("z (mm)")
    ax.set_title(title or f"t = {sim.t:.3f} s   (blue: free surface, white: solidus, arrows: liquid velocity)")
    fig.colorbar(im, ax=ax, label="T (K)", shrink=0.9)

    if not two_d:
        if x_section is None:
            x_section = max(xt - 2e-3, cfg.torch_x0)
        i = min(max(int(x_section / h), 0), sim.nx - 1)
        y = (np.arange(sim.ny) + 0.5) * h * 1e3
        sym = cfg.symmetry_y
        if not sym:
            y = y - cfg.torch_y0 * 1e3
        mir = (lambda q, s=1: np.concatenate([s * q[::-1], q], axis=0)) if sym else (lambda q, s=1: q)
        yy = np.concatenate([-y[::-1], y]) if sym else y
        ax2 = fig.add_subplot(gs[1, 0])
        panel(ax2, mir(a[i]), mir(T[i]), mir(vel[i, :, :, 1], -1), mir(vel[i, :, :, 2]),
              mir(liquid[i]), yy, z, max(1, len(yy) // 30))
        ax2.set_title(f"cross-section at x = {x[i]:.1f} mm")
        ax2.set_xlabel("y (mm)")
        ax2.set_ylabel("z (mm)")
        ax3 = fig.add_subplot(gs[1, 1:])
        height = a.sum(axis=2) * h * 1e3 - cfg.substrate_thickness * 1e3
        pool = liquid.any(axis=2).astype(float)
        hh = np.concatenate([height[:, ::-1], height], axis=1) if sym else height
        pp = np.concatenate([pool[:, ::-1], pool], axis=1) if sym else pool
        ext = [0, cfg.lx * 1e3, yy[0] - 0.5 * h * 1e3, yy[-1] + 0.5 * h * 1e3]
        im3 = ax3.imshow(hh.T, origin="lower", extent=ext, cmap="viridis", aspect="equal")
        if pp.any():
            ax3.contour(x, yy, pp.T, levels=[0.5], colors="red", linewidths=1.2)
        ax3.plot([xt * 1e3], [(sim.torch_position()[1] - (0.0 if sym else cfg.torch_y0)) * 1e3], "w+", ms=10)
        ax3.set_title("deposit height above plate (mm); red: melt-pool outline")
        ax3.set_xlabel("x (mm)")
        ax3.set_ylabel("y (mm)")
        fig.colorbar(im3, ax=ax3, shrink=0.8)
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path


# ---------------------------------------------------------------------- robot
def plot_robot_plan(traj, arm, path, part_frame=None, n_poses=4, title=None):
    """3-D view of the toolpath with the arm at a few poses, joint angles and
    TCP speed against time."""
    Tp = np.eye(4) if part_frame is None else np.asarray(part_frame)
    pw = traj.pos @ Tp[:3, :3].T + Tp[:3, 3]
    fig = plt.figure(figsize=(14, 6.5), constrained_layout=True)
    gs = fig.add_gridspec(2, 2, width_ratios=[1.25, 1])
    ax = fig.add_subplot(gs[:, 0], projection="3d")
    arc = traj.arc[:-1]
    nl = max(int(traj.layer.max()), 1)
    cmap = plt.get_cmap("viridis")
    for i in range(len(pw) - 1):
        if arc[i]:
            ax.plot(*pw[i:i + 2].T, color=cmap(traj.layer[i] / nl), lw=1.6)
    off = ~arc
    seg = np.where(off)[0]
    for i in seg[:: max(1, len(seg) // 400)]:
        ax.plot(*pw[i:i + 2].T, color="0.6", lw=0.5, ls=":")
    if traj.q is not None:
        idx = np.linspace(0, len(traj.t) - 1, n_poses).astype(int)
        for n, i in enumerate(idx):
            P = arm.joint_positions(traj.q[i])
            ax.plot(*P.T, "-o", color=plt.get_cmap("autumn")(n / max(n_poses - 1, 1)), lw=2.2, ms=3.5,
                    alpha=0.85)
        base = arm.base[:3, 3]
        ax.scatter(*base, color="k", s=40)
        allp = np.vstack([pw, base[None], arm.joint_positions(traj.q[idx[0]])])
    else:
        allp = pw
    c = 0.5 * (allp.min(0) + allp.max(0))
    r = 0.55 * (allp.max(0) - allp.min(0)).max()
    ax.set_xlim(c[0] - r, c[0] + r)
    ax.set_ylim(c[1] - r, c[1] + r)
    ax.set_zlim(max(c[2] - r, allp[:, 2].min() - 0.02), max(c[2] - r, allp[:, 2].min() - 0.02) + 2 * r)
    ax.set_xlabel("x (m)")
    ax.set_ylabel("y (m)")
    ax.set_zlabel("z (m)")
    ax.set_title(title or "toolpath (colour = layer) and arm poses")
    ax.view_init(elev=22, azim=-60)

    ax2 = fig.add_subplot(gs[0, 1])
    if traj.q is not None:
        for j in range(traj.q.shape[1]):
            ax2.plot(traj.t, np.degrees(traj.q[:, j]), label=f"q{j + 1}")
        ax2.legend(ncol=3, fontsize=8)
        ax2.set_ylabel("joint angle (deg)")
    ax2.set_xlabel("t (s)")
    ax2.grid(alpha=0.3)
    ax3 = fig.add_subplot(gs[1, 1])
    v = traj.speed() * 1e3
    tm = 0.5 * (traj.t[:-1] + traj.t[1:])
    ax3.plot(tm, np.where(arc, v, np.nan), color="C3", label="arc on")
    ax3.plot(tm, np.where(arc, np.nan, v), color="0.6", lw=0.8, label="arc off")
    ax3.set_yscale("symlog", linthresh=20)
    ax3.set_xlabel("t (s)")
    ax3.set_ylabel("TCP speed (mm/s)")
    ax3.legend(fontsize=8)
    ax3.grid(alpha=0.3)
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path


# -------------------------------------------------------------------- thermal
def plot_thermal_field(model, path, title=None):
    """Mid-plane sections of temperature and peak temperature, plus a top view."""
    act = model.active.astype(bool)
    T = np.where(act, model.T, np.nan)
    Tp = np.where(act, model.Tpeak, np.nan)
    x, y, z = (model.centres(a) * 1e3 for a in range(3))
    part = act.copy()
    part[:, :, : model.nsub] = False
    if part.any():
        jj = np.nonzero(part.any(axis=(0, 2)))[0]
        j = int(jj[len(jj) // 2])
    else:
        j = model.ny // 2
    fig, axs = plt.subplots(3, 1, figsize=(12, 9.5), constrained_layout=True)
    ext = [x[0], x[-1], z[0], z[-1]]
    im = axs[0].imshow(T[:, j, :].T, origin="lower", extent=ext, cmap="inferno", aspect="equal")
    axs[0].set_title(title or f"temperature at t = {model.t:.1f} s, section y = {y[j]:.1f} mm")
    fig.colorbar(im, ax=axs[0], label="T (K)", shrink=0.9)
    im = axs[1].imshow(Tp[:, j, :].T, origin="lower", extent=ext, cmap="inferno", aspect="equal")
    axs[1].contour(x, z, np.nan_to_num(Tp[:, j, :]).T, levels=[model.mat.T_liquidus], colors="cyan", linewidths=0.8)
    axs[1].set_title("peak temperature over the build (cyan: liquidus, i.e. the fused region)")
    fig.colorbar(im, ax=axs[1], label="T (K)", shrink=0.9)
    for a in axs[:2]:
        a.set_xlabel("x (mm)")
        a.set_ylabel("z (mm)")
        a.set_facecolor("#dfe6ee")
    top = np.full(act.shape[:2], np.nan)
    for k in range(act.shape[2]):
        top = np.where(act[:, :, k], model.T[:, :, k], top)
    im = axs[2].imshow(top.T, origin="lower", extent=[x[0], x[-1], y[0], y[-1]], cmap="inferno", aspect="equal")
    axs[2].set_title("temperature of the top surface")
    axs[2].set_xlabel("x (mm)")
    axs[2].set_ylabel("y (mm)")
    fig.colorbar(im, ax=axs[2], label="T (K)", shrink=0.9)
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path


def plot_thermal_history(model, path):
    h = model.history
    t = np.array(h["t"])
    fig, axs = plt.subplots(2, 2, figsize=(13, 7.5), constrained_layout=True)
    ax = axs[0, 0]
    ax.plot(t, h["Tmax"], color="C3", lw=0.8, label="maximum")
    for n, v in model.probe_T.items():
        ax.plot(t[: len(v)], v, label=n)
    ax.axhline(model.mat.T_liquidus, color="k", ls=":", lw=0.7)
    ax.set_xlabel("t (s)")
    ax.set_ylabel("T (K)")
    ax.set_title("temperature histories")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    ax = axs[0, 1]
    for k, lab in (("pool_length", "length"), ("pool_width", "width"), ("pool_depth", "depth")):
        ax.plot(t, np.array(h[k]) * 1e3, lw=0.8, label=lab)
    ax.set_xlabel("t (s)")
    ax.set_ylabel("mm")
    ax.set_title("melt-pool size (region above liquidus)")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    ax = axs[1, 0]
    if model.interpass:
        ks = sorted(model.interpass)
        ax.bar([k + 1 for k in ks], [model.interpass[k] for k in ks], color="C1")
    ax.set_xlabel("layer")
    ax.set_ylabel("T (K)")
    ax.set_title("interpass temperature at the arc start point")
    ax.grid(alpha=0.3)
    ax = axs[1, 1]
    part = model.active.astype(bool)
    part[:, :, : model.nsub] = False
    tc = model.t_cool[part]
    tc = tc[tc > 0]
    if tc.size:
        ax.hist(tc, bins=40, color="C0")
    hi, lo = model.cfg.cooling_window
    ax.set_xlabel(f"cooling time {hi - 273.15:.0f} -> {lo - 273.15:.0f} C (s)")
    ax.set_ylabel("voxels")
    ax.set_title("cooling time of the deposited metal (last pass through the window)")
    ax.grid(alpha=0.3)
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path


# ----------------------------------------------------------------- distortion
def plot_distortion(res, path, scale=None):
    """Deformed mid-plane section (displacements magnified) coloured by
    von Mises stress, and the vertical displacement of the plate underside."""
    ex, ey, ez = res.shape
    act = res.active
    jj = np.nonzero(act[:, :, -1].any(axis=0))[0] if act[:, :, -1].any() else np.arange(ey)
    j = int(jj[len(jj) // 2])
    X = res.origin[0] + np.arange(ex + 1) * res.d[0]
    Z = res.origin[2] + np.arange(ez + 1) * res.d[2]
    U = res.u[:, j, :, :]
    umax = np.abs(res.u).max()
    if scale is None:
        scale = 0.08 * (X[-1] - X[0]) / max(umax, 1e-12)
    XX, ZZ = np.meshgrid(X, Z, indexing="ij")
    xd = (XX + scale * U[..., 0]) * 1e3
    zd = (ZZ + scale * U[..., 2]) * 1e3
    vm = np.ma.masked_where(~act[:, j, :], res.von_mises(res.stress)[:, j, :] / 1e6)
    fig, axs = plt.subplots(2, 1, figsize=(12, 8), constrained_layout=True)
    pc = axs[0].pcolormesh(xd, zd, vm, cmap="turbo", shading="flat", edgecolors="k", linewidth=0.1)
    axs[0].set_aspect("equal")
    axs[0].set_title(f"released part, displacement x{scale:.0f}; colour: von Mises stress (MPa)")
    axs[0].set_xlabel("x (mm)")
    axs[0].set_ylabel("z (mm)")
    fig.colorbar(pc, ax=axs[0], shrink=0.9)
    Y = res.origin[1] + np.arange(ey + 1) * res.d[1]
    w = res.u[:, :, 0, 2] * 1e3
    im = axs[1].imshow(w.T, origin="lower", extent=[X[0] * 1e3, X[-1] * 1e3, Y[0] * 1e3, Y[-1] * 1e3],
                       cmap="coolwarm", aspect="equal")
    axs[1].set_title("vertical displacement of the plate underside after release (mm)")
    axs[1].set_xlabel("x (mm)")
    axs[1].set_ylabel("y (mm)")
    fig.colorbar(im, ax=axs[1], shrink=0.9)
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path


# ---------------------------------------------------------- robot <-> melt pool
def plot_cosim(res, cosim, path):
    """Signals exchanged between the arm and the fluid solver during a
    co-simulated bead."""
    t = res.t
    sim = cosim.sim
    h = sim.cfg.h
    fig, axs = plt.subplots(2, 2, figsize=(13.5, 8), constrained_layout=True)
    ax = axs[0, 0]
    a = sim.interior(sim.alpha)
    height = (a.sum(axis=2) * h - sim.cfg.substrate_thickness) * 1e3
    if sim.cfg.symmetry_y and not sim.cfg.two_d:
        height = np.concatenate([height[:, ::-1], height], axis=1)
        y0, y1 = -sim.cfg.ly, sim.cfg.ly
    else:
        y0, y1 = -sim.cfg.torch_y0, sim.cfg.ly - sim.cfg.torch_y0
    x0 = -sim.cfg.torch_x0
    im = ax.imshow(height.T, origin="lower", cmap="viridis", aspect="equal",
                   extent=[x0 * 1e3, (x0 + sim.cfg.lx) * 1e3, y0 * 1e3, y1 * 1e3])
    ax.plot(res.cmd[:, 0] * 1e3, res.cmd[:, 1] * 1e3, color="white", lw=0.9, label="commanded")
    ax.plot(res.tcp[:, 0] * 1e3, res.tcp[:, 1] * 1e3, color="red", lw=0.9, label="executed by the arm")
    ax.set_xlabel("x along the bead (mm)")
    ax.set_ylabel("y (mm)")
    ax.set_title("torch path over the deposit (colour: height above plate, mm)")
    ax.legend(fontsize=8, loc="upper left")
    fig.colorbar(im, ax=ax, shrink=0.75)

    ax = axs[0, 1]
    ax.plot(t, res.ctwd * 1e3, color="C0", label="CTWD")
    ax.axhline(cosim.cpl.ctwd_set * 1e3, color="C0", ls=":", lw=0.8)
    ax.set_ylabel("contact-tip-to-work distance (mm)", color="C0")
    ax.set_xlabel("t (s)")
    ax2 = ax.twinx()
    ax2.plot(t, res.current, color="C3", lw=0.9)
    ax2.set_ylabel("arc current (A)", color="C3")
    ax.set_title("process to robot: pool surface sets CTWD, CTWD sets the current")
    ax.grid(alpha=0.3)

    ax = axs[1, 0]
    ax.plot(t, res.surface * 1e3, color="C2", label="pool surface under the wire (fluid solver)")
    ax.plot(t, res.tcp[:, 2] * 1e3, color="k", lw=0.9, label="tool tip (arm)")
    ax.plot(t, (cosim.z_ref + res.dz) * 1e3, color="C1", ls="--", lw=0.9, label="tool tip commanded by height control")
    ax.set_xlabel("t (s)")
    ax.set_ylabel("height above plate (mm)")
    ax.set_title("height control: the arm follows the surface the fluid solver computes")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)

    ax = axs[1, 1]
    err = (res.tcp - res.cmd) * 1e3
    for k, lab in enumerate(("along the bead", "across", "vertical")):
        ax.plot(t, err[:, k], lw=0.8, label=lab)
    ax.set_xlabel("t (s)")
    ax.set_ylabel("tool tip minus command (mm)")
    ax.set_title("robot to process: tracking error of the arm")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path
