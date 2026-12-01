"""Robot dynamics (PyBullet) coupled to the part-scale thermal solver.

The coupling is one-way, which is the physics of an arc process: the torch
never touches the part, so the part does not push back on the robot.

    planned joint trajectory
        -> PyBullet executes it (inertia, gravity, torque and speed limits)
        -> the motion the arm actually made
        -> thermal solver: torch position, arc state, element birth
        -> temperature field, painted back onto the deposit in the PyBullet scene

The deposit is also collision geometry in the scene, added bead by bead as the
torch lays it, so the arm is checked against the part as it grows.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from .robot.bullet import BulletCell


def frame_times(traj, n_frames, cooling=0.0):
    """Times spread evenly over the arc-on part of a trajectory (dwells are
    skipped), plus two during the final cooling if there is any."""
    dt = np.diff(traj.t) * traj.arc[:-1]
    cum = np.r_[0.0, np.cumsum(dt)]
    if cum[-1] <= 0:
        return list(np.linspace(traj.t[0], traj.t[-1], n_frames))
    targets = np.linspace(0.02, 0.995, n_frames) * cum[-1]
    times = [float(np.interp(a, cum, traj.t)) for a in targets]
    if cooling > 0:
        times += [traj.t[-1] + 0.3 * cooling, traj.t[-1] + 0.95 * cooling]
    return times


class CellRecorder:
    """Renders the PyBullet scene at given times of an executed trajectory,
    with the deposit coloured by a thermal model when one is passed."""

    def __init__(self, cell: BulletCell, traj, T_range=(300.0, 1800.0)):
        self.cell, self.traj, self.T_range = cell, traj, T_range
        self.frames = []
        cell.clear_deposit()

    def capture(self, t, thermal=None, label=None):
        from PIL import Image, ImageDraw
        cell, tr = self.cell, self.traj
        tt = float(np.clip(t, tr.t[0], tr.t[-1]))
        q = np.array([np.interp(tt, tr.t, tr.q[:, j]) for j in range(tr.q.shape[1])])
        cell.set_joints(q)
        cell.deposit_until(tt)
        if thermal is not None:
            vals = []
            for ch in cell.chunks:
                idx = thermal._index(ch.centre)
                vals.append(float(thermal.T[idx]) if (ch.body >= 0 and thermal.active[idx]) else np.nan)
            cell.colour_deposit(vals, *self.T_range)
        img = Image.fromarray(cell.render_pair())
        d = ImageDraw.Draw(img)
        txt = label or f"t = {t:7.1f} s   layer {int(tr.layer_at(tt)) + 1}   arc {'ON' if bool(tr.arc_on(tt)) and t <= tr.t[-1] else 'off'}"
        if thermal is not None:
            act = thermal.active.astype(bool)
            txt += f"   T max {np.where(act, thermal.T, 0).max():5.0f} K   (deposit colour: {self.T_range[0]:.0f}-{self.T_range[1]:.0f} K)"
        d.rectangle([0, 0, img.width, 20], fill=(20, 22, 26))
        d.text((8, 4), txt, fill=(240, 240, 240))
        self.frames.append(img)
        return img

    def save(self, outdir, stem="robot_cell", duration_ms=160):
        outdir = Path(outdir)
        if not self.frames:
            return None
        self.frames[-1].save(outdir / f"{stem}.png")
        self.frames[0].save(outdir / f"{stem}.gif", save_all=True, append_images=self.frames[1:],
                            duration=duration_ms, loop=0)
        return outdir / f"{stem}.gif"


def run_cosimulation(material, process, toolpath, bead_width, arm="abb_irb2600", part_frame=None,
                     thermal_cfg=None, outdir="out/cosim", n_frames=40, ds=2e-3, verbose=True):
    """Plan, execute in PyBullet, run the thermal model on the executed
    motion, and record the scene. Returns a dict with the trajectory, the
    execution statistics and the thermal model."""
    from .partscale import ThermalConfig, ThermalModel
    from .robot import plan_robot_motion, plan_tcp_trajectory
    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    cell = BulletCell(arm, part_frame=part_frame)
    try:
        planned = plan_robot_motion(plan_tcp_trajectory(toolpath, ds=ds), cell.arm, part_frame=cell.part_frame)
        executed, stats = cell.execute(planned, bead_width, toolpath.layer_height)
        if verbose:
            print(f"[pybullet] tracking error while welding {stats.max_tcp_error_arc_on*1e3:.3f} mm, "
                  f"peak torque {100*stats.peak_torque_fraction:.0f}% of limit, "
                  f"{len(stats.collisions)} collision(s)")
        cfg = thermal_cfg or ThermalConfig()
        thermal = ThermalModel(material, process, executed, bead_width, toolpath.layer_height, cfg)
        rec = CellRecorder(cell, executed)
        thermal.run(verbose=verbose, snapshot_times=frame_times(executed, n_frames, cfg.final_cooling),
                    snapshot_cb=lambda m, ts: rec.capture(ts, m))
        rec.save(outdir)
    finally:
        cell.close()
    return dict(planned=planned, executed=executed, stats=stats, thermal=thermal)
