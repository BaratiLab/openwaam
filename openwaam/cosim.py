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


# ===========================================================================
# Two-way coupling of the robot with the melt-pool (free-surface CFD) solver
# ===========================================================================
from dataclasses import dataclass, field  # noqa: E402
from typing import Optional  # noqa: E402


@dataclass
class CouplingConfig:
    """How the arm and the melt pool talk to each other.

    Robot -> process
        The torch position in the fluid solver is the tool-tip position of the
        simulated arm at that instant (tracking error, weave attenuation and
        structural vibration included). The torch height sets the
        contact-tip-to-work distance (CTWD).

    Process -> robot
        * The pool surface computed by the fluid solver, under the wire, closes
          the CTWD: CTWD = set-point + (tool-tip height - surface height).
        * Self-regulation of a constant-voltage arc: a longer stick-out heats
          the wire more and the current drops. By default the current comes
          from the wire-melting relation of the process (Process.equilibrium_current)
          at the extension CTWD - arc_length, scaled so that it equals the
          process current at the set-point. Setting dI_dctwd (A/m) replaces
          that by the straight line I = I0 + dI_dctwd (CTWD - set).
          Heat input, arc pressure and Lorentz force in the fluid solver follow.
        * Through-the-arc height control: the controller infers CTWD from the
          (filtered) current, as arc-voltage/current height sensing does, and
          moves the torch up or down to hold the set-point.
        * The reaction of the arc and of the metal transfer acts on the torch
          as an external force (it is small; it is there so that nobody has to
          take that on trust).
    """
    ctwd_set: float = 0.015            # m
    dI_dctwd: Optional[float] = None   # A/m. None: from wire melting (about -2 A/mm at 140 A and
    #                                    -4 A/mm at 200 A for 1.2 mm steel). Versions before 0.8 used -4000.
    arc_length: float = 0.003          # m; extension = CTWD - arc_length. The response is instantaneous.
    self_regulation: bool = True
    height_control: bool = True
    height_gain: float = 3.0           # 1/s
    height_rate_limit: float = 0.005   # m/s
    sensor_time_constant: float = 0.1  # s, low-pass on the current signal
    control_rate: float = 50.0         # Hz
    arc_reaction_force: bool = True
    robot_dynamics: str = "flexible"   # "flexible" | "ideal" | "none" (torch follows the command exactly)


class LiveRobot:
    """The arm stepped in real time alongside another solver."""

    def __init__(self, cell: BulletCell, traj, dynamics="flexible", drive=None):
        from .robot.bullet import FlexibleJointController
        self.cell, self.traj, self.dynamics = cell, traj, dynamics
        self.Rp = cell.part_frame[:3, :3]
        tt, Q = traj.t, traj.q
        self.Qd = np.gradient(Q, tt, axis=0)
        self.Qdd = np.clip(np.gradient(self.Qd, tt, axis=0), -50.0, 50.0)
        self.t = float(tt[0])
        self.dz = 0.0
        if dynamics == "flexible":
            self.ctl = FlexibleJointController(cell, drive)
            self.ctl.reset(Q[0])
            self.dt = self.ctl.dt
        elif dynamics == "ideal":
            self.ctl = None
            self.dt = cell.dt
            cell.p.setTimeStep(self.dt, **cell._c)
            cell.set_joints(Q[0])
        else:
            raise ValueError("dynamics must be 'flexible' or 'ideal'")
        self._k = 0
        self.peak_torque = np.zeros(cell.arm.n)

    def _ref(self, t):
        tr = self.traj
        t = min(max(t, tr.t[0]), tr.t[-1])
        f = lambda A: np.array([np.interp(t, tr.t, A[:, j]) for j in range(A.shape[1])])
        q, qd, qdd = f(tr.q), f(self.Qd), f(self.Qdd)
        if self.dz != 0.0:
            J = self.cell.arm.jacobian(q)
            q = q + np.linalg.pinv(J) @ np.r_[self.Rp @ np.array([0.0, 0.0, self.dz]), 0.0, 0.0, 0.0]
        return q, qd, qdd

    def set_external_force(self, f_world):
        if self.ctl is not None:
            self.ctl.external_force = None if f_world is None else (self.cell.tcp_link, np.asarray(f_world))

    def advance_to(self, t):
        cell, p = self.cell, self.cell.p
        while self.t + self.dt <= t + 1e-12:
            tn = self.t + self.dt
            if self.ctl is not None:
                if self._k % 4 == 0:
                    self.ctl.set_reference(*self._ref(tn))
                else:
                    self.ctl.q_ref = self._ref(tn)[0]
                self.ctl.step()
                np.maximum(self.peak_torque, np.abs(self.ctl.tau_motor), out=self.peak_torque)
            else:
                q, qd, _ = self._ref(tn)
                eff = np.where(cell.arm.effort > 0, cell.arm.effort, 1e4)
                p.setJointMotorControlArray(cell.robot, cell.joint_idx, p.POSITION_CONTROL,
                                            targetPositions=q.tolist(), targetVelocities=qd.tolist(),
                                            forces=eff.tolist(), positionGains=[0.3] * cell.arm.n,
                                            velocityGains=[1.0] * cell.arm.n, **cell._c)
                p.stepSimulation(**cell._c)
                np.maximum(self.peak_torque, np.abs(cell.joints()[1]), out=self.peak_torque)
            self.t = tn
            self._k += 1
        return cell.to_part(cell.tcp_world())


@dataclass
class CoSimResult:
    t: np.ndarray
    cmd: np.ndarray          # commanded tool tip, part coordinates
    tcp: np.ndarray          # executed tool tip
    surface: np.ndarray      # pool surface under the wire, above the plate
    ctwd: np.ndarray
    current: np.ndarray
    dz: np.ndarray           # height correction commanded by the controller
    pool_volume: np.ndarray
    summary: dict = field(default_factory=dict)


def arc_current(process, cpl, ctwd):
    """Arc current (A) at a contact-tip-to-work distance, before clipping."""
    I0 = process.current
    if cpl.dI_dctwd is not None:
        return I0 + cpl.dI_dctwd * (ctwd - cpl.ctwd_set)
    ext = max(ctwd - cpl.arc_length, 1e-4)
    return I0 * process.equilibrium_current(ext) / process.equilibrium_current(cpl.ctwd_set - cpl.arc_length)


def ctwd_from_current(process, cpl, current):
    """What a through-the-arc height sensor infers: the CTWD at which the arc law gives this current."""
    I0 = process.current
    if cpl.dI_dctwd is not None:
        return cpl.ctwd_set + (current - I0) / cpl.dI_dctwd
    I_eq = current / I0 * process.equilibrium_current(cpl.ctwd_set - cpl.arc_length)
    return process.extension_for_current(I_eq) + cpl.arc_length


class RobotMeltPoolCoSim:
    """One bead laid by the arm, with the fluid solver and the arm advancing
    together and exchanging data every fluid time step."""

    def __init__(self, material, process, mp_cfg=None, length=0.012, weave_amplitude=0.0,
                 weave_frequency=0.0, arm="abb_irb2600", part_frame=None, coupling=None, drive=None):
        from .meltpool import MeltPoolConfig, MeltPoolSim
        from .robot import BeadModel, plan_robot_motion, weave_trajectory
        from .robot.kinematics import translate
        self.cpl = cpl = coupling or CouplingConfig()
        cfg = mp_cfg or MeltPoolConfig()
        if weave_amplitude > 0 and cfg.symmetry_y:
            raise ValueError("a weaving torch needs the full bead: set symmetry_y=False and torch_y0=ly/2")
        self.sim = MeltPoolSim(material, process, cfg)
        self.proc = process
        self.z_ref = BeadModel.from_process(process).height     # expected bead top above the plate
        self.offset = np.array([cfg.torch_x0, cfg.torch_y0, cfg.substrate_thickness])
        self.planned = weave_trajectory([0, 0, self.z_ref], [length, 0, self.z_ref], process.travel_speed,
                                        weave_amplitude, weave_frequency)
        self.robot = self.cell = None
        if cpl.robot_dynamics != "none":
            frame = translate(1.0, 0.0, 0.35) if part_frame is None else part_frame
            self.cell = BulletCell(arm, part_frame=frame, plate_size=(0.12, 0.08, 0.012))
            self.planned = plan_robot_motion(self.planned, self.cell.arm, part_frame=frame)
            if not self.planned.info["all_reachable"]:
                raise ValueError("the bead is out of the arm's reach; move part_frame")
            self.robot = LiveRobot(self.cell, self.planned, cpl.robot_dynamics, drive)

    def run(self, t_end=None, frames=0, outdir=None, verbose=True, on_step=None) -> CoSimResult:
        """on_step(cosim, tool_tip, ctwd, current, dz) is called after every fluid step."""
        sim, cpl, tr = self.sim, self.cpl, self.planned
        t_end = tr.t[-1] if t_end is None else min(t_end, tr.t[-1])
        I0 = self.proc.current
        rec = {k: [] for k in ("t", "cmd", "tcp", "surface", "ctwd", "current", "dz", "pool")}
        dz = 0.0
        I_filt = I0
        next_ctl = 0.0
        next_log = 0.0
        frame_dt = t_end / frames if frames else None
        next_frame = frame_dt if frames else None
        frame_files = []
        nrec = 0
        while sim.t < t_end - 1e-12:
            dt = min(sim.stable_dt(), t_end - sim.t)
            t1 = sim.t + dt
            cmd = tr.position(t1) + np.array([0.0, 0.0, dz])
            # --- robot -> process: where the torch really is
            if self.robot is not None:
                self.robot.dz = dz
                tcp = self.robot.advance_to(t1)
            else:
                tcp = cmd
            xd, yd = tcp[0] + self.offset[0], tcp[1] + self.offset[1]
            sim.torch_override = (xd, yd)
            sim.arc_override = True
            # --- process -> robot: pool surface under the wire closes the CTWD
            surf = sim.surface_height(xd, yd) - self.offset[2]
            ctwd = cpl.ctwd_set + (tcp[2] - surf)
            current = I0
            if cpl.self_regulation:
                current = float(np.clip(arc_current(self.proc, cpl, ctwd), 0.5 * I0, 1.5 * I0))
            sim.set_arc(current)
            if self.robot is not None and cpl.arc_reaction_force:
                self.robot.set_external_force([0.0, 0.0, sim.arc_force])
            a = dt / (cpl.sensor_time_constant + dt)
            I_filt += a * (current - I_filt)
            if cpl.height_control and sim.t >= next_ctl:
                ctwd_meas = ctwd_from_current(self.proc, cpl, I_filt) if cpl.self_regulation else ctwd
                rate = float(np.clip(-cpl.height_gain * (ctwd_meas - cpl.ctwd_set),
                                     -cpl.height_rate_limit, cpl.height_rate_limit))
                dz += rate / cpl.control_rate
                next_ctl += 1.0 / cpl.control_rate
            sim.step(dt)
            if on_step is not None:
                on_step(self, np.array(tcp), ctwd, current, dz)
            if nrec % 5 == 0:
                rec["t"].append(sim.t); rec["cmd"].append(cmd); rec["tcp"].append(np.array(tcp))
                rec["surface"].append(surf); rec["ctwd"].append(ctwd); rec["current"].append(current)
                rec["dz"].append(dz); rec["pool"].append(float(sim.liquid_mask().sum() * sim.cfg.h ** 3))
            nrec += 1
            if verbose and sim.t >= next_log:
                print(f"t={sim.t*1e3:7.1f} ms  CTWD={ctwd*1e3:5.2f} mm  I={current:5.1f} A  dz={dz*1e3:+5.2f} mm  "
                      f"tip error={np.linalg.norm(np.array(tcp) - cmd)*1e3:6.3f} mm  Tmax={sim.diagnostics()['Tmax']:.0f} K",
                      flush=True)
                next_log += 0.1
            if frames and outdir is not None and sim.t >= next_frame:
                from .viz import plot_meltpool
                frame_files.append(plot_meltpool(sim, Path(outdir) / f"cosim_{len(frame_files)+1:02d}.png"))
                next_frame += frame_dt
        res = CoSimResult(**{k: np.array(v) for k, v in rec.items() if k != "pool"},
                          pool_volume=np.array(rec["pool"]))
        res.summary = self._summarise(res)
        self._frame_files = frame_files
        return res

    def _summarise(self, r: CoSimResult):
        tr = self.planned
        amp = tr.info.get("weave_amplitude", 0.0)
        s = dict(robot_dynamics=self.cpl.robot_dynamics, self_regulation=self.cpl.self_regulation,
                 height_control=self.cpl.height_control, duration=float(r.t[-1]),
                 bead=self.sim.bead_metrics(), volume_fed=self.sim.volume_fed,
                 volume_recycled=self.sim.volume_recycled,
                 ctwd_mean=float(r.ctwd.mean()), ctwd_min=float(r.ctwd.min()), ctwd_max=float(r.ctwd.max()),
                 current_mean=float(r.current.mean()), current_min=float(r.current.min()),
                 current_max=float(r.current.max()),
                 height_correction_final=float(r.dz[-1]), height_correction_range=float(np.ptp(r.dz)),
                 tip_error_max=float(np.linalg.norm(r.tcp - r.cmd, axis=1).max()),
                 tip_error_rms=float(np.sqrt((np.linalg.norm(r.tcp - r.cmd, axis=1) ** 2).mean())),
                 arc_reaction_force=float(self.sim.arc_force))
        if amp > 0:
            mid = (r.t > 0.4) & (r.t < r.t[-1] - 0.3)
            if mid.sum() > 10:
                s["weave_commanded_amplitude"] = float(np.sqrt(2) * r.cmd[mid, 1].std())
                s["weave_executed_amplitude"] = float(np.sqrt(2) * r.tcp[mid, 1].std())
                s["weave_amplitude_ratio"] = s["weave_executed_amplitude"] / max(s["weave_commanded_amplitude"], 1e-12)
                f = tr.info["weave_frequency"]
                c = np.exp(-2j * np.pi * f * r.t[mid])
                ph = np.angle((r.tcp[mid, 1] * c).sum()) - np.angle((r.cmd[mid, 1] * c).sum())
                s["weave_phase_lag_deg"] = float(-np.degrees((ph + np.pi) % (2 * np.pi) - np.pi))
        if self.robot is not None:
            eff = np.where(self.cell.arm.effort > 0, self.cell.arm.effort, 1e4)
            s["peak_torque_fraction"] = float((self.robot.peak_torque / eff).max())
        return s

    def save(self, res: CoSimResult, outdir):
        """Write figures, the melt-pool animation, a VTK file and the summary."""
        import json
        from PIL import Image
        from . import viz
        outdir = Path(outdir)
        outdir.mkdir(parents=True, exist_ok=True)
        viz.plot_meltpool(self.sim, outdir / "cosim_meltpool.png")
        viz.plot_cosim(res, self, outdir / "cosim_signals.png")
        files = getattr(self, "_frame_files", [])
        if len(files) > 2:
            imgs = [Image.open(f).convert("P", palette=Image.Palette.ADAPTIVE) for f in files]
            imgs[0].save(outdir / "cosim_meltpool.gif", save_all=True, append_images=imgs[1:], duration=200, loop=0)
        if self.cell is not None:
            Image.fromarray(self.cell.render_pair()).save(outdir / "cosim_cell.png")
        self.sim.to_vtk(outdir / "cosim_meltpool.vtk")
        np.savetxt(outdir / "cosim_signals.csv",
                   np.c_[res.t, res.cmd, res.tcp, res.surface, res.ctwd, res.current, res.dz],
                   delimiter=",", comments="",
                   header="t_s,cmd_x,cmd_y,cmd_z,tip_x,tip_y,tip_z,surface_m,ctwd_m,current_A,dz_m")
        (outdir / "cosim_summary.json").write_text(json.dumps(res.summary, indent=2))
        return outdir

    def close(self):
        if self.cell is not None:
            self.cell.close()
