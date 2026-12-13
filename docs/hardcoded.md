# Values written inside function bodies

`docs/knobs.md` lists every default, dataclass field and module constant; all of those can be changed with
`tools/override_defaults.py`. This page lists the numbers and choices that are written as literals inside function
bodies, which no address reaches. Audit of openwaam 0.14.0 (commit 58812bd). Line numbers are of that version.

Column "how" says what to do:

- **knob `name`**: a named knob of `override_defaults.py` replaces the code that holds the literal (default = the literal, so nothing changes until it is set);
- **field `X.y`** or **arg**: an existing setting already overrides it;
- **replace**: only a replacement of the function (in a script) or an edit of the package changes it;
- **numba**: inside a compiled kernel; frozen at compile time and cached on disk. Change the source and clear `__pycache__`.

## Planning: bead, spacing, slicing (path of `run_part`, the web server and `certify`)

| where | literal | what it is | how |
|---|---|---|---|
| robot/bead.py:18 | `aspect_ratio=3.5` (default, not passed by `plan_build`) | planned bead width/height | knob `bead.aspect_ratio` |
| robot/bead.py:26, 36 | `1.5`, `2/3` | parabolic bead section, area = 2/3 w h | knob `bead.shape_factor` |
| robot/bead.py:50 | `0.738 * width` | track spacing (Ding 2015) | knob `bead.step_over_factor` or `plan.step_over_mm` |
| workflow.py:45 | layer height = area / step-over | slicing step | knob `plan.layer_height_mm`, `plan.layer_from` |
| robot/bead.py:72 | `0.9` | single-bead wall layer = A/(0.9 w) (case files) | knob `bead.wall_layer_factor` |
| workflow.py:50 | `bead_width=so` | the toolpath's bead width is the step-over | replace (`plan_build`) |
| workflow.py:52 | `translate(1.05, 0, 0.40)` | part placement in the robot frame | knob `plan.part_position_m` |
| parts.py:114 | blade thickness = step-over | impeller template blades | replace `Impeller.fit_to_bead` |
| solids.py:276 | `<= 1.01` voxel | one-layer support test, about 45 deg whatever `max_overhang_deg` | replace `VoxelSolid.supported` |
| solids.py:254 | 6 axis directions | build-direction candidates | replace `VoxelSolid.best_orientation` |
| solids.py:354-385 | `0.5`, `0.3`, `0.70`, `0.15`, `0.8` x step-over | ring inset, room, coverage, skeleton beads | replace `VoxelSolid.layers` |
| parts.py:150-167 | mid-layer slicing, `16` segments, golden-angle stagger, `1.5 w` | impeller template slicing | replace `Impeller.layers` |
| server/jobs.py:181 | `> 0.02`, `< 0.5 x` | reorientation accepted only if +z overhangs and the best halves it | JobSpec `reorient` on/off only |
| server/jobs.py:194 | size / 140, clip 1-3 mm | voxel used to read the part | knobs `server.part_voxel_mm`, `server.part_voxel_divisor`, `server.part_voxel_range_mm` |
| server/jobs.py:199 | volume / 40 000, clip 3-8 mm | thermal voxel of a server job | knobs `server.thermal_voxel_mm`, `server.thermal_target_voxels`, `server.thermal_voxel_range_mm` |

## Robot and programs

| where | literal | what it is | how |
|---|---|---|---|
| robot/trajectory.py:195 | `max_iter=60` | IK iterations per point | knob `robot.ik_max_iter` |
| robot/trajectory.py:197 | `n_restarts=5` | IK restarts | knob `robot.ik_restarts` |
| robot/trajectory.py:89-109 | stop at every arc switch, corner law `0.5(1+cos)` | TCP timing | replace `plan_tcp_trajectory` |
| robot/kinematics.py:146-155 | `10 tol`, `0.3` rad step | IK orientation tolerance, step limit | replace `SerialArm.ik` |
| robot/data/abb_irb2600/*.urdf:84 | TCP (0.131, 0, 0.325) m, 22 deg | ABB torch | edit the URDF (`get_arm` refuses `tool=` for URDF arms) |
| robot/export.py:112-187 | `v100`, `fine`, speeddata `500, 5000, 1000` | RAPID approach speeds, zones | replace `to_rapid` |
| robot/export.py:237-242 | `S{100 power}`, `G0` travel | G-code arc power and travel | replace `to_gcode` |

## Part-scale thermal model

| where | literal | what it is | how |
|---|---|---|---|
| workflow.py:68 | `monitor_dt=2.0` | sampling of probes and pool size | knob `thermal.monitor_dt_s` |
| workflow.py:58-61 | `pool_conductivity_factor=3`, plate 12 mm, margin 30 mm, cooling 600 s | `thermal_history` defaults | knobs `thermal.*` |
| partscale/thermal.py:261 | dz = layer / round(layer / voxel) | vertical voxel | field `ThermalConfig.voxel_z` (knob `thermal.voxel_z_m`) |
| partscale/thermal.py:315-317 | a = `0.6 w`, b = `max(1.5 lh, 2 dz)`, cf = a, cr = `2.5 a` | Goldak source size | knobs `thermal.goldak_*_factor`, or absolute fields `thermal.goldak_a_m` ... |
| partscale/thermal.py:309 | `0.75 T_solidus` | reheat tracking starts below this | knob `thermal.T_arm_factor` |
| partscale/thermal.py:308 | `0.67 T_solidus` | default critical temperature | field `T_critical` / `defects.criteria_*` |
| partscale/thermal.py:313 | wire arrives at ambient | energy taken from the arc to melt new metal | replace `ThermalModel.__init__` |
| partscale/thermal.py:348-359 | born when the torch passes within w/2; one layer deep | element birth | replace `_activation_schedule` |
| partscale/thermal.py:416 | probe under the arc start | where the interpass temperature is read | replace `run` |
| partscale/thermal.py:78-203 | mushy cp, linear k blend, harmonic faces, Goldak box `3 cf`, one `h_conv` for all free faces, no radiation under the plate | conduction kernel | numba (`_step`, `_T_of_H`, `_H_of_T`) |

## Defect map, record, cost

| where | literal | what it is | how |
|---|---|---|---|
| defects.py:51-71 | if-chain by name: Ti 1268 K (30,120 s); IN718 1433 K (5,25 s); steel 1373 K (20,90 s) | per-alloy criteria | knobs `defects.criteria_by_material`, `defects.criteria_all` |
| defects.py:131 | `r > 0.5` | risk cut-off for the score | replace `assess` |
| defects.py:330 | `same_bead_gap=5`, `include_surface=False` | how `defect_map` calls `assess` | force `openwaam.defects:assess(same_bead_gap)!` |
| defects.py:336-363 | plate LoF only on layer 0; max of risks; 26-connectivity; cause = largest summed risk | region building | replace `defect_map` |
| certify.py:246 | `ext = 0.012` | electrode extension of the current/feed check | knob `record.electrode_extension_mm` |
| certify.py:151-165 | `+3 mm`/`-4 mm` window, `0.9` domain, last fifth | melt-pool evidence | replace `pool_evidence` |
| certify.py:356, 363, 369 | no `map_criteria`, no coarsen, no `rates` | what `certify_part` passes | knobs `defects.map_*`, `distortion.*`, `cost.*` (dataclass defaults) |
| cost.py:83-86 | wire mass from the planned bead area; arc energy V x I without efficiency | cost basis | replace `cost_of_build` |

## Distortion

| where | literal | what it is | how |
|---|---|---|---|
| server/jobs.py:267 | `setting="isotropic", clamp="bottom"` | server's distortion call | knobs `distortion.setting`, `distortion.clamp` (forced) |
| partscale/mechanics.py:261 | `frac >= 0.5` | coarse element active | replace `from_thermal` |
| partscale/mechanics.py:376 | `tol=0.01`, `max_iter=60` (never passed) | yield return | force `openwaam.partscale.mechanics:InherentStrainModel._equilibrate(tol)!` |
| partscale/mechanics.py:342, 433 | 60 000 DOF direct/iterative switch, CG `rtol 1e-8` | linear solver | replace `_factor` / `_solve` |

## Melt-pool solver (single bead)

| where | literal | what it is | how |
|---|---|---|---|
| server/jobs.py:353 | domain `lx = max(30 mm, ...)`, `ly = max(8 mm, 1.1 w)`, `lz = 10 mm`, plate 5 mm | server's melt-pool box | replace `_melt_pool` (its `h`, `t_end`, `frames`: knobs `server.pool_*`) |
| meltpool/solver.py:229 | `T_boil + 300` | temperature cap | set `sim.T_cap` after construction |
| meltpool/solver.py:296 | pressure peak with `sigma_j` (spread with `sigma_p`) | arc pressure | fields `sigma_j`, `sigma_p` |
| meltpool/solver.py:343-347 | `0.7`, `0.15`, `0.15` | capillary, viscous, thermal time-step factors | replace `stable_dt` |
| meltpool/solver.py:568-580 | +3/-4 mm window, column > h/2, fusion at (Ts+Tl)/2 | how bead size and penetration are measured | replace `bead_metrics` |
| meltpool/kernels.py:597 | `0.95` | solid fraction that blocks the open top face (not `coherency_fraction`) | numba (`predictor`) |
| meltpool/kernels.py:759 | `0.1 sigma0` | surface-tension floor | numba (`interface_forces`) |
| meltpool/kernels.py:896-898 | evaporation from `0.6 T_boil`, 101325 Pa, coefficient 0.82 | evaporation loss | numba (`energy_sources`) |
| meltpool/kernels.py:547-552 | `20 alpha`, `1e-3` | mushy drag shape | numba (`predictor`) |
| meltpool/kernels.py:341 | `LN2` global | frozen at compile | numba |

A kernel called from Python as `K.<name>` (in `MeltPoolSim.step`) can be replaced as a whole by assigning a new
compiled function to `openwaam.meltpool.kernels.<name>`; helpers called inside kernels cannot.

## Other routes

- **Case files** (`openwaam run case.yaml`, `pipeline.py`) take `process`, `meltpool` (every `MeltPoolConfig` field), `thermal`
  (every `ThermalConfig` field), `bead` (`aspect_ratio`, or `width` + `height`, or `source: meltpool`), `robot`, `distortion`
  and `gcode` sections. Material properties are not settable there: use `override_defaults.py cli` with
  `materials.add` or `openwaam.materials:MATERIALS[KEY].field`.
- **cosim**: plate in PyBullet `(0.12, 0.08, 0.012)` (cosim.py:275), arc always on (307), current clip `0.5-1.5 I0` (313).
- `arc.py` (`ArcCircuit`, `DynamicArc`) is not used by the pipeline, the server or the CLI.
