# Case files

A case is a YAML file. All quantities are SI (m, s, A, V, K). `openwaam cases <name>` prints
a built-in case to copy.

## Commands and the sections they read

| Command | Runs | Reads |
|---|---|---|
| `openwaam plan` | toolpath, robot, programs | `process`, `bead`, `part`, `robot` |
| `openwaam meltpool` | one bead with the fluid solver | `process`, `meltpool` |
| `openwaam thermal` | plan + part-scale thermal | adds `thermal` |
| `openwaam distortion` | plan + thermal + distortion | adds `distortion` |
| `openwaam run` | every stage the case enables | all of the above |
| `openwaam cosim` | robot and fluid solver coupled both ways | `process`, `meltpool`, `cosim` |

## `material`

One of `ER70S-6`, `316L`, `Ti-6Al-4V`, `Al-5356`. The property sets are representative
values; replace them with your own data for quantitative work.

## `process`

| Key | Default | Meaning |
|---|---|---|
| `current` | 164 | arc current, A. Not independent of the wire feed: `Process.equilibrium_current(extension)` gives the current a wire feed draws |
| `voltage` | 17.8 | arc voltage, V |
| `efficiency` | 0.8 | fraction of V x I that reaches the workpiece |
| `wire_feed_speed` | 0.0667 | m/s |
| `melting_a`, `melting_b` | steel | constants of `WFS = a I + b L I^2`; give both for wires other than steel |
| `wire_diameter` | 0.0012 | m |
| `travel_speed` | 0.008 | m/s |
| `deposition_efficiency` | 0.98 | fraction of the wire that ends up in the bead |

## `bead`

`source: process` (default) sizes the bead from the wire feed and an `aspect_ratio`
(width / height, default 3.5). `source: meltpool` runs the fluid solver first and uses its
bead. Or give `width` and `height` directly.

## `part`

| `type` | Keys |
|---|---|
| `wall` | `length`, `layers`, optional `layer_height`, `alternate` |
| `cylinder` | `radius`, `layers`, optional `n_seg`, `stagger` |
| `block` | `lx`, `ly`, `layers`, optional `rotate_layers` |
| `stl` | `file`, optional `layer_height` (one bead along each slice outline) |

All accept `interpass_dwell` (s).

## `robot`

| Key | Default | Meaning |
|---|---|---|
| `arm` | none | `abb_irb2600`, `ur10e` or `generic_6r`; omit for a path-only plan |
| `part_position` | `[1.0, 0.0, 0.3]` | part origin in the robot base frame |
| `part_rotation_deg` | 0 | rotation of the part about vertical |
| `ds` | 0.002 | path sampling, m |
| `accel` | 0.5 | tool-tip acceleration limit, m/s2 |
| `engine` | `kinematic` | `pybullet` executes the plan with rigid-body dynamics |
| `dynamics` | `ideal` | with `engine: pybullet`: `ideal` or `flexible` (elastic gearboxes, friction, servo) |
| `frames` | 40 | frames in `robot_cell.gif` |

## `thermal`

The fields of [`ThermalConfig`](api/partscale.md): `voxel`, `substrate_thickness`,
`substrate_margin`, `T_ambient`, `T_substrate`, `h_conv`, `h_base`, `final_cooling`,
`probes`, the Goldak source dimensions, and others.

## `distortion`

`coarsen` (voxels per element in x, y, z; default `[3, 3, 1]`), `layers_per_step`,
`inherent_strain` (`[exx, eyy, ezz]`; default from yield stress), `clamp` (`bottom` or
`corners`).

## `meltpool`

`time` (s of process time), `frames`, and the fields of
[`MeltPoolConfig`](api/meltpool.md): `h`, `lx`, `ly`, `lz`, `substrate_thickness`,
`torch_x0`, `torch_y0`, `symmetry_y`, `wetting`, `transfer`, and the arc radii.

## `cosim`

`length`, `weave_amplitude`, `weave_frequency`, `arm`, `part_position`, and the fields of
[`CouplingConfig`](api/coupling.md): `robot_dynamics`, `self_regulation`, `height_control`,
`ctwd_set`, `arc_length`, `dI_dctwd` (unset: current from wire melting), `height_gain`, and others.

### Physics profiles

In 0.16, the process section accepts `transfer_mode` and `arc_power_W`.
The latter is electrical power before efficiency. Supply efficiency explicitly
to override the mode value. Use `openwaam-overrides list` to find parameter
names, then `openwaam thermal wall --set 'thermal.h_base!=30'` to force
a parameter even if the case file supplies its own value. Profiles also work
with `--profile FILE` and `openwaam.overrides.apply_profiles(FILE)`.
Use a fresh Python process per independent profile.
