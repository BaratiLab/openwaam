<p align="center"><img src="docs/images/logo.svg" alt="OpenWAAM logo" width="120"></p>

# OpenWAAM

Open-source, multi-scale simulation of wire arc additive manufacturing (WAAM):
a free-surface melt-pool solver, part-scale thermal and distortion models, and
the robot side (toolpaths, inverse kinematics, programs), coupled in one
package.

    process parameters ──► melt-pool model ──► bead width and height
                                                     │
              robot programs ◄── robot planner ◄── toolpath
                                      │
                                      ▼ actual torch motion
                          part-scale thermal model ──► distortion and residual stress

Pure Python on NumPy, SciPy and Numba, with an optional PyBullet robot cell.
No external solver needed. MIT licence. Website: https://baratilab.github.io/openwaam/

> **Status: research code, version 0.10.** The numerics are verified against
> analytic solutions. Six comparisons with published data exist: plate
> temperatures pass, distortion reaches 75 % of a measured bow, bead shape is
> within 8 to 18 % on width and 5 to 15 % on height, the arc response failed
> its check and was replaced, distortion of a multi-bead block fails beyond
> the order of magnitude, and the robot arm is consistent with its
> specification but untested against a measurement. Read
> [docs/validation.md](docs/validation.md) before trusting a number.

[Reproduce the paper analyses](examples/paper_reproduction/) from the saved results,
including the temperature and geometry figures, campaign tables and solver checks.

![Melt pool of a single steel bead](docs/images/meltpool_final.png)

*One bead of ER70S-6 at 164 A, 17.8 V, 4.0 m/min wire, 480 mm/min travel after
1.5 s (0.3 mm cells, ten minutes on two cores). The predicted bead is
7.5 mm wide and 2.0 mm high.*

![ABB IRB 2600 building a wall in PyBullet](docs/images/robot_cell.gif)

*An ABB IRB 2600-12/1.65 building a ten-layer wall in PyBullet. The executed
joint motion drives the thermal solver, and the deposit is coloured by the
computed temperature (300 K dark to 1800 K bright).*

| Robot plan | Thermal history | Distortion |
|---|---|---|
| ![](docs/images/robot_plan.png) | ![](docs/images/thermal_history.png) | ![](docs/images/distortion.png) |

**Animation:** [robot cell, then a zoom into the melt pool](docs/images/openwaam_robot_to_meltpool.mp4)
(made with `examples/animation/`).

## What is in it

**Melt-pool model** (`openwaam.meltpool`): what a commercial free-surface CFD
code is used for in welding and WAAM studies, at the scale of one bead.

- volume-of-fluid free surface (THINC/WLIC), incompressible Navier-Stokes
- melting and solidification by the enthalpy method, mushy-zone drag
- surface tension with height-function curvature, Marangoni convection
- arc heat flux, arc pressure, analytical Lorentz force, buoyancy
- convection, radiation and evaporation losses
- wire feed as continuous surface deposition or as resolved droplets
- 3-D with a symmetry plane, or a quick 2-D slice

**Part-scale models** (`openwaam.partscale`)

- transient conduction with element birth and a Goldak heat source that
  follows the torch; interpass temperatures, cooling times, melt-pool size
- distortion and residual stress by the layer-wise inherent strain method,
  including release from the clamps

**Robot side** (`openwaam.robot`)

- bead model and step-over, toolpaths for walls, cylinders, raster-filled
  blocks and STL outlines
- an ABB IRB 2600-12/1.65 read from URDF (ROS-Industrial model), a UR10e and
  a generic 6R arm; any serial-arm URDF loads through `UrdfArm`
- torch-axis inverse kinematics, reach, joint-limit and joint-speed checks,
  re-timing
- **PyBullet cell** (`openwaam.robot.bullet`, `openwaam.cosim`): the joint
  trajectory is executed against the arm's inertia, gravity and torque
  limits; the executed motion drives the thermal solver; the part grows as
  collision geometry behind the torch; frames render headless
- G-code and joint-trajectory export, and complete RAPID modules for ABB arms (checked, not run on a controller)

**Robot and fluid solver coupled both ways** (`openwaam cosim`)

- the arm and the melt-pool solver advance together and exchange data every
  fluid time step
- robot to process: the executed tool-tip motion positions the arc; tool
  height sets the contact-tip-to-work distance (CTWD)
- process to robot: the pool surface the fluid solver computes closes the
  CTWD, CTWD changes the arc current, and a through-the-arc height
  controller moves the arm; the arc reaction force loads the torch
- physical arm model: link inertias integrated from the meshes, elastic
  gearboxes, motor friction, cascaded servo on the motor encoder
  (see [docs/robot_dynamics.md](docs/robot_dynamics.md) for what it contains
  and what still stands in the way)

![Signals exchanged between the arm and the fluid solver](docs/images/cosim_signals.png)

*A weaving bead (2 mm, 3 Hz) laid by the simulated IRB 2600 while the fluid
solver runs. The pool surface under the wire sets the CTWD and the current;
the height controller lowers the arm until the CTWD reaches its 15 mm
set-point.*

## Install

    git clone https://github.com/BaratiLab/openwaam
    cd openwaam
    pip install .              # core
    pip install ".[bullet]"    # + PyBullet robot cell
    pip install -e ".[all]"    # development: editable, tests, build tools
    pytest -q                  # 34 verification tests, about a minute

Python 3.10 or newer. The first run compiles the kernels (about 20 s, cached).
PyBullet has no binary wheels for some Python versions and then builds from
source, which takes several minutes and needs a C++ compiler.

## Use

Everything is driven by a case file. Seven cases ship with the package and can
be run by name:

    openwaam cases                          # list them
    openwaam cases wall > my_wall.yaml      # copy one to edit
    openwaam robots

    openwaam plan       cylinder_ur10e          # toolpath + robot, seconds
    openwaam meltpool   single_bead             # one bead, ~10 min at 0.3 mm
    openwaam run        wall                    # plan + thermal + distortion
    openwaam run        wall_irb2600_pybullet   # IRB 2600 in PyBullet + thermal + distortion
    openwaam run        calibrated_wall         # melt pool calibrates the bead first
    openwaam cosim      cosim_weave_bead        # robot <-> melt pool, two-way, ~5 min
    openwaam run        my_wall.yaml -o out/my_wall

Results go to `out/<name>/`: figures (PNG, GIFs of the melt pool and the robot
cell), VTK files for ParaView, `program.gcode`, `program.mod` for ABB arms,
`joint_trajectory.csv`, and `report.json` with every number.

To put the robot in PyBullet, set `engine: pybullet` in the case:

```yaml
robot:
  arm: abb_irb2600
  engine: pybullet
  dynamics: flexible                  # ideal | flexible
  part_position: [1.0, -0.06, 0.35]   # part origin in the robot base frame, m
```

The same from Python:

```python
from openwaam import Process, get_material
from openwaam.meltpool import MeltPoolConfig, MeltPoolSim

sim = MeltPoolSim(get_material("ER70S-6"),
                  Process(current=164, voltage=17.8, wire_feed_speed=4.0 / 60, travel_speed=0.008),
                  MeltPoolConfig(h=0.3e-3))
sim.run(1.5)
print(sim.bead_metrics())      # width, height, penetration, area
sim.to_vtk("bead.vtk")
```

See `examples/python_api.py` for the robot and thermal side, and
`openwaam.cosim.run_cosimulation` for PyBullet plus thermal in one call.

### Defect map and build record

```bash
openwaam certify part.stl --material ER70S-6 --distortion block --part-id P-001
openwaam verify out/certify_part/record.json --log build_log.csv
```

`certify` plans and simulates the part, maps where lack of fusion and porosity are possible,
estimates distortion, checks the result against limits you state, and writes a sealed
`record.json` with a one-page `report.html`. It is a simulation-based record, not a certificate
of conformity; the defect thresholds are uncalibrated. See the documentation page
"Defect map, distortion and the build record".

### Cost

`openwaam.cost` prices a build (wire, gas, electricity, machine and operator time) from the plan
and the thermal history, and `cheapest_within` closes a search over settings on cost. The rates are
assumptions to replace with your own. See the documentation page "Cost of a build".

### Web server

```bash
pip install "openwaam[server]"
openwaam serve            # http://127.0.0.1:8000
```

A page where a part is uploaded (STL or a photo), an alloy, arc settings and a robot are chosen, and the beads,
the robot motion, the programs and a simulated build come back, replayed in 3-D. See [docs/server.md](docs/server.md).

## Changing defaults to match a paper (`tools/override_defaults.py`)

Use the same profile in the installed CLI, in scripts or in the checkout.
The changes apply to this Python process and its OpenWAAM job workers.
Only load profiles you trust. Direct addresses can replace Python objects.

```bash
openwaam-overrides list --grep evaporation
openwaam-overrides check -c tools/profiles/best_dellarre.yaml
openwaam thermal wall --profile tools/profiles/best_pioneer_thermal.yaml --set 'thermal.h_base!=30'
```

```python
from openwaam import overrides
overrides.apply_profiles("tools/profiles/best_elsokaty.yaml", settings=["meltpool.tau_max=3.0"])
```

A parameter name followed by `!` forces the value even when a case passes it
explicitly. Otherwise constructor defaults apply only to omitted arguments.
The separate `job` section is used by `openwaam-overrides job`.
See [the 0.16 changes](CHANGELOG.md) and [material assumptions](docs/theory.md).

Many inputs of a published build are not on the web form or in a case file. Some are defaults: bead
width/height 3.5, track spacing 0.738 × width, a 12 mm plate, the server's 3 mm thermal grid. Some are numbers
written inside functions. `tools/override_defaults.py` changes any of them for one run, from a YAML profile or
`--set`, without editing the package. Changes live only in the running process(es); nothing on disk is modified.

```bash
python tools/override_defaults.py list                      # named knobs: current value, unit, meaning, where it acts
python tools/override_defaults.py list --grep goldak
python tools/override_defaults.py get bead.aspect_ratio 'openwaam.materials:MATERIALS[ER70S-6].rho'
python tools/override_defaults.py check -c tools/profiles/karade2025_planar_mig.yaml --plan --stl part.stl   # old -> new, quick plan
python tools/override_defaults.py job   -c tools/profiles/karade2025_planar_mig.yaml --stl part.stl --out out/karade
python tools/override_defaults.py serve -c PROFILE --port 8765 --jobs jobs --timeout-h 6   # browser app with the overrides
python tools/override_defaults.py cli   -c PROFILE -- run my_wall.yaml                    # any `openwaam` command
python tools/override_defaults.py run   -c PROFILE -- my_script.py                        # any script
python tools/override_defaults.py audit --out docs/knobs.md                               # regenerate the inventory
```

**What can be changed.**

| | file | what it holds |
|---|---|---|
| named knobs | `python tools/override_defaults.py list` | 135 knobs that matter for comparisons, grouped: bead and plan, process, materials, part-scale thermal, defects and acceptance, distortion, melt pool, server, robot, cost |
| every default | [docs/knobs.md](docs/knobs.md) | generated inventory of all function defaults, dataclass fields and module constants, each with an address |
| literals inside functions | [docs/hardcoded.md](docs/hardcoded.md) | the numbers no address reaches; for each, the knob that replaces it, the setting that already covers it, or "not overridable" |

**Keys.** A key is a named knob (`bead.aspect_ratio`) or an address of any value:

| address | changes |
|---|---|
| `openwaam.process:Process.efficiency` | dataclass field default (same as `...:Process(efficiency)`) |
| `openwaam.workflow:thermal_history(final_cooling)` | keyword default of a function or method |
| `openwaam.partscale:estimate_distortion(setting)!` | the same, **forced**: used even when the caller passes its own value |
| `openwaam.server.jobs:MAX_SIZE_M` | module constant (copies made by `from x import NAME` are updated too) |
| `openwaam.process:MELTING_REFERENCE[a]` | dict entry |
| `openwaam.materials:MATERIALS[ER70S-6].rho` | property of a built-in alloy |

A default changes nothing when the calling code passes its own value. The web server passes many values
explicitly: current and voltage from the form, `setting="isotropic"` to the distortion model, `voxel` to the
thermal model, `monitor_dt=2.0`. In those cases use `!` or the named knob, which is already set up to act on the
server's code path. Then check with `check`: it prints every change as old → new, and `--plan` plans the profile's
part without the robot and prints bead, track spacing, layer height, layer count and bead length.

**Profiles** (`tools/profiles/*.yaml`). One per paper:

```yaml
description: Karade et al. (2025) ... what is and is not modelled
overrides:                     # named knobs or addresses
  bead.aspect_ratio: 1.263     # paper's bead 2.4 x 1.9 mm
  plan.step_over_mm: 2.0
  thermal.substrate_size_m: [0.18, 0.18]
  materials.add: {S355: {base: ER70S-6, name: S355 plate, yield_stress: 355.0e+6}}
job:                           # openwaam.server.jobs.JobSpec fields: the web form, for `job`
  material: ER70S-6
  current: 110
  ...
```

Two profiles ship for Karade et al. (2025). `karade2025_planar_mig.yaml` matches the plan only (bead, track
spacing, plate). `karade2025_planar_mig_best.yaml` also corrects the part-scale thermal model and the defect map.
Since 0.15 most of these corrections are built into the part route (see "Robustness of the part route" below).
The profile sets them explicitly, so it gives the same run on 0.14 and 0.15:
- With the source sized from the bead, `goldak_a` is 0.6 × 2.0 mm, so the power lands in a few 1–1.5 mm cells. Peaks reach
  3800–6000 °C and the porosity map shows false "vaporisation" (22–24 %).
- The profile instead uses:
  - a GMAW-sized source (`thermal.goldak_*_m`), centred one layer down on the surface the arc acts on
    (`thermal.source_depth_layers`, a hook);
  - a 500 K deposit superheat;
  - two thermal cells per layer;
  - fusion to the plate judged on the shared face (`defects.plate_fusion_at: interface`), the rule beads already use.
- Chosen on a 6-layer disc before the impeller run: peak 2067 °C, porosity 0 %, lack of fusion 1.1 %
  (was 3844 °C, 22.6 %, 16.8 %).
- Also: STL read at 0.5 mm (volume +2.8 % instead of +9 %), melt pool on the 0.4 mm grid of the bead validation,
  and distortion with the `block` setting on 6 mm elements.

**Workflow for a new paper.**
1. Take the paper's inputs: alloy, wire, current, voltage, wire feed, travel speed, plate, track spacing, layer
   height or bead size, interpass rule, path strategy. Note what OpenWAAM cannot represent, such as interlayer
   machining, five-axis tilting, CMT waveforms or a round plate, and write it in the profile's `description`.
2. Copy `tools/profiles/karade2025_planar_mig.yaml`. Put the web-form values under `job:` and the rest under
   `overrides:`. Find knobs with `list --grep`, and anything else in `docs/knobs.md` or `docs/hardcoded.md`.
3. Run `check -c PROFILE --plan --stl PART` and compare bead, track spacing, layer height and layer count with the paper
   before starting a long run.
4. Run `job` (results in one folder, the same files as the browser app plus `overrides_applied.json`), or
   `job --jobs-dir <jobs folder of a running server>` to view it in the page, or `serve` to use the page itself.
5. Report results next to the paper, together with `overrides_applied.json`. The sealed `record.json` does not
   list the overrides.

**Limits.**
- Constants read inside compiled Numba kernels are frozen when the kernel compiles. This covers the melt-pool
  kernels and the part-scale conduction step (34 functions, marked in `docs/knobs.md`), for example the
  evaporation coefficient 0.82 and the 0.95 top-face blocking. They need a source edit.
- Overrides apply to the process that loads them. `serve` passes them to the server's job processes through
  `tools/override_hook/sitecustomize.py`. A job process whose overrides fail to apply exits with code 3, so it
  never runs on the package defaults by accident.
- `materials.add` and `MATERIALS[...]` change the alloy for every caller in the process. Case files still select
  alloys only by name.
- Named knobs that replace code (`hook:` in `list`) reproduce the package exactly until they are set.
  `tests/test_override_defaults.py` checks that each kind of override changes what is computed.

## Machine learning (experimental, separate)

`openwaam.ml` is not part of the simulation and is not loaded by it. It holds 517 published single-bead measurements
and a model of bead width and height that can be calibrated to a cell with five of its own beads
(about 20 % width error on an unseen cell, about 9 % after calibration). See `docs/ml.md`.

    pip install "openwaam[ml]"

    from openwaam.ml import BeadModel, load_beads
    model = BeadModel().fit(load_beads())
    model.predict("ER70S-6", wire_mm=1.2, wfs_m_min=4.0, ts_mm_s=6.0, V=17.8, I=164)

## Layout

    openwaam/
      materials.py, process.py     shared inputs
      meltpool/                    kernels.py (compiled numerics), solver.py
      partscale/                   thermal.py, mechanics.py
      robot/                       bead.py, toolpath.py, slicer.py, kinematics.py,
                                   trajectory.py, export.py, bullet.py
                                   data/abb_irb2600/ (URDF, meshes, NOTICE)
      cosim.py                     PyBullet <-> thermal coupling
      cases/                       built-in case files
      pipeline.py, cli.py, viz.py, io_vtk.py
      ml/                          separate, experimental: bead size from published data (pip install openwaam[ml])
    website/                       landing page; docs/ is built with MkDocs (GitHub Pages)
    docs/theory.md                 equations and modelling choices
    docs/validation.md             what is verified, what is not
    docs/robot_dynamics.md         robot model levels, barriers, two-way coupling
    tools/build_irb2600_urdf.py    link inertias from the meshes
    tools/override_defaults.py     change any default or literal for one run (profiles in tools/profiles/)
    docs/knobs.md                  every default with its address (generated); docs/hardcoded.md: literals in functions
    examples/                      Python API example
    tests/                         analytic verification

## Limits worth knowing up front

- Uniform grids, shared-memory parallelism only. Melt-pool runs are practical
  at 0.25-0.4 mm cells for a few seconds of process time.
- The arc is a set of Gaussian boundary conditions, not a plasma simulation.
- Bead width and height depend on the contact-line model (`wetting`), and
  penetration is under-predicted. See the validation page.
- Distortion needs a calibrated inherent strain to be quantitative.
- Material data are representative values. Replace them with your own.
- Robot kinematics are the published model. Link inertias come from the mesh
  geometry at uniform density; gearbox stiffness, friction, servo gains and
  torque limits are typical values, not manufacturer data.
- The current follows torch height through a wire-melting relation with literature constants for steel; it has not been compared with a recorded current trace.
- Exported robot programs are untested on hardware. Check them on your cell.

### Robustness of the part route (0.15)

A simulation does not stop because something looks off: real builds go off too.
The route used by `run_part`, the web server and `certify` reports what it found, under
`warnings` in `report.json`, `result.json` and the sealed `record.json` (and on `report.html`), and goes on:

- **Heat source.** The Goldak source is at least 1.75 voxels wide (`min_source_cells`). Narrower sources put the arc
  power into a few cells and gave peaks of 4000–6000 °C and false "vaporisation" porosity.
- **Source position.** The source is centred one layer below the torch tip, on the surface the arc heats
  (`source_depth_layers`).
- **Deposit temperature.** New metal arrives 500 K above the liquidus, lowered if it would carry more than 65 % of the
  net arc power (`deposit_superheat_for`). That heat is what remelts the layer below.
- **Plate fusion.** It is judged on the face shared with the first layer (`DefectMapCriteria.plate_fusion_at`), as bead
  fusion has been since 0.13.
- **Warnings without stopping.** The model warns when:
  - the source is under-resolved;
  - more than a few voxels reach boiling;
  - the deposit would take most of the arc power;
  - the interpass temperature is not reached.
- **Distortion.** A failed or implausible answer (not finite, or larger than half the domain) is retried with the
  `block`, then the `wall` setting. If none works, it is recorded as not evaluated, with the reason.
- **Melt pool.** If the melt-pool run fails, the record is still written, without melt-pool evidence.

These options are off in `ThermalConfig` itself, so scripts that build a `ThermalModel` directly, including every
validation and the preregistered revision campaign, reproduce their earlier results exactly.

On a 6-layer steel disc (2.4 mm CMT bead, 1–1.5 mm voxels):

| | Peak | Porosity | Lack of fusion |
|---|---:|---:|---:|
| Before | 3844 °C | 22.6 % | 16.8 % |
| After | 2067 °C | 0 % | 1.1 % |

The Karade impeller run with the same settings and the matched plan gave:
- most of the part at 1700–2050 °C (a few cells higher);
- 0.01 % porosity;
- 1.2 % lack of fusion;
- 0.48 mm distortion.

## Roadmap

Experimental validation on single beads and walls; geometric VOF with
mass-consistent momentum; multigrid pressure solver;
contact angle as a parameter; temperature-dependent property tables;
positioner and external axes; collision checking; thermo-elasto-plastic
mechanics; microstructure (cellular automaton) on the thermal history.

## Acknowledgement

The scope follows the multi-scale structure of WAAM simulation described in
the review by Chen et al., *Int. J. Extrem. Manuf.* 7 (2025) 022016. OpenWAAM
is an independent project and is not affiliated with any commercial CFD
product or robot manufacturer. The IRB 2600 description is derived from the
ROS-Industrial `abb_irb2600_support` package (Apache 2.0); see
`openwaam/robot/data/abb_irb2600/NOTICE`.
