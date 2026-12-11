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
