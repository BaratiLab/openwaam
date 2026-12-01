# What has been checked, and what has not

"Verified" below means compared with an analytic solution by a test in
`tests/` that runs in CI. Nothing here has been compared with experiments yet.

## Verified against analytic solutions

| Check | Model | Result |
|---|---|---|
| Laplace pressure jump of a static drop, sigma/R and 2 sigma/R | melt pool | 0.6 % error at 10 cells per radius in 2-D, 0.1 % at 20; under 1 % at 5 cells per radius in 3-D. Spurious currents about 1 cm/s. |
| Conduction between two half-bars (error-function solution) | melt pool | within 0.4 K of an 800 K step |
| Enthalpy to temperature inversion, including the mushy range | melt pool | exact to round-off |
| Metal volume while depositing | melt pool | change equals fed volume to 1e-6 |
| Moving point source on a thick plate (Rosenthal) | part thermal | mean error 0.3 %, maximum 4 % between 5 and 15 mm from the source, 1 mm voxels |
| Energy balance with element birth and surface losses | part thermal | arc energy = stored + lost to 1e-6 |
| Uniform shrinkage of a free block (patch test) | distortion | stress-free to round-off |
| Curvature of a strip with a shrinking layer, 6 e h1 h2 / (h1 + h2)^3 | distortion | within 0.1 % with one element through the layer |
| Jacobian against finite differences; IK round trip to 0.1 mm | robot | both arm presets |
| Arc-on time, dwells, re-timing under joint speed limits | robot | |
| STL slicing of a tube: loop length 2 pi r | robot | within 1 % |
| URDF kinematics against PyBullet's forward kinematics | robot | agree to 1e-6 m |
| IRB 2600 wrist-centre position at the zero pose | robot | matches the catalogue link lengths |
| Torch driven through an existing bead in PyBullet | robot | contact with the deposit reported |
| Wall executed in PyBullet | robot | no contact; tool-tip error under 0.5 mm while welding |
| Link masses in the URDF | robot | sum to the catalogue 272 kg; all inertia tensors positive definite |
| Flexible arm at rest | robot | holds position to 0.01 mm; gearbox wind-up equals torque / stiffness |
| Deflection compensation off | robot | tool tip sags by 0.1 to 3 mm, as an uncompensated elastic arm does |
| 2 mm, 3 Hz weave through the flexible drive | robot | amplitude within 20 %, error under 1 mm (test bounds) |
| Two-way co-simulation, tool starts too high | coupling | current starts low, controller lowers the arm, CTWD error shrinks |
| Uncoupled reference | coupling | current constant, tool tip equals command |

## Not validated: treat as qualitative until you check them

- **Bead shape against experiments.** With the defaults the example bead
  (150 A, 20 V, 4.8 m/min wire, 480 mm/min travel, steel) comes out with a
  cross-section area that matches the wire feed and a width and height in the
  usual range for those settings. That is a plausibility check, not a
  validation. The result depends strongly on the `wetting` choice.
- **Metal recycling.** Sub-grid wisps of metal that detach from the pool are
  removed and fed back in under the wire. This conserves volume exactly but
  moves metal. In the 0.3 mm example run about 40 % of the fed volume passed
  through this path at least once (`volume_recycled` in `report.json`), which
  is more than it should be. A geometric (PLIC) interface scheme with
  mass-consistent momentum transport is the proper fix and is the first item
  on the melt-pool roadmap.
- **Penetration.** Looks low compared with typical GMAW macro-sections. The
  model has no plasma jet and applies arc heat at the top of the deposited
  metal, so less heat reaches the plate than in a real arc. Do not use the
  predicted dilution quantitatively.
- **Resolved droplet transfer** (`transfer: droplets`). Runs and conserves
  mass, but has not been compared with high-speed imaging or with other codes,
  and solidified spatter stays where it freezes.
- **Arc model.** Heat flux, pressure and current-density radii are inputs.
  They are not derived from an arc-plasma simulation.
- **Material data.** Representative constants per alloy family, with a single
  density and no temperature dependence beyond solid/liquid values.
- **Inherent strain.** The default is a physically motivated starting value.
  Distortion magnitudes are only as good as its calibration.
- **Robot dynamics.** The IRB 2600 kinematics, joint ranges and speeds are
  those of the ROS-Industrial model. Link inertias are integrated from the
  meshes at one uniform density. Gearbox stiffness, rotor inertia, friction,
  servo gains and torque limits are typical values for this class of arm.
  See `docs/robot_dynamics.md` for what would have to be measured.
- **Arc self-regulation.** The current responds to CTWD with a constant
  slope (-4 A/mm by default). The real slope depends on wire, gas and power
  source, and the arc length and heat distribution also change with CTWD,
  which the model ignores.
- **Two-way coupling as a whole.** The loop behaves as it should
  qualitatively. There is no experimental comparison of the current trace or
  of the bead laid by a weaving torch.
- **Robot presets.** `ur10e` uses the manufacturer's published DH table.
  `generic_6r` is not a model of any product. The exported RAPID and G-code
  have not been run on a controller.

## Known numerical limits

- Uniform grids only. A 0.3 mm melt-pool run of 1.5 s takes on the order of
  ten minutes on two cores; 0.2 mm takes several times longer.
- The pressure solver is Jacobi-preconditioned CG. A multigrid preconditioner
  would be the first thing to add for large grids.
- Momentum advection is not mass-consistent across the interface. The gas
  relaxation hides the resulting error at the density ratios used here.
- Part-scale time stepping is explicit, so long cooling periods are computed
  at the conduction time step.
- Distortion is linear elastic. There is no plasticity, creep or
  phase-transformation strain beyond what the inherent strain stands in for,
  so clamped-state stresses can exceed yield (they do in the wall example).
