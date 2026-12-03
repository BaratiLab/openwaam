# What has been checked, and what has not

"Verified" below means compared with an analytic solution by a test in
`tests/` that runs in CI. "Compared with experiments" means run against published
measurements; there are three such comparisons so far, and only one of them is a
clean pass.

## Compared with experiments

| Model | Data | Result | Status |
|---|---|---|---|
| Part-scale temperature | Four thermocouples in the plate of a four-layer steel wall (Ding et al. 2011; data from the NAFEMS challenge problem) | Peak temperatures 364, 89, 178 and 210 C against 364, 103, 192 and 222 C measured. Temperature before the next layer 33 to 35 C against 38 to 44 C | passes; run before the data were read |
| Distortion | Same wall, bow of the plate after unclamping; neutron-diffraction stress in a 20-layer wall and in the plate | Bow 2.55 mm against about 3.4 mm measured (75 %). Wall stress within about 30 MPa from 5 mm above the plate to the top, too low below that | partial; not blind |
| Bead shape | Three ER70S-6 beads, 212 to 578 J/mm (Elsokaty et al. 2023) | Width 8 to 18 % too large, height 5 to 15 % too low | partial; one setting tuned on the first bead |

### Temperature and distortion: a four-layer wall

The benchmark is the Cranfield wall of Ding et al. (Comput. Mater. Sci. 50
(2011) 3315), now a NAFEMS challenge problem with its measurements published as
a spreadsheet: S355 plate 500 x 60 x 12 mm, wall 5 mm wide in 2 mm layers,
2495 W at an efficiency of 0.9, 8.33 mm/s, 400 s between layers, a water-cooled
backing. Scripts: `examples/validation_ding_wall`.

The thermal model was run with the package's built-in steel and the benchmark's
power, speed and cooling, before the thermocouple data were opened.

| Thermocouple | Measured peak | Model |
|---|---|---|
| Plate top, 5 mm from the wall centre | 364 C | 364 C |
| Plate top, 20 mm | 103 C | 89 C |
| Plate underside, centre | 192 C | 178 C |
| 8 mm below the plate top, centre | 222 C | 210 C |

The agreement at the first point is partly luck: the gradient there is steep.

![Distortion and residual stress](images/ding_validation.png)

For distortion the first attempt, with the default inherent strain and the
elastic model, gave a bow of 1.45 mm against about 3.4 mm measured. Version 0.7
adds what was missing:

- the deposit shrinks by its thermal contraction from 1000 C
  (`InherentStrainModel.thermal_shrinkage`), with the von Mises stress capped at
  yield (`yield_cap=True`);
- the plate under the bead yields too, by an amount set by the peak temperature
  it reached (`plastic_strain_from_peak_temperature`, passed as
  `substrate_strain`).

| Model | Bow over 500 mm |
|---|---|
| Measured | about 3.4 mm |
| 0.6: default strain, elastic | 1.45 mm |
| 0.7, strains in every direction | 1.64 mm |
| 0.7, strains along the bead only | 2.55 mm |

**This is not a blind result.** The convention with strains in every direction
was tried first; the switch to strains along the bead, which is the usual
assumption for a long weld, was made after seeing 1.64 mm. With that convention
and nothing else adjusted, the longitudinal stress in the plate 2 mm under the
bead is 332, 304 and 291 MPa for one, two and three layers against 451, 322 and
287 MPa measured, and the stress in a 20-layer wall follows the measurements
from 5 mm above the plate to the top. In the lowest 4 mm it is 220 to 270 MPa
against 380 to 420 MPa.

Still missing: strain hardening; the real six clamps (the whole underside is
held); and a bead direction per element, without which the along-the-bead
convention cannot be used on a general part. For the impeller and the other
parts the distortion model is therefore still uncalibrated.

### Bead shape: three single beads

Elsokaty et al. (J. Manuf. Mater. Process. 7 (2023) 3) give width (+-0.5 mm) and
height (+-0.2 mm) of three ER70S-6 beads with their current, voltage, wire feed
and travel speed. Each was run for long enough to leave a steady frozen stretch
(0.4 mm cells). Scripts: `examples/validation_beads`.

![Bead shape](images/bead_validation.png)

| Bead | Measured | 0.6 defaults | 0.7 defaults |
|---|---|---|---|
| 1, 212 J/mm | 5.0 x 1.6 mm | 6.7 x 1.33 | 5.9 x 1.52 |
| 2, 389 J/mm | 7.0 x 2.2 mm | 8.2 x 1.94 | 8.2 x 2.10 |
| 3, 578 J/mm | 9.0 x 3.0 mm | 10.3 x 2.22 | 9.7 x 2.55 |

With the 0.6 defaults the beads were flat slabs, up to 34 % too wide. What was
tried on bead 1, one change at a time:

| Change | Width x height | Verdict |
|---|---|---|
| Contact angle on frozen metal 90 to 120 degrees (new `contact_angle`) | 6.1 x 1.37 | small |
| Arc heat radius 2.5 to 1.5 mm | 6.7 x 1.20 | none |
| Surface-tension gradient reversed | 6.5 x 1.18 | none |
| Arc current and pressure radii reduced | 6.5 x 1.24 | none |
| Droplets 200 K above the liquidus instead of 600 K | 6.4 x 1.39 | rejected: no fusion to the plate |
| Metal stops flowing at 30 % solid instead of 95 %, drag constant 1e9 instead of 1e7 | 5.9 x 1.52 | adopted |

The last change is the new default (`coherency_fraction`, `darcy_constant`). It
was chosen by one trial on bead 1 and then applied unchanged to beads 2 and 3.
It is not derived from solidification data.

Caveats. The measured values look nominal (5, 7, 9 mm), and the paper does not
say how they were measured or whether they are single-bead trials. Widths are
still 8 to 18 % too large and penetration is still shallow (0.3 to 1.1 mm).
With the 0.6 settings a finer grid (0.3 mm) made bead 1 wider; that check has
not been repeated with the new settings. The `single_bead` and
`cosim_weave_bead` cases pin the old settings so that the results quoted for
them elsewhere in these pages still reproduce.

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

- **Bead shape beyond the three beads above.** One steel wire, one shielding
  gas, one grid. The result depends on the mushy-zone settings and, less, on
  `wetting` and `contact_angle`.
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
