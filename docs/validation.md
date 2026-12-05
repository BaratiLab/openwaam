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
| Distortion, general part | Li et al. 2021: an H13 square on a plate held at one edge, four deposition patterns | along-the-bead option fails on rasters (-1 mm against 16.6); shrinkage in every direction gives the size (10 to 12 mm) but not the difference between patterns (5.7 to 16.6 measured); two fitted fractions bring the four patterns within 8 to 37 % but then miss the wall (1.2 of 3.4 mm) | **fails** as a general model: one calibrated setting per kind of part, order of magnitude otherwise |
| Bead shape | Three ER70S-6 beads, 212 to 578 J/mm (Elsokaty et al. 2023) | Width 8 to 18 % too large, height 5 to 15 % too low | partial; one setting tuned on the first bead |
| Arc response | Published melting-rate constants and 26 measured sets of current and wire feed for 1.2 mm steel wire | The assumed slope of -4 A/mm was about twice too steep and the default current too low for its wire feed; replaced in 0.8 by a melting relation that reproduces measured wire feeds within 8 % | failed, then fixed; the slope itself is still not compared with a recorded trace |
| Robot programs | ABB's RAPID manuals; an independent G-code parser; the planned path | Four faults found in the RAPID export and fixed in 0.9; programs now pass a syntax, declaration and round-trip check | checked on paper, **not run on a controller** |
| Robot dynamics | ABB's specification of the IRB 2600-12/1.65 (ISO 9283 figures, foundation loads) | Geometry, mass, reach and speeds agree; path deviation 0.21 to 0.60 mm against 0.60 mm and settling 0.08 to 0.13 s against 0.02 s at 5 to 10 m/s2; the model breaks down above that; two errors found and corrected. At 10 mm/s the model without lost motion was about ten times too accurate against a measured sibling arm; 0.10 adds a gear gap and output friction set on that measurement | consistent with the specification at speed; lost motion borrowed from another arm; no measurement on this arm |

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

### Distortion of a part that is not a straight wall

The option that reached 75 % of the wall's bow lets metal shrink along the
bead. Version 0.10 lets that direction differ from element to element
(`InherentStrainModel.along_direction`), activates the deposit bead by bead,
and accepts any set of clamped nodes, with or without release. That made a
test on a non-straight part possible, and the model failed it.

**Experiment.** Li, Lin, Xia, Zhang and Fu, Metals 11 (2021) 485: an 80 mm
square of H13, three layers of 4.9 mm, on a 150 x 150 x 8 mm Q345 plate held
along one edge; 144 A, 19 V, 0.2 m/min, passes 5.75 mm apart. Four patterns:
raster in sequence, raster alternating from both sides, square rings from
the inside out, and from the outside in. Measured: the rise of the free
end with the plate in its fixture, and S, the summed distance of 36 points
on the released plate from their best plane. Scripts:
`examples/validation_plate_patterns`.

![Pattern experiment](images/pattern_validation.png)

| Pattern | Free end, measured | along the bead | every direction | S, measured | along the bead | every direction |
|---|---|---|---|---|---|---|
| Raster, in sequence | 16.6 mm | -1.0 | 10.9 | 90.4 mm | 32.2 | 46.1 |
| Raster, from both sides | 13.0 | -1.1 | 10.2 | 54.9 | 33.5 | 46.9 |
| Rings, inside out | 10.9 | 4.6 | 10.6 | 30.5 | 23.3 | 44.4 |
| Rings, outside in | 5.7 | 7.4 | 12.4 | 28.4 | 35.3 | 50.3 |

**Reading.** Shrinkage along the bead only, the convention adopted on the
wall, is wrong for a raster: the beads run parallel to the clamped edge, so
the model bends the plate the other way and predicts almost no rise where
16.6 mm was measured. What lifts the free end there is shrinkage across the
beads, pass after pass, which that convention leaves out. Shrinkage in every
direction gives the right size, 10 to 12 mm, but the same for all four
patterns, where the measurement spans a factor of three; it even ranks the
best pattern worst. Neither convention sees the order in which heat is put
in, which is what the experiment is about. A deposit yield strength of
450 MPa instead of 1000 MPa changes the first case from 10.9 to 9.8 mm.

**What this means.** The inherent-strain model can give the order of
magnitude of the distortion of a block if metal shrinks in every direction,
and cannot rank deposition patterns. The along-the-bead option is confined
to long single-bead walls, where it was set. For general parts the
distortion output should be read as an order of magnitude only.

**Tuning, and how far it carries.** Two numbers were then fitted to the
four free-end values: the fraction of the thermal shrinkage applied along
the bead and the fraction across it, in deposit and plate alike. The
deposit's yield strength and the vertical strain do not matter here; the
size follows the strain, because an 8 mm plate does not hold the block.

| | Raster, in sequence | Raster, both sides | Rings, inside out | Rings, outside in | Straight wall (Ding), bow |
|---|---|---|---|---|---|
| Measured | 16.6 mm | 13.0 | 10.9 | 5.7 | 3.4 mm |
| Along the bead (1, 0): the wall setting | -1.0 | -1.1 | 4.6 | 7.4 | 2.6 |
| Every direction (1, 1) | 10.9 | 10.2 | 10.6 | 12.4 | 1.6 |
| Tuned on the four patterns (0.35, 1.5) | 15.2 | 15.3 | 7.4 | 7.8 | 1.2 |

With 0.35 along and 1.5 across, the free end is within 8 to 37 % for the
four patterns, and the released flatness S, which was not fitted, comes
out at 46, 47, 30 and 31 mm against 90, 55, 31 and 28. The two rasters and
the two ring patterns still get nearly the same answer each: the order of
the passes is not in the model, and bead-by-bead activation does not put
it there (9.5 and 9.7 mm for the rings). And the setting does not carry
over: on the straight wall it gives 1.2 mm of the 3.4 mm bow, worse than
the 2.6 mm of the setting chosen on that wall, which in turn fails here.
So there are two calibrated settings, one for a single-bead wall and one
for a multi-bead block, each good on the experiment it was set on and
poor on the other. No single setting was found that fits both, and for a
part with thin walls and solid sections, like the impeller, neither can be
trusted beyond the order of magnitude.

Caveats of the comparison: the thermal model stood in ER70S-6 properties
for both steels and gives 770 to 880 C at the underside where the paper's
thermocouples peak at about 600 C; H13 transforms to martensite on cooling,
which the model ignores; the fixture depth, read from a drawing, is about
7 mm; the free-end values of the two ring patterns were read from a graph;
the plate is 8.2 mm thick in the mesh. Nothing was tuned.

### Arc response: current, wire feed and torch height

Up to version 0.7 the current and the wire feed were two unrelated inputs,
most cases paired 150 A with 4.8 m/min, and in the co-simulation the current
followed the torch height (CTWD) along a straight line of -4 A/mm. None of
that had been checked. The check, and the change it led to in version 0.8:

**Data.** For 1.2 mm steel wire the melting rate is commonly written
`WFS = a I + b L I^2`, with `L` the length of wire between contact tip and
arc. Four published pairs of constants were used: Richardson et al. (1994),
Quintino and Allum (1984) and Fujimura et al. (1987), as tabulated by
Fernandes and Vilarinho (COBEM 2013, paper 617), and the Lesnewich values
quoted in NISTIR 5037 (Madigan, Quinn and Siewert, 1995). The measured points
are the 24 flat-position runs of Fernandes and Vilarinho (ER70S-6, short
circuit, two gases: wire feed, mean and RMS current, energised length) and the
two current and wire-feed pairs of the bead paper above.

![Arc response](images/arc_validation.png)

| Check | Up to 0.7 | Published data | 0.8 |
|---|---|---|---|
| dI/dCTWD at 140 A, 12 mm of wire | -4 A/mm | -1.8 to -2.5 A/mm | -2.5 A/mm |
| Current at which -4 A/mm holds | any | 190 to 230 A | 192 A |
| Current for 4.8 m/min at 12 mm | 150 A (input) | 172 to 196 A | cases changed to 164 A with 4.0 m/min, a measured set |
| Wire feed predicted for the 24 measured points | no model | RMS error 8 % (Richardson) to 26 % (Lesnewich) | 8 % |
| Current for 4.0 and 4.7 m/min at 13 mm | no model | 164 and 190 A measured | 167 and 189 A |

**What changed.** `Process` now carries the melting relation
(`melting_rate`, `equilibrium_current`, `self_regulation_slope`), with the
Richardson constants for 1.2 mm steel, scaled to other diameters; for other
alloys the constants must be supplied (`melting_a`, `melting_b`). The
co-simulation takes the current from it instead of from a fixed slope, and
the height controller inverts the same relation. The default process and the
cases that paired 150 A with 4.8 m/min now use 164 A, 17.8 V and 4.0 m/min. A
test fails if a shipped case pairs a current and a wire feed more than 15 %
apart.

**What this is and is not.** The wire-feed and current comparison is against
measurements. The slope is not: it follows from constants fitted to
measurements, and no measured current trace against torch height was
available to us. A data set that would test it directly exists (Hoelscher,
Hassel and Maier, Int. J. Adv. Manuf. Technol. 120 (2022) 989, torch raised
from 5 to 30 mm). The four sets of constants differ by about 15 % in current,
which is the uncertainty of the built-in values. The arc length is held
constant, and the current responds at once; the wire takes about 0.2 s to
travel through the extension, so at a 3 Hz weave the true response is
probably smaller and later than modelled. Script: `examples/validation_arc`.

### Robot dynamics: the arm against its specification

We found no published measurement of this arm's stiffness, vibration or
tracking, so the only outside numbers are the manufacturer's: ABB's product
specification for the IRB 2600 (3HAC035959-001) and its data sheet. They
give geometry and limits, ISO 9283 performance at rated load (12 kg) and
1.6 m/s, and the loads on the foundation. Script: `examples/validation_robot`.

![Robot model against the ABB specification](images/robot_validation.png)

| Quantity | ABB | Model | |
|---|---|---|---|
| Weight | 272 kg | 272.0 kg | fitted: one density chosen to give it |
| Reach to the centre of axis 5 | 1.653 m | 1.653 m | agrees |
| Maximum axis speeds | 175, 175, 175, 360, 360, 500 deg/s | the same | agrees |
| Axis 3 range | +75 to -180 deg | +75 to -180 deg | was 25 deg short (inherited from the ROS-Industrial model); corrected |
| Vertical force on the foundation | 2750 N | 2786 N with 12 kg | agrees within 1.3 % |
| Tilting torque on the foundation | 3360 N m in operation | 1166 N m at rest, stretched out | below the limit, as it must be |
| Torque about axis 1 on the foundation | 1120 N m in operation, 3050 N m in an emergency stop | limit 1120 N m | the limit was 2500 N m, an estimate; set to the published value |
| Path accuracy, straight line at 1.6 m/s | 0.60 mm (0.55 to 0.68 over the family) | 0.21 mm at 5 m/s2, 0.60 mm at 10, 1.2 mm at 15, 5.4 mm at 20 | same order up to 10 m/s2; fails above |
| Stabilisation time to within 0.2 mm | 0.02 s (0.00 to 0.09 over the family) | 0.08 s at 5 m/s2, 0.13 s at 10, 0.43 s at 15 | slower than the real arm |
| Pose and path repeatability | 0.04 and 0.14 mm | not modelled | the model is deterministic |

How to read this. The geometry is right, and the mass is right only because
it was fitted. The straight-line result depends on the acceleration, which
ABB does not publish, so agreement at 5 to 10 m/s2 shows the right order of
magnitude and nothing finer. The model settles three to five times more
slowly than the specification, and above about 10 m/s2 its tracking error
grows to millimetres without any torque limit being reached (the corrected
axis 1 limit changes none of these results): the servo
gains and gearbox values are too soft for fast moves. The test line moved
axes 1, 2, 3 and 5 only, where ISO 9283 asks for all six.

**At welding speed: an indirect comparison with a sibling arm.** No
low-speed measurement of the IRB 2600 was found. For an ABB IRB 1600,
Slamani, Nubiola and Bonev (Robotica 30 (2012) 1167; Industrial Robot 39
(2012) 57) measured straight paths there and back with a laser
interferometer at tool speeds from 10 mm/s. `robot_low_speed.py` runs the
same kind of test on the model: a 300 mm line parallel to the base Y axis at
10 mm/s, forward and backward, stopping at seven stations.

| At 10 mm/s | Measured, IRB 1600 | Model, IRB 2600 |
|---|---|---|
| Difference between arriving from the two directions | bidirectional repeatability about 40 to 130 micrometres; backlash error at the tool may exceed 100 | 7 micrometres |
| Scatter when arriving from one direction | 33 to 64 micrometres | 0: the model is deterministic |
| Deviation from the line while moving | not found in the sources we could read | 2 micrometres |

The model of version 0.9 was too good by roughly an order of magnitude. It
had elastic gearboxes but no backlash, no lost motion, no transmission error
and no geometric error, and those are what the measurements show.

**Lost motion, added in 0.10.** Each gearbox now has a gap inside which no
torque passes (`DriveModel.backlash`) and dry friction on its output side
(`link_friction`), which holds the link where the teeth leave it. The
defaults, 0.2 arc minutes and 0.2 to 5 N m, give 92 micrometres between
arriving from either side on the test above, inside the measured 40 to 130.
That is a fit, not a prediction: the values were set on this comparison and
come from a different arm. Gravity keeps axes 2 and 3 on one flank, so the
gap shows mainly on axis 1 and the wrist. `bidirectional_test` runs the
there-and-back test for any line, so the two values can be set on a
measurement of your own arm.

What the lost motion changes elsewhere:

| | Without | With (0.10 defaults) |
|---|---|---|
| Reversal error, 300 mm line at 10 mm/s | 7 micrometres | 92 micrometres |
| Deviation from that line while moving | 2 micrometres | 48 micrometres |
| Straight line at 8 mm/s, largest deviation | 0.015 mm | 0.044 mm |
| Weave example, RMS tool-tip error | 0.057 mm | 0.077 mm |
| Weave example, largest error across the bead | 0.075 mm | 0.107 mm |
| Weave example, bead height / width | 1.97 / 7.88 mm | 1.97 / 7.94 mm |

At welding speed the arm's errors are now of the size measured on a real
arm of the family, and the bead of the weave example barely notices them.
The gearbox stiffness, friction and servo gains remain typical values. What
would test all of it: a laser-tracker or accelerometer record of a weave on
a real arm.

### Robot programs: checked without a controller

We have no ABB controller and no RobotStudio, so no program has been run.
What can be checked is the text: `examples/validation_programs` reads every
exported program back and tests it.

| Check | Up to 0.8 | 0.9 |
|---|---|---|
| RAPID syntax, argument order, block structure, arc sequence | no faults | no faults |
| Round trip against the planned path | same sequence, positions within 0.75 micrometres, speeds and dwells equal | the same |
| G-code read by an independent parser (pygcode) | no rejected lines, agrees with RAPID | the same |
| Names used but not declared | tool, work object, seam data, weld data | none |
| Welding speed | only in the speed argument, which ABB's Arc manual says is used in step-wise execution only | in `weld_speed` of the weld data, with voltage, wire feed and current |
| Axis configuration of the targets | always [0,0,0,0]; the IRB 2600 wall has axis 1 at -3.4 deg, quadrant -1 | from the planned joint solution, 40 of 40 targets |
| Tool orientation | straight down, whatever the planner reached | the orientation the planner reached |
| RAPID for a non-ABB arm | written (for example for the UR10e) | not written |
| Arc power planned per segment | dropped | one weld data per level; `M3 S<per cent>` in G-code |
| Waits computed for the interpass temperature | missing | `WaitTime` and `G4` before the layer |
| Start of the program | a linear move from wherever the robot is | a joint move to 50 mm above the part, `ConfJ \On`, then `ConfL \Off` |
| G-code pause | `G4 P` in seconds only | `P_seconds`, `P_milliseconds` or `S_seconds` |

What is still unproven. The layout of `seamdata` and `arcdata` depends on
the installed Arc configuration; the module declares them empty in the
default layout and fills the weld data by name, but only a controller can
confirm that it loads. The fourth configuration number follows ABB's
description and is 0 for all postures the examples use; it is untested for
others. Wire feed is written in mm/s. A power level other than 100 % at an
unchanged wire feed has to be realised by the power source. Collisions,
singularities along linear moves and the behaviour of `ConfL \Off` on a
real path are not covered by a text check.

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
- **Arc self-regulation.** The current follows CTWD through a wire-melting
  relation whose constants come from the literature for steel (see above).
  The slope has not been compared with a recorded current trace, the response
  is instantaneous, and the arc length and heat distribution do not change
  with CTWD.
- **Two-way coupling as a whole.** The loop behaves as it should
  qualitatively. There is no experimental comparison of the current trace or
  of the bead laid by a weaving torch.
- **Robot presets.** `ur10e` uses the manufacturer's published DH table.
  `generic_6r` is not a model of any product.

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

## Defect map: grid dependence

The defect map (see [the build record page](certification.md)) has no measurement behind it. One
numerical check was made: the share of a 40 x 40 x 12 mm steel block that is marked, at three grids.
Possible porosity falls from 16 % at 3 mm voxels to 2.7 % at 2 mm and 0.6 % at 1.5 mm, so it is not
converged. Possible lack of fusion stays between 24 and 31 %, which is more than sound practice
produces. The map shows where the thermal history is least favourable; the marked share is not a
defect fraction. The acceptance limits on it are therefore off by default.
