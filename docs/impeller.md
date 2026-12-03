# Worked example: an impeller

A centrifugal compressor wheel, 200 mm across, taken from a parametric model to a
robot program, a thermal history of the whole build and an animation. The scripts
are in `examples/impeller/`.

<video controls width="100%" src="images/openwaam_impeller_build.mp4"></video>

## The part

`openwaam.parts.Impeller` describes the wheel by its meridional shape (hub curve,
shroud curve, bore) and its blades (count, backsweep, lean). It writes an STL mesh
and slices itself into planar layers.

![model](images/impeller_model.png)
![drawing](images/impeller_drawing.png)

```python
from openwaam import Process
from openwaam.parts import Impeller
from openwaam.robot import BeadModel, Toolpath

proc = Process(current=140, voltage=18, efficiency=0.75, wire_feed_speed=0.06,
               wire_diameter=0.0012, travel_speed=0.006)
bead = BeadModel.from_process(proc)
lh, step = bead.layer_height_multibead, bead.step_over
imp = Impeller(height=36 * lh, blade_thickness=step)
tp = Toolpath.from_contours(imp.layers(lh, step), lh, proc.travel_speed, bead, bead_width=step)
```

Every layer is concentric rings that fill the hub, then one bead per blade. The
blades are one bead thick. Because the hub and the shroud both shrink with height,
each layer rests on the one below; the only overhang is the blade lean, 22 degrees
from vertical at the rim.

## The robot

![plan](images/impeller_plan.png)

| | |
|---|---|
| Layers | 36 at 1.97 mm |
| Bead length | 68.5 m |
| Wire deposited | 760 cm3, 3.19 kg (the model is 718 cm3) |
| Path points solved for the IRB 2600 | 83,874, all reachable |
| Closest approach to a joint limit | 46 degrees |
| Highest joint speed | 5 % of the limit |

`plan.py` also writes `impeller.mod` (RAPID), `impeller.gcode` and a joint-angle
CSV. The torch stays vertical and the part does not move: there is no positioner
in this plan.

## Thermal history

The part-scale model runs the whole build on 2.5 mm voxels. Before each layer the
torch waits until the point where the arc will strike is below 200 C
(`ThermalConfig(interpass_temperature=473.15)`).

![summary](images/impeller_summary.png)

| | |
|---|---|
| Build time | 4 h 18 min |
| Arc on | 3 h 10 min |
| Waiting for the interpass temperature | 55 min |
| Arc energy | 6.0 kWh |
| Mean part temperature when a layer starts | 120 to 190 C in the first dozen layers, falling to about 80 C at the top |

Two things to take from it. The wait before a layer is not constant (none to about
140 s), and the part as a whole cools through the build as the hub narrows and the
blades take over. And the blades cool fast between layers, but a point in the hub core
is taken back above 500 C some sixteen times after it is laid, by the neighbouring
rings and by the layers above it.

## What this is not

- Nothing here is compared with a real build.
- The liquid conductivity is tripled to stand in for convection in the pool,
  which this model does not resolve. Without it the pool overheats.
- Distortion and residual stress are not computed for this part.
- The robot was checked for reach, joint limits and joint speed. Collision
  between the torch and the part was not checked.
- The RAPID program written by `plan.py` holds the fixed dwells only. `run_part` and `openwaam run`
  write the waits the thermal model computes into the programs. None has been run on a controller.
