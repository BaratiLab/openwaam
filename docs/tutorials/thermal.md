# 3. Simulate the build

**You start with** the plan from tutorial 2. **You end with** the temperature history of every voxel of the part.
Script: `examples/tutorials/t3_thermal.py` (about 2 minutes).

## Step 1. Run the thermal model

```python
from openwaam.workflow import plan_build, thermal_history

plan = plan_build(part, process, arm="abb_irb2600")
model = thermal_history(plan, "ER70S-6", voxel=3e-3, interpass_temperature=473.15)   # wait for 200 °C
print(model.summary())
```

The model lays the metal voxel by voxel along the robot's own motion and solves heat conduction, with losses to the
air and the plate. `interpass_temperature` makes it wait before each layer until the part has cooled to that
temperature.

For the hub: the build takes 132 minutes, of which 68 are spent waiting between layers.

## Step 2. Read the waits

![Wait before each layer, and the temperature when the next layer starts](../images/tutorials/t3_interpass.png)

**What to look at.** The wait grows over the flange layers (more metal, more heat), drops when the narrower hub starts,
then climbs again as the hub gets taller and further from the plate that cools it. Every layer starts at the 200 °C
limit. These waits are written into the G-code if you export it after the run.

## Step 3. Look inside the part

```python
f = model.fields()      # peak_temperature, layer, landing_temperature, cooling_rate, time_liquid, ...
```

![Peak temperature, layer number and the temperature of the metal a bead lands on](../images/tutorials/t3_maps.png)

Each map is a vertical cut through the axis. The right-hand one matters most for fusion: a bead that lands on cold
metal may not fuse to it.

## Step 4. Follow the build in time

![Hottest metal and molten volume through the build](../images/tutorials/t3_history.png)

Each spike is a layer; each gap is a wait.

## What this is good for, and what it is not

- **Good for:** build time including waits, where heat accumulates, cooling times, inputs to the defect map.
- **Not to be read literally:** the peak temperatures. A 3 mm voxel cannot resolve the pool, and the model overheats
  it (here up to 3475 °C, above the boiling point of steel). The [melt-pool model](bead.md) is the one that
  resolves the pool.

Next: [defects and distortion](defects.md).
