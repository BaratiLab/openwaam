# 4. Defects and distortion

**You start with** the thermal run from tutorial 3. **You end with** a map of where defects may form and an estimate
of how the part bends. Script: `examples/tutorials/t4_defects.py` (about 3 minutes).

## Step 1. Make the defect map

```python
from openwaam.defects import criteria_for, defect_map

dm = defect_map(model.fields(), criteria_for("ER70S-6"))
print(dm.summary())
dm.plot("defect_map.png")
dm.regions_csv("defect_regions.csv")        # one row per connected region
```

![Three cuts through the part with possible lack of fusion in orange and possible porosity in blue](../images/tutorials/t4_defect_map.png)

Every voxel is marked as no indication, possible lack of fusion, possible porosity, or both. Connected voxels are
grouped into regions with a size, a position, the layers they span and a cause.

**What to look at.**

- **Orange at the very bottom:** the first layer lands on a cold plate. The model marks 3.5 % of the part as possible
  lack of fusion, nearly all of it there. Preheating the plate is the usual remedy.
- **Blue columns:** voxels the model heated above the boiling point. It marks 21 % of the part.

!!! warning "The blue is mostly the model, not the part"
    Possible porosity follows the peak temperature, and the part-scale model overheats its pool (tutorial 3). Read the
    blue as "hottest tracks", not as a porosity prediction. The thresholds are not calibrated against sectioned
    builds, and the marked share changes with the voxel size.

## Step 2. See the two risks as numbers

```python
dm.lof          # 0 to 1 for every voxel
dm.porosity
```

![Risk of lack of fusion and risk of porosity on a vertical cut](../images/tutorials/t4_risks.png)

## Step 3. Estimate distortion

```python
from openwaam.partscale import estimate_distortion

d = estimate_distortion(model, setting="block", clamp="bottom", release=True)
print(d["max_displacement"], d["substrate_bow"], d["confidence"])
```

`setting` picks a calibration: `"wall"` for long single-bead walls, `"block"` for solid multi-bead sections like this
one, `"isotropic"` for anything else.

![The released part with displacements magnified, and the bow of the plate](../images/tutorials/t4_distortion.png)

For the hub: 0.43 mm largest displacement and 0.35 mm of plate bow after the clamps are released. The plate dishes
upward at its corners because the metal above it has shrunk.

## What this is good for, and what it is not

- **Good for:** finding the cold first layer, comparing two schedules or two alloys, an order of magnitude for
  distortion. The function returns its own confidence statement.
- **Not for:** accepting or rejecting a part. The distortion setting was calibrated on an 80 mm block and is within
  8 to 37 % there; on other shapes it is an order of magnitude.

Next: [a build record, and the cost](certify.md).
