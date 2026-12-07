# 6. Bead size from data

**You start with** process settings. **You end with** an estimate of bead width and height learned from published
measurements, corrected with five beads from your own cell. Script: `examples/tutorials/t6_ml.py` (about 5 seconds).

This uses the separate [machine-learning section](../ml.md): `pip install "openwaam[ml]"`.

## Step 1. Look at the data

```python
from openwaam.ml import load_beads, load_sources

beads = load_beads()        # 517 single beads from 15 papers and datasets
load_sources()              # DOI or URL of each
```

![Bead width and height against the wire volume per bead length, by alloy family](../images/tutorials/t6_data.png)

**What to look at.** Height follows the wire volume closely. Width does not: at the same wire volume, widths differ by
a factor of two between papers. That spread is the difference between cells.

## Step 2. Train and ask for a bead

```python
from openwaam.ml import BeadModel

model = BeadModel().fit(beads)
model.predict("ER70S-6", wire_mm=1.2, wfs_m_min=4.0, ts_mm_s=6.0, V=17.8, I=164)
# {'width_mm': 7.0, 'height_mm': 2.2, 'in_range': True, 'calibrated': False}
```

`in_range` is `False` when the setting is outside the data.

## Step 3. Calibrate to your cell

The tutorial treats one paper as "your cell": the model is trained without it, then given five of its beads.

```python
mine = beads[beads.source == "Subadra 2024"]
model = BeadModel().fit(beads[beads.source != "Subadra 2024"])
factors = model.calibrate(mine.sample(5, random_state=1))      # {'width': 0.65, 'height': 1.21}
```

![Predicted against measured width and height, before and after calibration](../images/tutorials/t6_calibration.png)

Before calibration the model is 53 % off on width for this cell; with five beads it is 7 % off. Height goes from 19 %
to 7 %.

**What to look at.** The orange points sit in a band beside the line: the model has the trend but the wrong level. One
factor per quantity moves the band onto the line. This cell is the largest correction among the sources; the typical
one is from 20 % to 9 % on width.

## What this is good for, and what it is not

- **Good for:** a quick bead size for steel and stainless GMAW or CMT, once calibrated.
- **Not for:** titanium, aluminium, magnesium or nickel alloys (one source each, or none), penetration, or any
  pass-or-fail decision. See [the full account](../ml.md).
