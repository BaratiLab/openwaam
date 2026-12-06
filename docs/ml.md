# Machine learning (experimental)

This section is separate from the simulation. Nothing in the melt-pool, part-scale, robot or certification code uses it,
and `import openwaam` does not load it. It needs two extra packages:

```bash
pip install "openwaam[ml]"      # scikit-learn and pandas
```

It holds one thing so far: an estimate of single-bead width and height learned from published measurements, with a
step that calibrates it to your own cell.

## The data

`load_beads()` returns 517 single beads from 15 papers and datasets, all wire arc processes (GMAW, CMT, pulsed MIG and
one cold-wire GTAW set). `load_beads(screened=False)` returns all 784 extracted beads from 37 sources, including those
left out of training. `load_sources()` lists every source with its DOI or URL.

| Alloy family | Beads used | Sources |
|---|---|---|
| Stainless (316L, 309L, 410, duplex 2209) | 250 | 7 |
| Carbon and low-alloy steel (mostly ER70S-6) | 215 | 6 |
| Magnesium AZ61 | 19 | 1 |
| Ti-6Al-4V (cold-wire GTAW) | 17 | 1 |
| Aluminium ER4047 | 16 | 1 |

How the beads were screened:

- A bead is used only if its paper gives wire feed, travel speed and wire size.
- The bead's width times height is compared with the wire volume fed per length. The ratio must lie between 0.45 and
  1.05, and a source's median between 0.5 and 1.0. Five sources fail this and are left out; a bead cannot be smaller
  than the wire that made it.
- Multi-layer walls, weaving, overhead beads and plasma-plus-laser beads are left out.

!!! warning "Check a value before you reuse it"
    The tables were extracted from the papers, partly by an automatic page reader. About half were parsed directly from
    PubMed Central; the rest were read once or twice and not compared with the PDFs line by line. One source
    (Uddin 2026) is a preprint.

## The model

```python
from openwaam.ml import BeadModel, load_beads

model = BeadModel().fit(load_beads())
model.predict("ER70S-6", wire_mm=1.2, wfs_m_min=4.0, ts_mm_s=6.0, V=17.8, I=164)
# {'width_mm': ..., 'height_mm': ..., 'in_range': True, 'calibrated': False}
```

Inputs: wire volume per bead length (from wire size, wire feed and travel speed), travel speed, wire size, voltage and
current where known, whether the process is GTAW, and three properties of the alloy group (conductivity, liquidus,
density). The alloy properties are round handbook-level values that rank the groups; they are not a material database.
`in_range` is `False` when the setting lies outside the training data.

It does not predict penetration. The published penetration data is too sparse and too inconsistent between papers.

## How accurate it is

Every number below is a median error on beads the model did not train on.
`examples/ml/calibration_test.py` reproduces the calibration table.

| Situation | Width | Height |
|---|---|---|
| Model trained only on one cell's own beads (four large sources) | 4 % | 6 % |
| A cell the model has never seen, no calibration (12 sources) | 20 % | 13 % |
| The same, calibrated with 3 of the cell's beads | 11 % | 9 % |
| Calibrated with 5 beads | 9 % | 9 % |
| Calibrated with 10 beads | 9 % | 9 % |

What this means:

- **Most of the error on a new cell is an offset.** Things the papers do not report (transfer mode, stand-off, gas, plate
  temperature, how width was measured) shift every bead of a cell by a similar factor.
- **Five beads remove most of it.** More than five adds little.
- **Calibration does not reach the single-cell level.** It corrects the offset, not the trends. Cells that were already
  within 10 to 20 % barely move; cells that were 30 to 50 % off drop to about 8 to 10 %.
- **The worst uncalibrated cases were 54 % for width and 63 % for height.** Do not use the uncalibrated model as a
  pass or fail check.

On the three measured ER70S-6 beads used to validate the melt-pool solver (Elsokaty et al.), a model that never saw
them predicts width to within about 5 % and height to within about 12 %, which is comparable to the solver.

## Calibrating to your cell

Deposit five or more single beads across the settings you plan to use, measure width and height, and pass them in:

```python
import pandas as pd
mine = pd.DataFrame(dict(alloy="ER70S-6", process="GMAW", wire_mm=1.2,
                         wfs_m_min=[3.0, 4.0, 5.0, 6.0, 5.0], ts_mm_s=[5, 5, 8, 8, 11],
                         V=[19, 20, 22, 24, 22], I=[130, 160, 190, 220, 190],
                         width_mm=[...], height_mm=[...]))
model.calibrate(mine)        # one factor for width, one for height
model.predict("ER70S-6", 1.2, 4.5, 6.0)
```

`calibrate(None)` removes the calibration.

## Where it should not be used

- **Titanium, aluminium, magnesium.** One source each. The titanium beads are cold-wire GTAW, where bead shape follows
  arc current more than wire feed, and they say little about GMAW or plasma titanium.
- **Nickel alloys.** None in the training data.
- **Cored wires.** A 5Cr cored-wire set was among the worst predicted.
- **Certification.** The build record's melt-pool checks use the physics solver, not this model.

## What else was tried

- **MeltpoolNet** (Akbari et al. 2022), retrained from its public data, does not transfer to WAAM: its directed-energy
  rows are below 0.5 kW or above 10 kW, so in the WAAM range it returns one constant width.
- **Three input reworks** on this data (alloy properties instead of labels, arc-wire processes only, predicting section
  shape from the wire volume). Alloy properties gave a small gain and are used; the other two did not help.
