# Reproduce the OpenWAAM paper analyses

Run these commands from the repository root in a fresh Python environment.
The analysis uses the saved results in this checkout. No separate manuscript
checkout, raw data download, GPU or LaTeX installation is needed.

```sh
python -m pip install -e . "pandas>=2" pytest
python examples/paper_reproduction/reproduce.py
```

The first run compiles numerical kernels with Numba. To rebuild only the
saved-result analyses, add `--skip-verification`. Use `--output PATH` to
write elsewhere. The default is `examples/paper_reproduction/out/`.
The script replaces its own output files on subsequent runs.

| Output | Source and checks |
| --- | --- |
| `summary.json` | Checks the three-profile selections and summarizes the post hoc and earlier campaign errors separately. |
| `figures/selected_tc3.pdf` | Aligns the selected model traces with 1 Hz measurements from first arc strike through 1,200 s after the last pass. Checks all six errors and the mean. |
| `figures/selected_geometry.pdf` | Compares steel wall heights and single-bead widths and heights with measurements. |
| `figures/prospective.pdf` | Plots the timing, steel transfer, fragment recycling and impeller comparisons from the 0.14 campaign. |
| `figures/verification.pdf`, `tables/verif.json` | Runs the Laplace pressure, conduction, moving heat source and released strip cases. Checks the numerical errors against the archived values. |
| `tables/*.tex` | Rebuilds and checks 24 LaTeX tables against reference SHA-256 hashes. The grid table is separate from the discussion text. |

The four verification cases use the solver in this checkout, including the
legacy part-scale configuration. Figures can differ slightly in typography
with the installed fonts and Matplotlib version. The verification plot uses
Inter when available and falls back to DejaVu Sans.

## How to interpret the results

The selected thermal profile minimizes the mean of six whole-record MAEs at
the virtual probe V. It gives 12.33 K with equal weight per wall. The figure
script checks this mean using the traces before rounding each wall's MAE.
The 60 s wall anchors the layer-height calculation. The other five walls give
a height MAE of 0.024 mm. All six temperature histories were available for
profile selection.

The three post hoc profiles are documented in [tools/profiles](../../tools/profiles).
For each bead, selection minimizes the sum of absolute relative errors in width
and height. The lower-feed comparison minimizes current MAE, and the aluminum
wall comparison minimizes the absolute error in the width ratio. The impeller
cases minimize the energy fraction removed by evaporation and the boiling cap.
There are no measured impeller peaks.

The [campaign protocol](../revision_2026/PREREGISTRATION_REVISION.md) and
[scored results](../revision_2026/) describe the earlier tests. Two timing
walls (30 and 240 s) had been seen previously. The strict M2 height result
uses no M2 fit. The one-point variant uses the measured M2 height at 60 s
and scores the remaining five walls.

## Inputs and scope

- [data/posthoc](data/posthoc) includes the comparison export from
  [posthoc_report.py](../../tools/posthoc_report.py), six finer-grid bead
  results, a grid summary and the selected simulated temperature traces.
  Trace times are seconds relative to first ignition and model temperatures
  are in kelvin. The wall events and measured temperatures come from
  [data_v2](../revision_2026/pioneer_thermal/data_v2).
- [data/historical](data/historical) contains the configuration defaults from
  tag `campaign-0.14.0`, the reference errors and saved demonstration
  summaries. To inspect the original defaults, run
  [export_defaults.py](scripts/export_defaults.py) with the tagged checkout
  on `PYTHONPATH`. The export checks the version before printing JSON.
- The historical 3 mm impeller comparison, tuning log, cost breakdown and
  sweep cooling rates are preserved at the precision printed in the tables.
  Rebuilding those rows checks the formatting of the archived values.
  Independent recalculation would require the original full-precision run
  files. The other demonstration data come from saved simulation summaries.
- The command does not rerun the production campaign or generate hand-written
  manuscript tables. Other studies have their own scripts under
  [examples](../), including [PIONEER timing](../validation_pioneer_timing/),
  [bead geometry](../validation_beads/) and [arc current](../validation_holscher_ctwd/).
  Some require the original third-party data.

## Attribution

The repository license covers the analysis code. The original data retain
their respective terms. The added comparison files contain model outputs
and summary quantities. They omit raw waveform files, scans and workbooks.

- AIMEN, Fraunhofer SCAI and EBAMS, [PIONEER Wire-arc Additive Manufacturing Open Repository](https://doi.org/10.5281/zenodo.17608626), CC BY 4.0. We use processed TC3 histories, dwell times, geometry measurements and radiograph classifications.
- Hölscher, Maier and Hassel, [Contact-Tube-to-Working-Distance Slopes](https://doi.org/10.25835/0011019), CC BY-SA 3.0. The lower-feed current comparison reports aggregate errors.
- Dellarre and colleagues, [aluminum wall dataset](https://doi.org/10.57745/7HF7KG), CC BY-NC 4.0. The comparison uses aggregate width and height ratios. See the [measurement study](https://doi.org/10.1007/s00170-023-11587-8).
- Elsokaty and colleagues, [ER70S-6 bead measurements](https://doi.org/10.3390/jmmp7010003), CC BY 4.0. The comparison uses the three reported bead dimensions and uncertainties.
- Ding and colleagues, [thermal and mechanical wall benchmark](https://doi.org/10.1016/j.commatsci.2011.06.023), with [NAFEMS supplementary data](https://www.nafems.org/publications/resource_center/knowledge-base-manwg-waam/). The campaign tables use the scored results already in this repository.
