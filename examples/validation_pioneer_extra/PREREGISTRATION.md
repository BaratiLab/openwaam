# Settings fixed before the model predictions were computed (2026-12-05)

Three further checks against the PIONEER open WAAM repository (Zenodo 10.5281/zenodo.17608626). Nothing below is tuned to the measurements.

**Order of events, stated honestly.**
1. The measured bow (`metrology_bow.py`) was extracted before the distortion predictions were run, so the analyst knew the measured values. The measured layer heights and the RT results were also known from the earlier survey (`todo/pioneer_extra_validation.md`).
2. Because of this, every model setting is copied unchanged from an earlier, documented OpenWAAM study. Each one is listed here with its source.
3. No setting was changed after the predictions were seen. Every case run is reported.

## Thermal input (all three checks)
- `validation_pioneer_timing/pioneer_timing.py` uses the `FROZEN` dict with:
  - variant A, nominal timing from the AML plan;
  - 2 mm voxels and 32 layers;
  - `--save-fields`.
- It is run for M1_0, M1_30, M1_60, M1_90, M1_120 and M1_240.
- The thermal settings are the frozen defaults: efficiency 0.8 and h_base 200. They are *not* the post-hoc values of Benchmark B. The thermal model is known to run about 80 K cold on the plate thermocouple (Benchmark B).
- The 1 mm grid of the todo plan was replaced by 2 mm because of compute: the machine is shared, and a 1 mm run of M1_240 takes more than 3 h. The grid is stated with every result.

## 1. Distortion: `pioneer_distortion.py`
- **Convention.** Copied from `validation_ding_wall/ding_blind.py`, case `new_longitudinal`:
  - deposit thermal shrinkage from 1273 K to 297 K, along the bead only;
  - plate plastic strain from peak temperature, along the bead only;
  - yield cap on;
  - E 206 GPa, ν 0.29, CTE 1.2e-5 1/K;
  - yield 450 MPa for the deposit and 350 MPa for the plate.
- **Geometry.** CAD: plate 250 × 150 × 12 mm, wall 185 × 5 × 50 mm.
- **Mechanical mesh.** 5 × 2.5 × 2 mm. The 5 mm along the wall replaces Ding's 10 mm so that the 185 mm wall fits.
- **Clamp.**
  - Primary: `corners`, the four bottom-corner regions. Four toe clamps at the plate corners are visible in every Clamping scan.
  - Sensitivity: `bottom`, the Ding setting.
  - Also run: `corners` without the plate zone.
- **Observable.** The edge sagitta: a parabola fitted to the plate-top height 3–10 mm from each long edge, extrapolated to the plate ends (±125 mm). It is computed identically on the scans and on the model.
- **Compared quantities.**
  - The sagitta of each wall.
  - The trend with dwell.
  - The providers' FE distortion results, where they can be read.

## 2. Defect map: `pioneer_defects.py`
- `openwaam.defects.defect_map(fields)` is run with default `DefectCriteria` and `DefectMapCriteria`, on the 2 mm fields.
- **Compared quantities.**
  - The porosity-flagged fraction of the part, and its regions, against the RT accept/reject decisions and the indication counts.
  - Whether the ranking of the walls by flagged porosity matches the measured ranking.
- **Expected outcome, recorded beforehand.** No relation. The RT outcome is not monotonic with dwell, and porosity in mild-steel GMAW is mostly a gas or shielding effect.

## 3. Layer height: `layer_height.py`
- `BeadModel.from_process(Process(...))` is run with the AML process: 131 A, 13.4 V, 4 m/min, 1.2 mm wire, 10 mm/s.
- It uses the default aspect ratio of 3.5 and the default deposition efficiency of 0.98.
- `layer_height_wall(5 mm)` uses the CAD wall width.
- **Compared quantity.** The measured average layer height of each M1 wall.
- **Covariate.** The interpass temperature at the top of the wall at each layer start, taken from the 2 mm thermal fields. It is used only to show the trend; it is not fitted.
