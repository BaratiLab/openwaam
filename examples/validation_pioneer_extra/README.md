# Further PIONEER checks: layer height, plate bow and defect map against dwell

These are three blind checks of OpenWAAM against the PIONEER open WAAM repository (Zenodo, https://doi.org/10.5281/zenodo.17608626, CC BY 4.0; providers AIMEN, Fraunhofer SCAI and EBAMS). They cover the six M1 walls (ER70S-6), with dwells of 0, 30, 60, 90, 120 and 240 s. The process is the same for all of them:
- 131 A, 13.4 V, 4 m/min wire feed, 1.2 mm wire, 10 mm/s travel;
- 32 layers;
- plate 250 × 150 × 12 mm, wall 185 × 5 × 50 mm (CAD).

The settings were fixed before any prediction was computed. `PREREGISTRATION.md` records them, and also states what the analyst already knew at that point.

## Data used (archive MD5s are in `../validation_pioneer_timing/README.md`)

| Archive / file | Used for |
|---|---|
| `5. METROLOGY.zip`: `M1/M1_<d>/M1_<d>_Clamping.stl`, `_Free.stl` (74–94 MB each; triangle edges 0.3 mm median) | plate bow, wall width, wall cross-section |
| `5. METROLOGY/WALLSpecimensMeasurements.xlsx` | measured wall height and average layer height |
| `6. QUALITY_ASSURANCE.zip`: `M1/RT_M1_*.pdf` (AIMEN report 1162926: ISO 17636-1, acceptance ISO 10675-1 level 1, ISO 5817 B) | X-ray accept/reject decision, indication codes, sketches |
| `3. CAE.zip`: `Distortion/M1/M1_{30,60,120}/*.vmap` (CalculiX 2.22) | providers' FE bow, for comparison only |
| `4. PRODUCTION MONITORING.zip` | initial plate temperature; measured wire feed (in `../validation_pioneer_timing/data/`) |

The thermal input comes from `../validation_pioneer_timing/pioneer_timing.py --variant A --voxel 2e-3 --save-fields`. That is nominal timing with the frozen thermal settings (efficiency 0.8, h_base 200), with one run for each wall in `results_fields/`.

## Scripts

| Script | What it does |
|---|---|
| `metrology_bow.py` | Finds the wall, plate and plate top in each scan. It fits a parabola to the plate-top height along strips 3–10 mm from each long edge, and 12–22 mm beside the wall. It reports the sagitta at the plate ends (±125 mm). The sagitta does not depend on how the plate rests or on a rigid tilt. |
| `layer_height.py` | Runs `BeadModel.from_process` and `layer_height_wall` for the AML process. It measures the wall width and cross-section on the Free scans, and the model landing temperature (covariate). |
| `pioneer_distortion.py` | Runs the inherent-strain model with the Ding blind-test settings: along-the-bead strain, a plate zone from peak temperature, and the yield cap. The clamp is either at the corners or on the whole underside. The bow is measured as on the scans. |
| `providers_fe_bow.py` | Measures the same sagitta in the providers' FE results. |
| `pioneer_defects.py` | Runs `openwaam.defects.defect_map` with default thresholds and records the RT results. |
| `make_figure_extra.py` | Makes `results/figure_pioneer_extra.{pdf,svg,png}`. |

## Run
```
python metrology_bow.py --root ".../5. METROLOGY/M1"      # about 4 min
python layer_height.py --root ".../5. METROLOGY"          # about 4 min
python providers_fe_bow.py --root ".../3. CAE/Distortion/M1"
python pioneer_defects.py
python pioneer_distortion.py --walls M1_30 --cases corners   # about 1 h per case on 4 threads
python make_figure_extra.py
```

## Results
See `RESULTS.md`.
