# Results: layer height, plate bow and defect map against dwell (PIONEER M1 walls)

Figure: `results/figure_pioneer_extra.{pdf,svg,png}`.

Inputs and settings:
- Thermal input: 2 mm voxels, nominal timing, frozen thermal settings.
- Every model setting was fixed before the predictions were run (`PREREGISTRATION.md`). The measured values were known to the analyst; that file says so.

## 1. Layer height: the bead model misses the dwell trend; mass is conserved

| Dwell (s) | 0 | 30 | 60 | 90 | 120 | 240 |
|---|---|---|---|---|---|---|
| Layer height, measured (mm) | 1.244 | 1.488 | 1.531 | 1.538 | 1.556 | 1.584 |
| Layer height, bead model (mm), own width 6.23 mm | 1.318 | 1.318 | 1.318 | 1.318 | 1.318 | 1.318 |
| Error (mm) | +0.07 | −0.17 | −0.21 | −0.22 | −0.24 | −0.27 |
| Wall cross-section per layer, scan (mm²) | 8.69 | 8.41 | 8.43 | 8.13 | 8.03 | 8.19 |
| Effective width (cross-section / height), scan (mm) | 6.75 | 5.63 | 5.44 | 5.25 | 5.15 | 5.12 |
| Largest wall width, scan (mm) | 9.2 | 7.3 | 7.9 | 6.6 | 6.7 | 6.3 |
| Landing temperature, model (°C) | 699 | 392 | 307 | 261 | 232 | 195 |

**Model.**
- The bead model gives a 6.23 × 1.78 mm bead with a cross-section of 7.39 mm².
- In a wall that is a layer height of 1.318 mm. With the 5 mm CAD width it would be 1.642 mm.
- The MAE over the six walls is 0.20 mm (13 %).

**Measured trend.** The measured layer height rises by 27 % from 0 s to 240 s, while the effective wall width falls from 6.75 to 5.12 mm. A hotter wall spreads the same metal wider and lower. The bead model has no dependence on interlayer temperature, so it cannot follow this. The model's landing temperature falls monotonically with dwell, from 699 to 195 °C, and ranks the walls in the same order as the measured layer height.

**Mass balance.**
- The scanned cross-section, 8.0–8.7 mm² per layer, is 9–18 % above the model's 7.39 mm².
- The monitoring shows a median wire feed of 4.31–4.45 m/min, against 4.0 m/min planned. At the measured feed the model area would be about 8.1 mm².
- So mass conservation holds within a few per cent, and the plan understates the actual wire feed.

## 2. Plate bow after unclamping: blind prediction about two-thirds of the measured bow; no dwell trend in the model

The scans measure the edge sagitta over the 250 mm plate length (ends up, positive). The residual of the fitted parabola is 0.02–0.10 mm RMS, and the two edges differ by at most 0.06 mm (Free) or 0.13 mm (Clamping).

| Dwell (s) | 0 | 30 | 60 | 90 | 120 | 240 |
|---|---|---|---|---|---|---|
| Measured, free (mm) | 1.06 | 1.40 | 1.16 | 1.62 | 1.78 | 1.55 |
| Measured, in fixture (mm) | 1.04 | 1.32 | 1.14 | 1.56 | 1.71 | 1.47 |
| OpenWAAM, corner clamps (mm) | 0.92 | 0.93 | 0.93 | 0.93 | 0.93 | 0.93 |
| Ratio, model / measured | 0.87 | 0.66 | 0.80 | 0.57 | 0.52 | 0.60 |
| OpenWAAM, underside held (mm) | | 0.40 | | | | |
| Providers' FE, final state (mm) | | 0.00 | 0.00 | | 0.00 | |

**Measured bow.** It is 1.06–1.78 mm, mean 1.43 mm, and it does not rise monotonically with dwell. The scans taken in the fixture show almost the same bow, 0.02–0.08 mm less. So the four corner toe clamps hardly restrained the plate, or had already been loosened when the fixture scan was taken. This is not documented.

**Blind prediction with corner clamps.**
- It gives 0.92–0.93 mm for every wall: 52–87 % of the measured bow, 65 % of the mean.
- This falls on the same side, and by a similar amount, as the not-blind 75 % on the Ding wall.
- The model reproduces no dependence on dwell. The plate zone is wider and deeper at 0 s dwell (19 × 12 mm against 4 × 6 mm), but the yield cap makes the result insensitive to it.
- With the whole underside held during the build (the Ding setting) the bow is 0.40 mm. The clamp assumption is therefore worth a factor of 2.3, and the fixture is not documented.
- Without the plate zone (M1_30, corner clamps) the bow is 0.89 mm, against 0.93 mm with it. The prediction comes almost entirely from the wall's own shrinkage.

**Providers' FE results.** They keep the plate fixed through cooling; the vertical displacement of the plate top is below 0.01 mm. There is no release step, so they cannot be compared with the free bow.

## 3. Defect map against X-ray: negative

| Wall | RT result (indications) | Flagged porosity, 2 mm | Flagged lack of fusion, 2 mm | Median cooling rate below solidus (K/s) |
|---|---|---|---|---|
| M1_0 | rejected (2 porosity, 3 grouped porosity; a band along one long edge) | 1.9 % | 15.8 % | 345 |
| M1_30 | accepted (none) | 5.7 % | 34.0 % | 614 |
| M1_60 | accepted (2) | 8.6 % | 34.2 % | 691 |
| M1_90 | accepted (2) | 12.9 % | 34.2 % | 790 |
| M1_120 | accepted (2) | 17.2 % | 34.2 % | 921 |
| M1_240 | rejected (2, 3) | 26.2 % | 34.2 % | 921 |

**Porosity.**
- Every flagged porosity region is attributed to gas entrapment. That means fast freezing: the cooling rate just below the solidus passes 800 K/s, while vaporisation stays below threshold (peak/T_boil ≤ 0.80).
- The flagged fraction therefore rises with dwell, as the wall freezes faster.
- The radiographs do not follow dwell. The worst wall, M1_0 with no dwell, is the one the map flags least, and the band of porosity seen on its film is not flagged.
- The flagged volumes, 2–26 % of the wall, are orders of magnitude above the few pores on the films.
- As recorded beforehand, porosity in these mild-steel walls is most likely a gas or shielding effect that the thermal history does not carry.

**Lack of fusion.**
- 16–34 % of every wall is flagged, mostly the centre column of voxels for its whole height.
- No radiograph shows lack of fusion (code 11).
- At 2 mm the wall is 2–3 voxels wide, and the next bead does not take the centre column back to its solidus in the model. This is a false positive tied to the grid. Confirmed on 1 mm voxels for M1_30: 2.3 % flagged for lack of fusion (34.0 % at 2 mm) and 2.1 % for porosity (5.7 % at 2 mm). The RT result for this wall is accepted, with no indications. Files: `results/defect_map_M1_30_1mm.{json,png}`.

## What this changes
- **Bead model.** Valid to about 15 % for the layer height of a cool wall (dwell ≥ 30 s here). It has no interlayer-temperature effect, which is worth 27 % between 0 s and 240 s dwell in this set.
- **Distortion.** The along-the-bead setting, chosen on the Ding wall, under-predicts a second, independent set of straight walls by about a third, blind. It is sensitive to the assumed fixture by a factor of about 2. It does not resolve dwell.
- **Defect map.** At its default thresholds, porosity does not predict RT outcome on these walls. Lack of fusion gives false positives at 2 mm. It remains an uncalibrated screening map.

## 0.13: changes made after these results (not blind)

**Layer height** (`layer_height_interlayer.py`, `results/layer_height_interlayer.{csv,json}`).
- The bead width is scaled by sqrt((T_s − T_ref)/(T_s − T)), with T the model landing temperature. The exponent is Rosenthal's, not fitted.
- One wall width is calibrated, on M1_60: 5.36 mm.

| Dwell (s) | 0 | 30 | 60 (ref.) | 90 | 120 | 240 |
|---|---|---|---|---|---|---|
| Measured (mm) | 1.244 | 1.488 | 1.531 | 1.538 | 1.556 | 1.584 |
| 0.12 (mm) | 1.318 | 1.318 | 1.318 | 1.318 | 1.318 | 1.318 |
| 0.13, ref. M1_60 (mm) | 1.248 | 1.474 | 1.531 | 1.561 | 1.579 | 1.603 |

- Held-out MAE is 0.016 mm (0.19 mm for 0.12); the largest error is 0.023 mm. Leave-one-out MAE is 0.014 mm.
- All six walls were known before the form was chosen.

**Defect map** (`pioneer_defects.py` rerun on 0.13 defaults; 0.12 outputs in `results/v0.12/`).

| Wall | RT | Lack of fusion 0.12 → 0.13, 2 mm | Porosity 0.12 → 0.13 |
|---|---|---|---|
| M1_0 | rejected | 15.8 → 3.3 % | 1.9 → 0 % |
| M1_30 | accepted | 34.0 → 6.1 % (1 mm: 2.3 → 1.9 %) | 5.7 → 0 % (1 mm: 2.1 → 0 %) |
| M1_60 | accepted | 34.2 → 7.9 % | 8.6 → 0 % |
| M1_90 | accepted | 34.2 → 10.2 % | 12.9 → 0 % |
| M1_120 | accepted | 34.2 → 13.0 % | 17.2 → 0 % |
| M1_240 | rejected | 34.2 → 16.5 % | 26.2 → 0 % |

**Verdict.**
- The false positives fall a long way, but lack of fusion is still flagged where the films show none, and it rises with dwell.
- 2 mm and 1 mm still disagree on M1_30 (6.1 % against 1.9 %).
- Porosity is now never flagged, so the map misses both rejected walls. Shielding-gas porosity is outside the thermal history.

**Bow: not changed.** A scale factor fitted to these walls would hide the real problem, which is the undocumented fixture.
