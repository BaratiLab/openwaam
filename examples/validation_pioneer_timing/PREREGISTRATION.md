# Benchmark B: frozen settings and evaluation plan

Written 2026-12-05, before any OpenWAAM temperature prediction was compared with a thermocouple trace.

What had been looked at before this was written:
- Data inventory: column names, sampling, arc-on intervals and gaps.
- Summary statistics, including the maximum reading of each thermocouple. These were used only to judge which channels are valid.
- The data providers' own FE probe history, used only to locate TC3 (see README.md).

No model parameter was chosen with reference to any measured temperature.

## Walls
- Primary: M1_30.
- Second and third dwell conditions: M1_60 and M1_240.
- Excluded: M1_90 and M1_120 have recording gaps of 116 s and 179 s during the build, and arc-on detection fails on them. M1_0 has no dwell and is outside the timing question. M2 (ER110SG) is not used, because OpenWAAM has no material entry for it.

## Frozen model inputs
These are as in `pioneer_timing.py` FROZEN:
- Geometry: CAD.
- Process: AML plan.
- Thermal parameters: OpenWAAM defaults, with efficiency 0.8, h_conv 15, h_base 200, built-in ER70S-6 and pool conductivity factor 3.
- Ambient and initial temperature: mean of the first 20 readings of TC1–3.
- TC3 location: taken from the providers' FE model.
- Voxel size: 1 mm primary, 2 mm for grid sensitivity.

## Timing variants
- A: nominal.
- B: measured layer starts.
- C: measured trajectory.
- D: C with measured power, reported as a separate effect.

## Observable and metrics
- Primary sensor: TC3 only, because TC1 and TC2 positions are undocumented. TC1/TC2 are shown for completeness, not scored.
- Time origin: the first arc strike in each record (an arc-on event, not fitted).
- Evaluation window: from the first arc strike to the end of the last layer plus 1200 s.
- Metrics:
  - MAE and RMSE over the full window, at 1 s.
  - Global peak error and time-to-peak error.
  - Per-layer peak error and pre-layer temperature (at each layer's arc strike) error.
  - Mean cooling rate over the first 600 s after the build.
- Uncertainty:
  - Sensor placement: probe offsets of ±2 mm (y, z) and ±10/40 mm (x).
  - Grid: 1 mm against 2 mm.
- Block bootstrap of MAE differences between variants: 100 s blocks.

## Optional calibration
Decided now, before any comparison: if calibration is done, it is of arc efficiency only, on M1_60 variant C. M1_30 and M1_240 are held out. Uncalibrated results are always reported.

## Amendment, 2026-12-05 (after the first 2 mm nominal-timing runs had been compared with TC3)
These runs showed two things:
- The model is about 80–100 K colder than all three thermocouples during the build.
- After the build it cools to ambient in about 15 minutes, while the plate stays near 95 °C.

The probe-offset sensitivity changes the prediction by only a few kelvin. The arc efficiency cannot change the cooling rate after the arc is off. The pre-registered efficiency-only calibration therefore cannot address the discrepancy.

A post-hoc sweep was added and is labelled as such everywhere:
- Fitted parameters: the plate-underside (fixture) coefficient h_base, from {200, 60, 30, 15} W/m²K, and the efficiency, from {0.7, 0.8, 0.9}.
- Grid: 2 mm voxels.
- Fitting data: M1_60 with variant C, scored by TC3 RMSE.
- Held-out evaluation: the selected pair is then run unchanged on M1_30 and M1_240, all four timing variants.

The frozen-default (uncalibrated) results remain the primary result.

## Post-hoc selection, recorded before the held-out runs
- Selected on M1_60, variant C, 2 mm voxels, by TC3 RMSE: efficiency 0.9 with h_base 30 W/m²K.
- RMSE was 13.8 K with this pair, against 71.8 K with the frozen defaults.
- The next best pair was efficiency 0.8 with h_base 15 W/m²K, at 15.6 K.
- This pair is applied unchanged to M1_30 and M1_240, all four variants, 2 mm voxels.
