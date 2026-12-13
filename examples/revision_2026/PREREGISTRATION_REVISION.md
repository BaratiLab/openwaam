# Revision 2026: preregistration of the PIONEER thermal, timing and layer-height analyses

Written 2026-12-09, before any of the analyses below compared a revised prediction with a held-out measurement. Plan: `plan/make_better_plan_dec8_2026.md`, phases A–I.

This file, the scripts it names, and the processed inputs in `pioneer_thermal/data_v2/` are frozen by the git commit that adds this file. Any later change is recorded in §8 (amendment log) in a separate commit that is made before the affected runs are evaluated.

- **Code base:** OpenWAAM 0.14.0, parent commit `58038dd`.
- **Environment:** Python 3.11.14, NumPy 2.4.6, Numba 0.68.1.
- **Hardware:** AMD Ryzen Threadripper PRO 5975WX (32 cores / 64 threads), 503 GB RAM.

## 0. What had been seen before this was written (disclosure)

### M1 (ER70S-6)

**Thermocouple data seen in earlier work (v1, `examples/validation_pioneer_timing`, 2026-12-05):**
- M1_30, M1_60 and M1_240 TC3 traces were compared with earlier model runs.
- There was a post-hoc (η, h_base) fit on M1_60, which selected η = 0.9 and h_base = 30.
- Those three walls are therefore **not naive**.

**M1_0, M1_90 and M1_120:**
- Their thermocouple traces have not been compared with any model in earlier work or in this revision.
- v1 excluded them because its arc detection failed (see §1).
- In this revision, only the count of 1 s bins that contain a raw sample was read.

**Layer heights:** all six M1 layer heights were seen when the temperature-dependent width law was developed. M1 is development data for that law.

**M1_60 smoke test (2026-12-09):**
- One run of M1_60 (variant C, η = 0.8, h_base = 30) was scored with `metrics.py` while the code was being tested.
- Scores: J = 23.4 at V and 12.9 at S.
- M1_60 is the calibration wall, so this does not touch held-out data.

### M2 (ER110SG)

**Inputs used:** process plans (AML), monitoring timing, thermocouple health and the first-bin initial temperature.

**Geometry:**
- No M2 geometry or metrology value has been read in this revision.
- The M2 metrology STLs and macrographs are sealed in `datasets/pioneer_waam/holdout_sealed_m2/SEAL_MANIFEST.json` (sha256 `84f4dfef…5d95`) by CRC-32.

**Pre-existing exposure:**
- The manual-measurement workbook `5. METROLOGY/WALLSpecimensMeasurements.xlsx` was extracted to disk in earlier work. Its M2 rows are therefore physically readable.
- Earlier scripts read only its `M1_*` rows.
- Its sha256 is pinned in the seal manifest. The reveal script refuses to run if it differs.

## 1. Data preparation (phase A)

`pioneer_thermal/prep_pioneer_v2.py` replaces v1 for this revision. v1 is kept unchanged.

### Arc-on rule

**Why v1 failed on three walls:**
- On M1_0, M1_90 and M1_120 the logger holds the last electrical value while the arc is off, and the current never falls to zero.
- v1's rule (I > 20 A) therefore found 27 merged "layers".
- The v1 statement that these walls have mid-build recording gaps is wrong. The 116 s and 179 s logging pauses occur at t ≈ 5853 s and 7054 s, after the build ends (3513 s and 4455 s) and after the 1200 s evaluation window.

**The v2 rule:** an arc is on during a run with 8 < TCP_SPEED < 12 mm/s lasting more than 10 s, with live current (at least 3 distinct values).

**Results:**
- All six walls give 32 layers with 18.4–18.5 s arcs.
- Gaps are 4.0, 34.0, 64.0, 94.0, 124.3 and 244.3 s.
- No logging pause > 5 s occurs inside any evaluation window.
- On M1_30, M1_60 and M1_240 the arc times agree with v1 within 0.16 s (on) and 0.19 s (off).

### Thermocouples

- No interpolation: each 1 s bin holds the mean of the raw samples in it, or NaN if there are none.
- Bins with a sample: 3986/3992, 6112/6140, 5575/5585, 5855/5969, 7056/7233 and 9640/9640 (M1_0 … M1_240).

### Processed-file sha256

The sha256 of all 18 files is in `pioneer_thermal/data_v2/SHA256SUMS`, which this commit freezes.

### Thermocouple mappings (both recorded as probes in every run)

**V, the provider FE virtual probe `probe_T_basePlate_T3`:**
- x = mid-length, y = 10 mm, z = −10 mm.
- Reproduces the provider's M1_30 probe history with RMS 0.000 K.

**S, the Tannous et al. (2026) surface position:**
- x = mid-length, y = 5 mm (M1) or 7.5 mm (M2).
- z = 0⁻: the top substrate cell, because a point at z = 0 falls in the first deposit row.
- The probe reads the cell that contains the point. At 2 mm the resolved centres are V (92.2, 10.0, −10.2) mm and S (92.2, 6.0, −0.8) mm.

**Not documented and not claimed:**
- Neither mapping is claimed to be the true one.
- The longitudinal position and the TC1–3 channel identity are undocumented.
- TC3 is scored. TC1 and TC2 are not.

**Probe offsets recorded for sensitivity:**
- V: y ± 2 mm, x ± 10 mm, z ± 2 mm.
- S: y ± 2 mm, x ± 10 mm.

## 2. Phase B: calibration on M1_60 only

**Model:**
- `run_thermal.py` BASE: CAD geometry 185 × 5 × 50 mm, layer height = CAD height / layer count.
- Built-in ER70S-6, h_conv = 15, pool conductivity factor 3.
- Initial temperature: mean of the first 20 raw TC1–3 samples.
- Process plan: 131 A, 13.4 V, 4 m/min, 10 mm/s.

**Calibration run:** M1_60, timing C, 2 mm voxels.

**Coarse grid:**
- η ∈ {0.50, 0.60, 0.70, 0.80, 0.90}.
- h_base ∈ {10, 20, 30, 50, 75, 100, 150, 200} W m⁻² K⁻¹.
- 40 runs, each scored at both V and S.

**Objective:**
- J = (MAE_peak + MAE_pre + RMSE_cool) / σ, with σ = 2.2 K for every term (the class-2 type-K tolerance; channel 4's 1372 °C open-circuit reading identifies type K).
- The weights are equal.
- Definitions are in `metrics.py`.

**Local refinement:**
- Take the three best coarse pairs for each mapping.
- Around each, evaluate the 3 × 3 neighbourhood η ± 0.025, h ± Δh, with Δh = 5 (h ≤ 30), 10 (30 < h ≤ 100) or 25 (h > 100).
- Keep 0.45 ≤ η ≤ 0.95 and h ≥ 5.
- Duplicates are removed (`campaign.py local`).

**Selection:**
- For each mapping, choose the argmin of J over every evaluated point.
- The result is written to `results/frozen_params.json` and committed before any held-out run.

**Identifiability (gate B):**
- Report the near-optimal set J ≤ 1.10 J_min and plot J(η, h).
- Non-identifiability is called *pathological* if the near-optimal set spans the whole coarse η range (0.50 to 0.90).
- In that case the argmin is still frozen, but the gate is reported as failed and the thermal conclusions are stated as conditional on the compensating pair.

## 3. Phase C: held-out timing study

**Held-out walls:** M1_0, M1_30, M1_90, M1_120 and M1_240, every variant A/B/C/D.
- Each mapping uses its own frozen (η, h_base).
- If V and S freeze the same pair, one run serves both.

**Grids:**
- 2 mm is primary (the calibration grid).
- 1 mm repeats of all four variants on M1_30 and M1_240 serve as the grid check.

**Metrics (`metrics.py`, frozen):**

*Per-layer windows:* each series uses its own layer times.
- Peak of layer k: maximum over [start_k, start_{k+1}). The last layer uses [start_K, end_K + 120 s).
- Pre-layer for k = 2…K: mean over [start_k − 3 s, start_k), measured bins only.

*Cooling:* time since each series' own last arc-off, (0, 1200] s.

*Whole record:* on the first-strike clock over [0, measured build end + 1200 s]. Reported quantities:
- MAE
- bias
- bias-removed RMSE
- maximum absolute error
- cooling time constant (log-linear fit from 60 s onward)

**Statistics:**
- Paired per-layer differences of absolute error for A−B, B−C, A−C and C−D.
- 95% percentile bootstrap over layers: 2000 resamples, seed 0.
- No time-sample bootstrap is used as an effective sample size.

**Decision rules (per mapping, held-out walls, 2 mm):**
1. *Full trajectory replay is materially beneficial* only if C reduces MAE_peak or MAE_pre relative to A by **≥ 5 K and ≥ 20 %** on **≥ 2** held-out walls.
2. *B and C are equivalent* on a wall if |MAE_B − MAE_C| < **2 K** for both MAE_peak and MAE_pre. The count of equivalent walls is reported.
3. Interpretation:
   - The timing hierarchy *survives the sensor mapping* if rules 1 and 2 give the same verdict at V and at S.
   - Otherwise the result is that sensor position and fixture calibration dominate the apparent value of robot replay.

D (measured power) is reported as a separate, non-timing effect.

## 4. Phase D: M2 frozen layer-height transfer (`pioneer_thermal/m2_layer_height.py`)

**Observable:**
- The average layer height in the providers' manual-measurement workbook (wall height / layers). This is the same observable the M1 law was developed on.
- No STL-based height is used in this revision.

**M2 thermal model:** the same frozen-default settings that produced the M1 landing temperatures.
- η = 0.8, h_base = 200, nominal timing A, 2 mm.
- Process plan: 137 A, 14.1 V, 4 m/min, 1.2 mm, 10 mm/s.
- 27 layers, CAD height / 27.
- Initial temperature: mean of TC1–3 in the first 1 s bin.

**M2_90:**
- It has no AML file.
- Its process is taken to be identical to the five sibling AMLs, which are identical except for the dwell.
- This is an assumption. Results are also reported without M2_90.

**ER110SG thermophysical properties: declared proxy.**
- OpenWAAM ships no ER110SG table.
- The PIONEER material files give chemistry and mechanical properties only (Union X 85, Mn4Ni1.5CrMo).
- The built-in ER70S-6 table, including T_solidus = 1750 K, is used unchanged as a proxy.
- Pre-specified sensitivity: all conductivities × 0.8 (tag `_k0.8`), to reflect the lower conductivity of Ni–Cr–Mo low-alloy steels. It is reported but does not decide success.

**Landing temperature:**
- Extracted by the unchanged M1 function `layer_height.landing`: central 100 mm, layers 2…n, mean over the wall.
- Check: the revision runner reproduces the M1_60 value used by the law (306.830 °C) exactly.

**Models:**

| Model | Uses temperature | Fitted to M2 |
|---|---|---|
| const_default | no | no |
| const_cad | no | no |
| Tlaw_strict | yes | no |
| Tlaw_1pt | yes | M2_60 only |

- **const_default:** `layer_height_wall()` with the bead's own width (v0.12 default).
- **const_cad:** the CAD width, 5 mm.
- **Tlaw_strict:**
  - w_ref = 5.361826542 mm, held at T_ref = 306.830 °C.
  - Width scaled by √((Ts − T_ref)/(Ts − T)).
  - Exponent ½, Ts = 1750 K.
- **Tlaw_1pt:** w_ref and T_ref are re-anchored on M2_60's measured layer height and model landing temperature, then scored on the other five walls.

**Order:**
1. Run `campaign.py m2`.
2. Run `m2_layer_height.py predict`, which writes `results_m2/predictions_m2.csv` and its sha256.
3. Commit the predictions.
4. Run `datasets/_scripts/pioneer_m2_reveal_holdout.py --prereg <this file>`. It checks that this file is committed and clean, and re-verifies every sealed CRC and the workbook sha256.
5. Run `m2_layer_height.py evaluate`. It checks the prediction hash.

**Success criteria:**
- **Strict:** |error| below const_default on **≥ 5 of 6** walls (4 of 5 if a wall's measurement is missing) **and** a pooled MAE reduction of **≥ 25 %**.
- **One-point:** a pooled held-out (5-wall) MAE reduction of **≥ 50 %** versus const_default.

**Interpretation (from the plan):**
- If the strict test fails but the one-point test succeeds, claim transfer of the functional dependence, not of the absolute width.
- If both fail, report that the M1 relationship does not transfer.

**Pre-specified secondary analysis (after phase B):**
- Recompute T_ref on M1_60 with each mapping's frozen (η, h_base).
- Refit w_ref on M1_60's measured layer height (M1 data only).
- Recompute the M2 landing temperatures with the same parameters and predict again.
- This is reported as a sensitivity, not as the primary test.

## 5. Phases E–H: prospective criteria (implementation details are added by amendment before each phase runs)

### Phase E: melt-pool grid and recycling study

**Runs:**
- The three Elsokaty beads with current defaults at Δx = 0.400, 0.300 and 0.225 mm.
- Benchmark one 0.225 mm run first.

**Reported quantities:**
- width, height, penetration and section area
- percentage of fed volume recycled at least once
- number and total volume of recycled fragments
- maximum liquid velocity
- metal-volume balance

**GCI:** applied to width and height only where the sequence is monotonic. Otherwise the raw sequence is shown.

**Recycling ablation:** none versus current, at the medium and fine grids.

**Criterion:** absolute bead width and height are presented as quantitatively validated only if the medium-to-fine change is **< 5 %** and smaller than the quoted experimental uncertainty.

### Phase F: arm/current/controller factorial

**Cases:** R0–R4 at 0.4 mm, plus R5/R6 optional. R0 and R4 are repeated at 0.3 and 0.225 mm.

**Criterion:** a geometry difference is called physically meaningful only if |coupled − reference| exceeds the numerical uncertainty from phase E or from the R0/R4 grid repeats.

### Phase G: Ding/NAFEMS mechanical boundary-condition ablation

**Boundary conditions:**
- whole underside
- discrete clamps
- corners only
- release after the build

The thermal history is the same for all.

**Rule:** if no realistic boundary condition improves bow and stress agreement, mechanics is reported as screening-level only.

### Phase H: impeller thermal robustness

**Matrix:**
- Alloys: 316L, Ti-6Al-4V and IN718.
- Power multiplier: 0.85, 1.00 or 1.15.
- h_fixture: 30, 100 or 200.
- 2.5 mm grid, plus one 2.0 mm check.
- Interpass threshold 200 °C.

**Criterion:** the ordering t_wait(718) > t_wait(Ti) > t_wait(316L) is called robust only if it holds in **≥ 8 of 9** uncertainty combinations.

## 6. Leakage controls

- **Inputs and targets are separated.** M2 geometry stays sealed until step 4 of §4, and the reveal is gated on this commit. Predictions are committed before the reveal.
- **Independent datasets are not used for calibration.** The datasets acquired 2026-12-09 (GT, CMU, Dellarre, SRP, Stolt and others) are not used in phases B–D.
- **Selections are committed before the runs that depend on them.** Each frozen-parameter file and each amendment is committed before the runs that depend on it.

## 7. Result-status labels used in the paper

| Item | Status |
|---|---|
| M1_60 runs | `calibration` |
| M1_0, M1_90, M1_120 | `held-out` |
| M1_30, M1_240 | `held-out (previously seen)`, reported separately as well as pooled |
| M2 strict test | `held-out` |
| M2 one-point test | `held-out` (M2_60 is `calibration`) |
| Probe offsets, conductivity × 0.8, 1 mm repeats | `sensitivity` |

## 8. Amendment log

(1) 2026-12-09 — Phase B result frozen (no change to any rule). The 64-point calibration on M1_60 (variant C, 2 mm; 40-point coarse grid + local refinement, exactly as in §2) gave the parameters in `pioneer_thermal/results/frozen_params.json` (sha256 8ac25041e17fe3be9aaf9bab3e0f00c9bbe943f8d63ab97c4b78e3d56fa72296): V mapping η 0.875, h_base 25 W/m²K (J 13.47 K); S mapping η 0.775, h_base 20 W/m²K (J 7.43 K). Neither near-optimal set triggered the non-identifiability flag. These values are frozen for phases C and D from this commit; no held-out M1 wall or M2 output had been simulated or evaluated when they were committed.

(2) 2026-12-09 — Phase D predictions frozen before any reveal. The M2 runs (variant A, η 0.8, h_base 200, 2 mm, ER70S-6 proxy) and the frozen law produced `pioneer_thermal/results_m2/predictions_m2.csv` (sha256 acbabc792b515456e0fba8e6c4401053d2b3fcf5fe9a9562da580207ae95bf98) and the k×0.8 sensitivity `predictions_m2_k0.8.csv` (sha256 433aa1ad106d7e52e61e4f7665f53aed8b9fc17989c440aa30dabbf551a9dc90). One code fix was made before the sensitivity runs: `run_thermal.py` tried to assign conductivity to a frozen material dataclass, so the k×0.8 jobs crashed; it now builds a scaled copy with `dataclasses.replace`. The primary runs (k_scale 1) use no code from that branch and were not re-run. The M2 geometry was still sealed when these files were committed.

(3) 2026-12-09 — Two decisions made before the M2 reveal, and a new phase D2.

(a) ER110SG proxy confirmed. Phase D runs as frozen with the ER70S-6 table (T_solidus 1750 K). The k×0.8 sensitivity changed the strict predictions by ≤0.03 mm. That sensitivity is reported, but it does not count as a second primary test.

(b) Schueller Richards et al. (Georgia Tech) is not used as a geometry test. Its layers are 6 overlapping beads, where layer height is set mainly by bead area over step-over. The single-bead law's mechanism (a wider bead gives a lower wall) does not apply cleanly to such layers. The travel speed, idle time, step-over, wire and height-measurement method are also unreported. The decision was made from the record metadata and from the IR input arrays (value ranges only). The height dictionaries were not opened.

(c) Phase D2, Dellarre et al. (Grenoble; AlMg3Cr; CMT; idle 2 s vs 30 s). This is a different laboratory, alloy and process from PIONEER, and it is reference-width-free. Code: `pioneer_thermal/dellarre_d2.py`. The process inputs are taken from the companion paper's §2.2.1 and Table 1 (see the module docstring); none of that paper's result figures were read.
  - Model: the frozen OpenWAAM defaults (η 0.8, h_base 200, h_conv 15, pool factor 3, 2 mm voxel). The PIONEER calibration is not used, because it belongs to a steel plate on its own fixture.
    - Material: the Al-5356 table stands in for AlMg3Cr, with T_solidus 847 K from the table.
    - The bead width deposited in the model comes from `BeadModel.from_process`, not from a measurement.
  - Declared assumptions (unreported in the source):
    - Arc power is unreported. Predictions are made at P ∈ {1.0, 1.4, 1.8} kW gross, with the side beads and base layers scaled by WFS.
    - Idle between the side beads and base layers is 2 s. Ambient is 20 °C.
  - Prediction: for each P, the mean model landing temperature over wall layers 10–42 (central 100 mm) gives T2 and T30. These give the predicted width ratio R_w = w(idle2)/w(idle30) = √((Ts−T30)/(Ts−T2)), and the layer-height ratio R_h = 1/R_w (same bead area).
    - If T2 or T30 ≥ Ts, the law is outside its domain and counts as a fail at that P.
    - R_w and R_h are committed (`results_d2/predictions_d2.csv` and its sha256) before `datasets/_scripts/dellarre_reveal_holdout.py` may run. That script refuses unless both files are committed and clean.
  - Measurement and scoring. Units cancel in both ratios.
    - The measured width of a wall is the mean of width.csv over wall layers 10–42 and the central 100 mm of x.
    - The measured layer height is the mean over the central 100 mm of [height after layer 42 − height after layer 10]/32.
    - If the files' layer numbering includes the 2 base layers, or covers fewer layers, the window keeps the same wall layers or is clipped to the last available layer. The parsing is written down in an amendment before any ratio is computed.
    - The baseline is a temperature-independent model (R = 1).
  - Primary criterion (width): the law passes if |R_w,pred − R_w,meas| ≤ 0.5·|1 − R_w,meas| at all three powers. It is partial if this holds at one or two powers, and fails if it holds at none. If |1 − R_w,meas| < 0.02 (no measurable idle effect), the test is reported as uninformative.
  - Secondary (reported, not gated):
    - the same rule on R_h;
    - the direction of the idle effect;
    - the Spearman correlation, within each wall, between predicted per-layer width factors and measured per-layer mean widths, over layers 10–42.

(4) 2026-12-09 — D2 parsing rule. Written after the reveal from the file layout only: delimiter, header labels and row count. No value was read or computed before this commit.
  - Layout: all four files are `;`-separated, with a header row of layer labels 5…42 and 151 rows for x = 0…150 mm.
    - Labels top out at 42, so they are taken to be the wall-layer numbering (the 42 wall layers, base layers excluded). The preregistered window of layers 10–42 is therefore used unchanged.
    - Central 100 mm = rows with 25 ≤ x ≤ 125 mm.
    - Empty or non-numeric cells are ignored, and their count is reported.
  - The idle2 `width.csv` has two columns labelled 42.
    - The primary analysis uses the first, in file order.
    - The second is reported as a sensitivity check.
  - Height: the measured layer height at each x is (H[42] − H[10])/32. The wall value is its mean over the central rows. Every height file has a single column 42.

(5) 2026-12-09 — D2 scored (`pioneer_thermal/results_d2/evaluation_d2.json`). This is a record, not a rule change.
  - Primary width verdict: FAIL.
    - Measured ratios: R_w = 1.186 and R_h = 0.804, so the 2 s wall is wider and lower, which is the predicted direction.
    - The law is in its domain only at 1.0 kW. There it predicts R_w = 1.64, beyond the ±50 % tolerance.
    - At 1.4 and 1.8 kW the model's landing temperature on the 2 s wall exceeds the Al-5356 solidus (847 K).
  - The secondary height rule also fails.
  - The second "42" column of the idle2 width.csv is empty (151 empty cells). The sensitivity analysis therefore reduces to layers 10–41 and gives the same verdict.
  - Within-wall Spearman ρ at 1.0 kW is 0.98–1.00. Both series rise monotonically with layer, so ρ mainly reflects a shared trend and is not evidence for the law.

(6) 2026-12-09 — Phase C grid check completed (1 mm repeats, M1_30 and M1_240, both mappings, A–D). This is a record, not a rule change.
  - J changes between 2 mm and 1 mm by 0–3.3 K. MAE_pre and RMSE_cool rise at 1 mm because the parameters were calibrated at 2 mm.
  - The decision "replay is not materially beneficial" holds on both grids: no wall reaches the 5 K improvement on either grid.
  - The ordering of variants is grid-dependent on M1_30:
    - at 2 mm, B and C beat A and D is worst;
    - at 1 mm, A beats B and C and D is best.
    The variant differences on M1_30 (≤4 K) are therefore within numerical uncertainty and must not be interpreted.
  - On M1_240 the ordering (D < A < B < C) is the same on both grids.

(7) 2026-12-09 — Phase E implementation, committed before any phase E run.
  - Code: `meltpool_grid/bead_grid.py`.
    - Setup and frozen-section measurement are copied from `validation_beads/bead_run.py`: current defaults, neutral wetting, contact angle 90°, 1.2 mm wire, η 0.8.
    - Run matrix: grids Δx = 0.400, 0.300 and 0.225 mm (r = 4/3). Recycling is on everywhere, and off at 0.300 and 0.225 mm.
    - One 0.225 mm run (bead 1, recycling on) is the timing benchmark.
  - Recycling instrumentation:
    - In the script's process only, `kernels.remove_flotsam` is replaced by a copy with the identical rule that also counts cleared cells. OpenWAAM source is unchanged.
    - Reported: cumulative recycled volume as % of fed volume (this counts metal recycled more than once again each time, so it is an upper bound on "recycled at least once"), the number of calls that cleared anything, and the cells cleared.
    - A count of connected fragments is not attempted: it would need a labelling pass every step.
    - Agreement between the counter's volume and the solver's own `volume_recycled` is checked in every run.
  - Volume balance: (final − initial metal volume − fed volume)/fed volume, with fed volume = `Process.volume_rate` × simulated time.
  - A run that diverges, or with recycling off, is recorded as a result and not re-tuned.
  - Experimental uncertainty for the criterion: width ±0.5 mm and height ±0.2 mm, as quoted in the manuscript from Elsokaty et al.
  - GCI: computed on the three recycling-on grids only where the sequence is monotonic, with safety factor Fs = 1.25.

(8) 2026-12-09 — Phase H implementation, committed before any phase H run.
  - Code: `impeller_robust/impeller_robust.py`.
    - Trajectory and settings are those of `examples/impeller/thermal.py`, with `plan.pkl` regenerated by `plan.py 0`.
    - One common process for every alloy: 140 A × 18 V × η 0.75 ≈ 1.89 kW net. No alloy-specific melting law sets the current.
    - The power multiplier scales η.
  - Matrix:
    - Primary: 3 alloys × power {0.85, 1.00, 1.15} × h_base {30, 100, 200} W/m²K at 2.5 mm, 27 runs.
    - The single 2.0 mm check is the central combination (power 1.00, h_base 100) for all three alloys, because the ordering needs all three.
  - Interpass limit: 200 °C, max wait 3600 s. A layer that hits the max wait is flagged.
  - Criterion as preregistered: the ordering t_wait(IN718) > t_wait(Ti-6Al-4V) > t_wait(316L) is called robust only if it holds in ≥ 8 of the 9 (power, h_base) combinations at 2.5 mm.
  - Also reported: build duration, per-layer waits, hub-core reheats above 200 °C (upward crossings at the hub probe), and maximum probe temperatures. Probe maxima are thermal-model quantities only; no defect or distortion output is produced.

(9) 2026-12-09 — Phase G implementation, committed before any phase G run.
  - Code: `ding_bc/ding_bc.py`.
    - Thermal history: `validation_ding_wall/ding_thermal.py`, unchanged.
    - Mechanics: `ding_blind.run` with the manuscript's along-bead setting (`longitudinal=True`). Only the boundary changes.
    - In this process only, `InherentStrainModel.run` is wrapped to apply each boundary; OpenWAAM is unchanged.
  - Boundaries:
    - (1) whole underside, released (the manuscript setting);
    - (2) six clamps, released;
    - (3) the four corners, released;
    - (4) whole underside, never released (stress in the fixture).
  - Six-clamp layout: the clamp positions of Ding et al. are not available to us, so this is a declared approximation. Three clamps per long edge sit at x = 25, 250 and 475 mm, each a 30 × 15 mm edge patch holding every node through the plate thickness.
  - Layers 1, 2, 3, 4 and 20 are run for each boundary.
  - Metrics, all against the NAFEMS sheets (a reference dataset already used in the manuscript, so not independent):
    - Bow: the 4-layer model bow_mm against the mean over the two measurements of (max − min) edge displacement.
    - Wall stress: RMSE of σx in the 20-layer wall at the measured heights, interpolating the model profile linearly.
    - Plate stress: RMSE of σx (column S1) at the measured depths, pooled over the 1-, 2- and 3-layer samples.
  - Rule, as preregistered and made concrete here: a realistic boundary (2 or 3) "improves agreement" only if both hold relative to boundary 1:
    - it reduces the absolute bow error by ≥ 25 %;
    - its pooled stress RMSE (wall and plate) is no more than 10 % worse.
    If neither does, mechanics is reported as screening-level only. Boundary 4 is reported for stress only, since it gives zero bow by construction.

(10) 2026-12-09 — Phase F implementation, committed before any phase F run.
  - Code: `cosim_factorial/cosim_factorial.py`. The case is `cases/cosim_weave_bead.yaml` with its two legacy mushy-zone lines removed (current defaults).
  - Cases, by robot_dynamics / current law / height controller:
    - R0: none / constant / off;
    - R1: none / quasi-static / off;
    - R2: none / quasi-static / on;
    - R3: flexible / quasi-static / off;
    - R4: flexible / quasi-static / on.
  - The optional R5 and R6 (dynamic arc) are not run in this revision.
  - Grids: all cases at 0.4 mm; R0 and R4 repeated at 0.3 and 0.225 mm.
  - pybullet 3.2.7 was installed into the venv for this phase. It was not installed before, and phases B–E do not use it.
  - Outputs:
    - RMS tool-tip error per axis;
    - mean and SD of CTWD and of current;
    - bead width, height and penetration (`bead_metrics`);
    - recycled volume as % of net fed volume.
  - Criterion, as preregistered and made concrete here:
    - U = max of three things: |R0(0.3) − R0(0.225)|, |R4(0.3) − R4(0.225)|, and the largest phase-E medium-to-fine change (recycling on, any bead), each taken per quantity (width, height, penetration).
    - A difference Rk − R0 is called physically meaningful only if |Rk − R0| > U for that quantity.
    - R4 − R0 is evaluated at every grid. R1–R3 are evaluated at 0.4 mm only.

(11) 2026-12-09 — Phase E bookkeeping correction. This changes no rule and no run.
  - The bead runs use y-symmetry (half the bead in the domain), so `volume_balance_error_pct` as written by `bead_grid.py` (−50.00 % on the first runs) compares half the deposit with the whole fed volume.
  - The analysis recomputes the balance from the stored volumes as (2·(final − initial) − fed)/fed.
  - The recycling percentage needs no correction: the solver's recycled and fed volumes both refer to the half domain. Its own counter agrees with the solver's `volume_recycled` to all printed digits on bead 1 and bead 2 (0.4 mm).
  - The script is left unchanged so that every phase E run is produced by the same code.

(12) 2026-12-09 — Correction to (11). Amendment (11) wrongly said the recycling percentage needs no correction.
  - `bead_grid.py` takes the fed volume as `Process.volume_rate` × t, which is the full bead, while the solver's `volume_recycled` refers to the half domain.
  - The analysis therefore reports recycled % of fed = 2·recycled/fed, with the same symmetry factor as the volume balance.
  - The counter-versus-solver agreement stated in (11) is unaffected: both are half-domain volumes.

(13) 2026-12-09 — Phase G parsing, written after the G runs finished but before any G metric was computed. Only the sheet layouts were read.
  - Plate stress, correcting (9): in "Residual stress in substrate", "Position" is the lateral coordinate y (−8…8 mm) along a line 2 mm below the plate top. It is not depth; the manuscript itself quotes these values as stresses "2 mm under the bead".
    - Model counterpart: `sx_plate_2mm_released_MPa` against `y_mm` from `ding_blind.run`, unchanged. This is the element row whose centre is 3 mm below the top on the 2 mm mesh, the same definition as the manuscript.
    - It is interpolated linearly to the measured y and compared with σx of samples S1, S2 and S3 (1, 2 and 3 layers).
  - Wall stress: "Residual stress in wall", σx against height z (1.5…37.5 mm) for the 20-layer sample, compared with the model's mid-length wall profile.
  - Bow: "Distortion", first block (x = 0…500 mm; Measurement 1 and 2). Bow = mean over the two measurements of (max − min). The second, shorter block (x ≥ 249.9 mm) is not used.
  - The rule in (9) is otherwise unchanged.

(14) 2026-12-09 — Phases E–H scored with `analyze_EFGH.py`; results are in `results_EFGH/`.
  - Reporting fix: GCI is computed only for sequences that are monotonic and convergent ((f3−f2)/(f2−f1) > 1). The first version also applied it to monotonic diverging sequences, which gives a negative "GCI". No criterion is affected.
  - E:
    - The medium-to-fine change in width and height is below 5 % and below the experimental uncertainty for all three beads, so the preregistered criterion is MET. The largest changes are 0.08 mm width (1.3 %) and 0.11 mm height (4.8 %).
    - Only bead 1's width converges (p ≈ 3.1, GCI 1.1 %). The other sequences are non-monotonic or monotonic-divergent, so their raw sequences are reported.
    - Recycling does not converge. Cumulative recycled volume as a share of fed volume roughly doubles with each refinement: about 24–39 % at 0.4 mm, 52–77 % at 0.3 mm and 97–156 % at 0.225 mm. Above 100 % means the metal was recycled more than once on average.
    - Without recycling the runs are stable and conserve volume, but the measured width grows by 1.5–6.3 mm and penetration roughly doubles.
    - The bead geometry is therefore grid-stable only together with the fragment treatment, and is dominated by it. Absolute width and height are reported as converged under the current recycling scheme, with this dependence stated.
  - F: no Rk − R0 difference in width, height or penetration exceeds U (U = 0.25, 0.15 and 0.13 mm), at any grid.
    - The height controller (R2, R4) moves the mean CTWD from 16.2 to 15.3 mm and doubles the current SD, to about 1.3–1.4 A.
    - The flexible arm adds 0.06 mm RMS lateral tip error.
    - Conclusion: the loop materially corrects CTWD but has no resolvable effect on bead geometry under this condition.
  - G: neither six clamps nor corners improves agreement. Bow error falls by 3 % and 6 % (25 % required); the pooled stress RMSE changes by −9 % and +20 %. Mechanics is reported as SCREENING-LEVEL ONLY.
  - H: the ordering t_wait(IN718) > t_wait(Ti) > t_wait(316L) holds in 2 of 9 combinations, so it is NOT ROBUST.
    - The 2.0 mm check changes total wait by ≤ 0.33 %.
    - Not preregistered, descriptive only:
      - IN718 has the longest total wait in 9 of 9 combinations;
      - Ti-6Al-4V and 316L swap order depending on h_base;
      - h_base changes total wait about fourfold (30 → 200 W/m²K), more than the alloy does.

(15) 2026-12-09 — The two pre-specified sensitivities (`pioneer_thermal/sensitivity.py`). Neither decides a primary outcome.
  - Probe offsets (phase C, 2 mm): the preregistered decisions are unchanged at every recorded offset.
    - At no offset is replay materially beneficial: at most 1 wall meets the rule (S_y−2), against ≥2 needed.
    - B and C are equivalent at every offset.
    - Mean J moves by up to ±6 K for y ± 2 mm and by ≤0.3 K for x ± 10 mm and z ± 2 mm.
  - M2 with each mapping's frozen (η, h_base):
    - T_ref on M1_60 becomes 371.6 °C (V) and 343.3 °C (S); w_ref is unchanged.
    - MAE is 0.151 mm (V) and 0.146 mm (S), against 0.151 mm for the primary prediction. Each beats the constant default on 5 of 6 walls.
    - The strict-transfer error is therefore set by the reference width, not by the thermal parameters.

(16) 2026-12-09 — Unit correction to amendments (1), (6) and (15). This changes no rule or result.
  - J is dimensionless: J = (MAE_peak + MAE_pre + RMSE_cool)/2.2 K (`metrics.SIGMA_K`). Where those amendments give J "in K" (13.47 K, 7.43 K, "0–3.3 K", "±6 K"), the numbers are J in units of the 2.2 K tolerance.
  - The decision rules use MAE_peak and MAE_pre in kelvin, and are unaffected.

(17) 2026-12-12 — Physics development resumes for main. Campaign pinned to tag
`campaign-0.14.0` (36b5165). Use a separate worktree for reproductions.
Three profiles per development case supersede the single-attempt proposal.
All such comparisons use already opened data and are post hoc. No score changes.
