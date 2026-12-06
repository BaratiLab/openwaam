# Benchmark B: recorded against nominal robot timing (PIONEER open WAAM repository)

This benchmark asks whether replaying the recorded robot timing improves OpenWAAM's part-scale temperature prediction, and separates the effect of the dwell from that of the speed. It does not validate the flexible-joint robot model.

## Data (not included; download it yourself)

| | |
|---|---|
| Data set | *Wire-arc Additive Manufacturing Open Repository*, version v1, Zenodo, 14 Nov 2025 |
| DOI | https://doi.org/10.5281/zenodo.17608626 |
| Licence | CC BY 4.0 |
| Providers | AIMEN, Fraunhofer SCAI, EBAMS; contact F. Vidal |

Archive MD5s, all matching the Zenodo record:

| Archive | MD5 |
|---|---|
| 1. INITIAL REQUIREMENTS.zip | 1cd8953b4e93e042b04eae36c4b30d26 |
| 2. CAPP.zip | 8581ee4909c3d14944a321e692f0d8e5 |
| 3. CAE.zip | 2fcd90007c5076392f924678a3b90476 |
| 4. PRODUCTION MONITORING.zip | d85a4a146d4ed293404691719444d67f |
| 5. METROLOGY.zip | e9ab185ee22b7c3f89e657466e006f61 |

Files used, with their MD5s:

| File | MD5 |
|---|---|
| 4.../M1/M1_30/03_CombinedFiles/05_CombinedFile.csv | 5a31740968814c81d613f07ed2a77fcb |
| 4.../M1/M1_60/03_CombinedFiles/05_CombinedFile_60.vtk | bd24c3e671216d266fefc9a7604efea3 |
| 4.../M1/M1_240/03_CombinedFiles/05_CombinedFile_240.vtk | e7aa9835cdc3718d1e14986b7ca97633 |
| 1.../CAD/WALLSpec.STEP: plate 250 × 150 × 12 mm, wall 185 × 5 × 50 mm, wall centred | 104fb8ca231a2ea0b1f0f9f979653c07 |
| 2.../M1/M1_{30,60,240}.aml: process plan per layer | |
| 3.../Thermal/M1/M1_30/Aimen_M1_30_slim.vmap: providers' FE result, used only to locate TC3 | bab783114a71c9f9ca885129f3c9d673 |
| 3.../Thermal/M1/M1_*/M1_*Combined.xlsx: providers' TC3 probe histories | |
| 5.../WALLSpecimensMeasurements.xlsx: measured wall heights | |

The process plan (AML) for every layer:
- 131 A, 13.4 V, 4 m/min, 1.2 mm wire.
- 10 mm/s weld speed and 50 mm/s for arc-off moves.
- 15 l/min gas.
- Dwell of 30, 60 or 240 s.
- 32 layers.

Monitoring columns and units:

| Column | Unit |
|---|---|
| timestamp | UNIX s |
| robot position | mm, robot base frame |
| TCP_SPEED | mm/s |
| Welding_Voltage | V |
| Welding_Current | A |
| Wire_Speed | m/min |
| Thermocouple1–8 | °C |

Thermocouple4 reads a constant 1372 (open circuit) and Thermocouple5–8 read 0. Sampling is about 32 Hz.

## What the data allow, and what is missing

**Usable walls.** M1_30, M1_60 and M1_240 are complete:
- 32 arc-on intervals, each 18.60 ± 0.03 s.
- Interlayer gaps of 33.81 ± 0.03, 63.83 ± 0.05 and 244.10 ± 0.04 s, i.e. the dwell plus about 3.8 s.

**Excluded walls.**
- M1_90 and M1_120 have recording gaps of 116 s and 179 s during the build.
- M1_0 has no dwell.
- M2 (ER110SG) has no material entry in OpenWAAM.

**Thermocouple positions are not documented anywhere in the repository.**
- TC3 is the only sensor that the providers' own FE comparison names, as `probe_T_basePlate_T3`.
- In the M1_30 FE result its probe history is reproduced exactly (RMS difference 0.000 K) by the element at mid-length, 10 mm beside the wall centre line and 10 mm below the plate top. The model mesh is symmetric, so the sign of the offsets is undetermined.
- For M1_60 the provider file does not reproduce the probe exactly. The best match, with an RMS difference of 5.4 K, is near the plate top, 56 mm along and 11 mm beside the wall. The location is therefore uncertain, and the M1_30 location is used for all walls.
- TC1 and TC2 are shown but not scored.

**Fixture.** The fixture and the clamping contact are not described. The OpenWAAM default (h_base = 200 W/m²K on the plate underside) is used.

**Time origin.** Time zero is the first arc strike, detected as current above 20 A. No shift is fitted.

## Variants (same geometry, material, heat source, grid and boundary conditions)

| Variant | Timing | Energy |
|---|---|---|
| A | Nominal: `Toolpath.wall` and `plan_tcp_trajectory` from the AML plan | nominal power |
| B | Nominal within-pass speed (10 mm/s); measured arc-on time of every layer | nominal power |
| C | Measured TCP position along the wall at about 32 Hz, measured arc on/off | nominal power |
| D | As C, with arc power scaled by the measured U·I per sample | measured power (not a timing effect) |

Further settings:
- No interpass-temperature waits are used (`interpass_temperature=None`).
- The layer height is the CAD value of 50/32 mm.
- The lateral offset of the TCP is dropped.

## Run

```
python prep_pioneer.py --root /path/to/pioneer_extracted --wall M1_30   # also M1_60, M1_240
python pioneer_timing.py --wall M1_30 --variant A --voxel 1e-3            # A, B, C, D; 2e-3 for the grid check
python pioneer_timing.py --wall M1_60 --variant C --voxel 2e-3 --efficiency 0.8 --h-base 30 --out results_posthoc
python analyze_b.py
```

Frozen settings and the order of events are recorded in `PREREGISTRATION.md`, including the post-hoc amendment. Processed small files are in `data/`.
