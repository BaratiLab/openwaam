# Benchmark A: arc current against CTWD (Hölscher et al.)

This benchmark compares OpenWAAM's arc-current law (`cosim.arc_current`, `Process.equilibrium_current`) with recorded GMAW waveforms in which the contact-tube-to-work distance (CTWD) was ramped. It tests the arc-law component only. It does not test the robot–pool feedback loop or bead geometry.

## Data (not included; download it yourself)

| | |
|---|---|
| Data set | Hölscher, Maier, Hassel (2021), *Contact-Tube-to-Working-Distance slopes with Gas-Metal-Arc-Welding*, version 1.0, LUIS, Leibniz Universität Hannover |
| DOI | https://doi.org/10.25835/0011019 |
| Licence | CC BY-SA 3.0 |
| Paper | Hölscher, Hassel, Maier, *Int J Adv Manuf Technol* 120 (2022) 989–999, https://doi.org/10.1007/s00170-022-08805-0 |
| Columns | `t` (s), `U` (V), `I` (A), `CTWD` (mm) |
| Sampling | 50 kHz (paper, Sect. 2). The `t` column has about 5 significant digits, so the script rebuilds time from the sample index and checks the row count. |
| CTWD | The value programmed in the CNC program (paper, Fig. 6 caption), not a measurement. |
| Process (paper, Table 1) | Cloos GLC 303 PA/3 rectifier (constant voltage), short-circuit transfer, G42 4M21 3Si1 wire 1.2 mm, 3.4 m/min, 0.3 m/min travel, M21 (Ar/CO2 82/18) at 18 l/min, S235 plate. CTWD ramped 5 → 30 mm over a 70 mm slope. |

| File | Role | MD5 |
|---|---|---|
| trainings_data.csv | training: used only for the reference current at 15 mm | 5c176d091317693286e0521cda03627c |
| eval_slope.csv | held out: repeat of the ramp | 38703884b8aac8b5b0ee825f8df0b9f7 |
| eval_constant.csv | held out: CTWD 10 mm | 3ec97d9ce8395449dd94970ab72a5288 |
| eval_lower_wire_feed.csv | transfer test: 2.5 m/min ramp | 08f9b606fc083f0f9e35d8a4d2666c8e |

The CMT files (`eval_*_cmt.csv`) are a different transfer mode and are not used.

## Method (fixed before the held-out files were read)

**Short circuits.** U < 14 V for at least 30 µs, the paper's rule. The script finds 1301 short circuits on `eval_slope`.

**Windows.**
- Windows are 0.2 s long. Each gives a full-cycle mean current (the observable of the melting law) and an arc-burning mean current.
- Excluded: windows in the first 0.5 s after ignition, and any window that contains a sample below 30 A (arc extinction at the end of a run).

**Models.** All are evaluated on the same windows.
- revised (anchored): `I_ref * I_eq(CTWD − l_arc) / I_eq(15 − l_arc)`. This is exactly `cosim.arc_current`, with the set point at 15 mm.
- absolute: `I_eq(CTWD − l_arc)`, with no anchoring.
- legacy: `I_ref − 4 A/mm · (CTWD − 15)`.
- constant: `I_ref`.

**Parameters.**
- `I_ref` is the mean training current within ±0.5 mm of 15 mm.
- The built-in constants are Richardson et al., a = 2.7e-4 m/(s A) and b = 5.9e-5 1/(s A²).
- The arc length `l_arc` is 3 mm.
- Electrode extensions below 1 mm are excluded; none occur at l_arc = 3 mm.

**Uncertainty.**
- Moving-block bootstrap with 1 s blocks, 2000 resamples.
- The run-to-run floor is the training ramp compared with its repeat on the same windows.

**Sensitivity.** Arc length 1–6 mm, combined with the four published constant sets.

## Run

```
python holscher_ctwd.py --data /path/to/holscher_dataset   # about 40 s
python make_figure_a.py
```

## Outputs (`results/`)

| File | Contents |
|---|---|
| `metrics.json` | All metrics with units in their names: A, A/mm. |
| `metrics_table.csv` | Compact metrics table. |
| `windows_and_predictions.csv` | Every window, with the measured values and all predictions in A. |
| `sensitivity_arc_length_constants.csv` | Arc-length and constant-set sensitivity. |
| `figure_A.{pdf,svg,png}` | Full-cycle current. |
| `figure_A_arc_burning.*` | The same figure for arc-burning current. |
