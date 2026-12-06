# Optional benchmark C: current response to a vertical torch oscillation (Ushio & Mao 1997)

**Source.** Ushio, M., Mao, W. (1997), Q. J. Japan Welding Society 15(2) 272–280, https://doi.org/10.2207/qjjws.15.272. The article is in Japanese; the figure captions are in English. No numerical data are published.

**Data.** `ushio_mao_fig5a_ar20co2.csv` was digitised by eye from a 300 dpi render of Fig. 5(a), panel Ar+20%CO2, series with a peak-to-peak torch height of 1.08 mm.
- Reading uncertainty: about ±4 A/mm and ±4°.
- The marker at 4 Hz is hidden behind the other markers and is flagged.
- The frequency axis was calibrated from the tick labels at 0–8 Hz. Points lie at 1.5, 2, 2.5, 3, 3.5, 4, 5, 6, 7 and 8 Hz.

**Process.** As given in the paper, Sect. 2 and Table 1:
- Transistor CV source with a slope of 0.18 V/100 A, and a reactor of 0.26 mH.
- 1.2 mm MIX-50S wire at 86.8 mm/s.
- 190–200 A, 18.8 V.
- Torch height 20 mm, 300 mm/min, SM400 plate.

**Model.** `cosim.arc_current` with the built-in constants, the CTWD set to 20 mm and an arc length of 3 mm. It is driven by a sinusoidal CTWD, and the gain and phase are extracted by a DFT at the excitation frequency.

**Caution.** This is a vertical oscillation. Its gain is not the ripple amplitude of the lateral weave in the paper's Section 8.1.

Run: `python ushio_dynamic.py`. Outputs: `results/summary.json`, `results/comparison.csv`, `results/model_response.csv`, `results/figure_C.*`.

## 0.13: dynamic arc model

`openwaam.arc.DynamicArc` adds the circuit and wire-melting dynamics. It is shown in the same figure, and its numbers are in `results/dynamic_response.csv` and `summary.json` (`dynamic_model`).

**Constants.** The open-arc values in Ushio and Mao's Table 2: E_a 0.7 V/mm, u_a0 10 V, R_a 25 mΩ, K_s 2 mV/A, R_c 4 mΩ, L 0.3 mH, and for the dip form f_s0 60 Hz, K_f 10 Hz/mm, T_sc 2.5 ms, R_d 25 mΩ. The authors say these are not fitted to their data. Two exceptions:
- the sign of R_a (the paper's sign makes this circuit unstable);
- the hot-wire resistivity, assumed to be 0.6 µΩ m.

| Model | Gain, 1.5–8 Hz (A/mm) | Phase (deg) | Gain MAE (A/mm) | Phase MAE (deg) |
|---|---|---|---|---|
| Measured | 32–49 | −105 to −143 | | |
| Quasi-static (`cosim.arc_current`) | 3.2 | −180 | 39 | 49 |
| Dynamic, open arc | 12–18 | −144 to −191 | 26 | 38 |
| Dynamic, dip transfer (averaged) | 14–28 | −133 to −186 | 19 | 28 |

**Verdict: partial.**
- The model has the right shape: the gain rises with frequency, and the phase leads antiphase below about 4 Hz.
- The gain is still 1.2–3 times too low.
- Above 4 Hz the phase lags where the measurement leads. The source's inductance may be overstated, or the short-circuit dynamics are more than an average.

**Slow ramps.** On the Hölscher ramp the dynamic model gives 6.9 A MAE against 5.9 A for the quasi-static law (`../validation_holscher_ctwd/holscher_dynamic_check.py`). The co-simulation therefore keeps the quasi-static law.
