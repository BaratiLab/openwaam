# Contributing

- `pip install -e .[dev]` then `pytest -q` before and after a change.
- New physics needs a verification test against an analytic or published
  result, and a line in `docs/validation.md` saying what was checked.
- Numerical kernels live in `openwaam/meltpool/kernels.py` and
  `openwaam/partscale/thermal.py` and are compiled with Numba. Keep them free
  of Python objects.
- SI units everywhere (m, kg, s, K).
