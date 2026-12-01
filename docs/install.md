# Install

Python 3.10 or newer.

```bash
git clone https://github.com/BaratiLab/openwaam
cd openwaam
pip install .              # core: melt pool, part scale, planning
pip install ".[bullet]"    # adds the PyBullet robot cell and the coupled simulation
pip install -e ".[all]"    # development: editable install, tests, build tools
pytest -q                  # 34 verification tests, about a minute
```

The core depends on NumPy, SciPy, Numba, Matplotlib, Pillow and PyYAML. The first run compiles
the numerical kernels, which takes about 20 seconds and is cached.

!!! note "PyBullet"
    PyBullet has no binary wheels for some Python versions. `pip` then builds it from source,
    which takes several minutes and needs a C++ compiler. Everything except
    `engine: pybullet` cases and `openwaam cosim` works without it.

The animation scripts in `examples/animation/` also need `ffmpeg` on the path.

OpenWAAM is not on PyPI yet.
