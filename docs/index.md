# OpenWAAM

Simulation of wire arc additive manufacturing from the melt pool to the robot arm, in one
Python package: a free-surface melt-pool solver, part-scale thermal and distortion models,
and an industrial robot in PyBullet that is coupled to the fluid solver in both directions.

```python
from openwaam import Process, get_material
from openwaam.meltpool import MeltPoolConfig, MeltPoolSim

sim = MeltPoolSim(get_material("ER70S-6"),
                  Process(current=164, voltage=17.8, wire_feed_speed=4.0 / 60, travel_speed=0.008),
                  MeltPoolConfig(h=0.3e-3))
sim.run(1.5)
print(sim.bead_metrics())      # width, height, penetration, area (m, m2)
```

![The simulated arm building a wall](images/robot_cell.gif)

## Where to start

- [Install](install.md)
- [Quick start](quickstart.md): run the built-in cases from the command line
- [Case files](cases.md): every key a case file accepts
- [Melt pool](meltpool.md), [whole part](partscale.md), [robot cell](robot.md)
- [Robot and melt pool, coupled](robot_dynamics.md): the two-way coupling and how physical the arm model is
- [What is checked, and what is not](validation.md)
- [API reference](api/inputs.md)

## Status

Research code, version 0.12.0, MIT licence, from the Barati Farimani Lab at Carnegie Mellon
University. The numerics are verified against analytic solutions. Three comparisons with
published experiments exist: plate temperatures pass, distortion reaches 75 % of a measured
bow, and bead width and height are within 8 to 18 % and 5 to 15 %. Penetration is
under-predicted, and the robot's gearbox, friction and servo values are typical figures, not
measurements. Read [the validation page](validation.md) before trusting a number.
