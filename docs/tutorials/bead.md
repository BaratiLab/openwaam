# 1. Your first bead

**You start with** an alloy and arc settings. **You end with** the melt pool of one bead and its width, height and
penetration. Script: `examples/tutorials/t1_bead.py` (under a minute on a coarse grid).

## Step 1. Pick the alloy and the process

```python
from openwaam import Process, get_material

steel = get_material("ER70S-6")
process = Process(current=164, voltage=17.8, wire_feed_speed=4.0 / 60,     # 4 m/min
                  wire_diameter=1.2e-3, travel_speed=0.006)                # 6 mm/s
```

`openwaam materials` on the command line lists the alloys in the library.

## Step 2. Set up the block of metal and run

```python
from openwaam.meltpool import MeltPoolConfig, MeltPoolSim

cfg = MeltPoolConfig(lx=24e-3, ly=5e-3, lz=9e-3,      # 24 x 10 x 9 mm; only half is computed, the bead is symmetric
                     h=0.5e-3,                        # cell size: coarse, so that this is quick
                     substrate_thickness=4e-3,        # the lower 4 mm is plate
                     torch_x0=4e-3)                   # where the arc starts
sim = MeltPoolSim(steel, process, cfg)
sim.run(1.5)                                          # seconds of welding
```

The solver follows the liquid metal: melting and freezing, surface tension, the Marangoni effect, arc pressure and the
electromagnetic force, with wire added under the arc.

## Step 3. Look at the pool

```python
from openwaam.viz import plot_meltpool
plot_meltpool(sim, "meltpool.png")
```

![The bead along the travel direction, its cross-section, and the deposit seen from above](../images/tutorials/t1_meltpool.png)

**What to look at.**

- **Top:** a cut along the travel direction. The white line is the edge of the liquid; green arrows are the flow in it.
  The arc is at the dotted line and moving right.
- **Lower left:** the cross-section of the bead. This is where width, height and penetration are measured.
- **Lower right:** the deposit from above, with the pool outlined in red.

## Step 4. Read the numbers

```python
sim.bead_metrics()        # width 8.8 mm, height 2.4 mm, penetration 0.20 mm
sim.pool_dimensions()     # 10.0 mm long, 9.0 mm wide, 0.5 mm deep
```

![Pool size and hottest metal against time](../images/tutorials/t1_history.png)

The hottest metal settles near 2200 °C, below the boiling point. The pool, though, is still growing when this short
run stops, and it has nearly reached the sides of the 10 mm wide block.

## Getting numbers you can use

This tutorial is set up to be quick, not accurate. For a real bead:

- **Finer grid:** `h=0.25e-3` or smaller. Run time rises about sixteen-fold for each halving.
- **Wider and longer block:** leave a few millimetres between the pool and every side.
- **Longer run:** until pool length stops changing.
- **Or use the case file:** `openwaam meltpool single_bead` runs a prepared case (about 10 minutes) and writes an
  animation and a ParaView file.

## What this is good for, and what it is not

- **Good for:** bead width and height. On three measured steel beads the model is 8 to 18 % wide and 5 to 15 % low
  ([validation](../validation.md)).
- **Under-predicted:** penetration. The model has no plasma jet pushing into the pool.

Next: [from a shape to a robot program](plan.md).
