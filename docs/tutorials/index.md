# Tutorials

Six short, illustrated walk-throughs. Each one is a script in `examples/tutorials/` that you can run as it is; every
picture on these pages was written by that script.

```bash
pip install -e ".[all]"                       # from a clone of the repository
python examples/tutorials/t2_plan.py          # any of the six
```

| | Tutorial | You will see | Time |
|---|---|---|---|
| 1 | [Your first bead](bead.md) | the melt pool of one bead, and its width, height and penetration | 45 seconds |
| 2 | [From a shape to a robot program](plan.md) | a part sliced into beads, the arm's motion, a RAPID and a G-code program | 30 seconds |
| 3 | [Simulate the build](thermal.md) | temperatures through the whole build and the waits between layers | 2 minutes |
| 4 | [Defects and distortion](defects.md) | where lack of fusion or porosity may form, and how the part bends | 3 minutes |
| 5 | [A build record, and the cost](certify.md) | pass or fail checks in a sealed record, and what the build costs | 3 minutes |
| 6 | [Bead size from data](ml.md) | a data-driven bead estimate, calibrated with five of your own beads | 5 seconds |

Tutorials 2 to 5 follow one part from drawing to record: a flanged hub in ER70S-6 steel, 120 mm across and 60 mm tall.

![The flanged hub used in tutorials 2 to 5](../images/tutorials/t2_part.png)

Times are for a laptop with two cores. The models are research code: each tutorial ends with what its result is and is
not good for.
