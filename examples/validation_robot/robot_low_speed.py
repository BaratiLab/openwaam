"""Robot at welding speed: the IRB 2600 model on the kind of test published for a sibling arm.

Slamani, Nubiola and Bonev measured an ABB IRB 1600 with a laser interferometer on straight
paths, forward and backward, at TCP speeds from 10 mm/s (Robotica 30 (2012) 1167; Industrial
Robot 39 (2012) 57). At 10 mm/s they report a bidirectional repeatability of some 40 to 130
micrometres depending on payload and path, a backlash error at the tool that may exceed
100 micrometres, and a unidirectional repeatability of 33 to 64 micrometres.
Here the model runs the same kind of test: a 300 mm line parallel to the base Y axis at
10 mm/s, there and back, stopping at seven stations. It is a different arm, so this can show
that the model is wrong but not that it is right. Since version 0.10 the drive model has a gear gap
and output-side friction whose defaults were set on this comparison.
"""
import json, sys
import numpy as np
from openwaam.robot.bullet import DriveModel, bidirectional_test

P0, P1 = np.array([0.95, -0.15, 0.45]), np.array([0.95, 0.15, 0.45])
MEASURED = dict(bidirectional_um=(40, 130), backlash_um=100, unidirectional_um=(33, 64))


def run(drive=None):
    r = bidirectional_test(P0, P1, speed=0.010, stations=7, hold=1.5, drive=drive)
    return {k: (1e6 * v if k.endswith(("max", "mean")) else v) for k, v in r.items()}


if __name__ == "__main__":
    out = dict(measured_irb1600=MEASURED,
               without_lost_motion_um=run(DriveModel(backlash=(0.0,) * 6, link_friction=(0.0,) * 6)),
               default_um=run())
    json.dump(out, open(sys.argv[1] if len(sys.argv) > 1 else "robot_low_speed.json", "w"), indent=1)
    print(json.dumps(out, indent=1))
