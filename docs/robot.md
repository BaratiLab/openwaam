# Robot cell

Toolpaths, an industrial arm, and a PyBullet scene in which the part grows behind the torch.

![An ABB IRB 2600 building a wall in PyBullet](images/robot_cell.gif)

## Arms

| Name | Arm | Source |
|---|---|---|
| `abb_irb2600` | ABB IRB 2600-12/1.65 with an arc torch | ROS-Industrial `abb_irb2600_support` (Apache 2.0) |
| `ur10e` | Universal Robots UR10e | published DH parameters |
| `generic_6r` | generic 1.65 m arm with a spherical wrist | not a product |

Any serial arm with a URDF loads through `UrdfArm(path, tip_link="tcp")`. The planner and
PyBullet then read the same file, so their kinematics agree.

## Planning

1. **Bead to path.** The bead model sets layer height and, for solid layers, a centre
   distance of 0.738 times the bead width.
2. **Timing.** An acceleration-limited speed profile, stops where the arc switches,
   slow-downs through corners, interpass dwells.
3. **Inverse kinematics.** The task is the tool-tip position and the wire direction.
   Rotation about the wire is left free and used to stay away from joint limits.
4. **Checks.** Reach, joint-limit margin, joint speed (with re-timing where a limit would be
   exceeded), manipulability.
5. **Programs.** G-code and a joint-space CSV for every case, and for ABB arms a RAPID module with
   the Arc option. The module declares its tool, work object, seam and weld data, puts the
   travel speed, voltage, wire feed and current into the weld data, gives every target the
   orientation and axis configuration of the planned joint solution, starts with a joint move
   above the part, and holds the dwells and the waits computed for the interpass temperature.
   See the validation page for how the programs were checked. They have not been run on a
   controller.

## PyBullet

Set `engine: pybullet` in the case's `robot` section.

- The joint trajectory is executed against gravity and the arm's inertia. The motion that
  results, not the commanded one, goes to the thermal model.
- The deposit is added to the scene as collision geometry, one box per 10 mm of bead, when
  the torch has laid it. The arm is checked against the part as it is at that moment.
- `dynamics: flexible` adds elastic gearboxes, motor friction and a cascaded servo.
  [Robot and melt pool, coupled](robot_dynamics.md) describes that model and its limits.
- Frames render off-screen, with the deposit coloured by the thermal model.

!!! warning "Robot programs are untested on hardware"
    Check tool data, work-object frames, weld schedules and reach on your own cell before
    running an exported program.
