# More parts and alloys

Three further exercises of the chain. The scripts are in `examples/`.

## A bracket read from one photo

`examples/bracket_from_photo/`. The structure in a photo of a
topology-optimised bracket was read by eye and drawn with
`VoxelSolid.frame` (tubes, webs, bosses). It is an interpretation, simplified,
not the real part's geometry.

![bracket](images/bracket_vs_photo.png)

- 388 x 134 x 119 mm, 60 layers, 73.5 m of bead, all robot points reachable.
- 81 % of the volume overhangs by more than 30 degrees with the base on the
  plate; the best of six build directions leaves 45 %. Planar layers with a
  vertical torch are the wrong strategy for a space frame: it needs a
  positioner and member-by-member deposition, or supports.
- In Ti-6Al-4V on the starting settings 57 % is flagged for vaporisation.
  Arc power x0.8 (x0.7 on single beads) brings that to 32 %.

![bracket maps](images/bracket_maps.png)

## Four parts, three entry routes

`examples/four_parts/`. Parts with known geometry, so the reconstruction can
be scored.

![four parts](images/four_parts.png)

| part | route | overlap with the true part | outcome |
|---|---|---|---|
| bell nozzle, IN718 | side-view image, revolved as a shell | 0.92 | built; arc power x0.7 takes the score from 1.32 to 0.30 |
| crane hook, steel | top-view image, extruded | 0.98 | built; 40 % flagged for lack of fusion |
| stiffened rib, Ti-6Al-4V | mesh, wrong way up | 0.94 | built, after the orientation check put the base on the plate |
| flanged elbow | mesh | 0.82 | stopped: 23 % overhangs in the best build direction |

## One part, five alloys

`examples/materials_sweep/`. The rib on one toolpath in every alloy of the
package, at several arc-power levels (19 builds).

![sweep](images/materials_sweep.png)

Defect shares below were computed with the 0.12 rules: lack of fusion judged at the voxel centre, gas entrapment on. Since 0.13 the defaults differ (see `docs/validation.md`), and these shares have not been recomputed.

| alloy, starting settings | energy to melt (GJ/m3) | median peak / liquidus | lack of fusion | vaporisation | slow cooling |
|---|---|---|---|---|---|
| ER70S-6 | 9.0 | 1.22 | 25 % | 17 % | 0 % |
| 316L | 8.2 | 1.35 | 20 % | 25 % | 1 % |
| IN718 | 7.7 | 1.44 | 15 % | 11 % | 5 % |
| Ti-6Al-4V | 5.8 | 1.55 | 10 % | 30 % | 0 % |
| Al-5356 | 2.5 | 2.28 | 2 % | 16 % | 40 % |

- The less energy an alloy needs to melt, the hotter it runs on the same
  settings.
- Less power removes vaporisation and raises lack of fusion; more power does
  the reverse. More on the base and less on the walls roughly halves each
  where it matters, but the summed score hardly moves except for aluminium
  (0.81 to 0.16).
- Lack of fusion and vaporisation flagged together point at a heat source that
  is too concentrated in the model. A weave or a tighter step-over is the fix
  to try; neither has been run.
- The summed score weights the indicators equally and is a poor objective by
  itself: it prefers x0.7 for four alloys although half the base is then
  flagged as unfused.

!!! warning
    Screening indicators with uncalibrated thresholds on a 4 mm grid. Read the
    ranking of the alloys, not the percentages. Hydrogen porosity, the main
    defect in aluminium, is not captured. Nothing here has been compared with
    a real build.
