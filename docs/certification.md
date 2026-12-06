# Defect map, distortion settings and the build record

Three things added in version 0.11 turn a simulated build into something you can file: a map of where
lack of fusion and porosity are possible, distortion estimates with named settings, and a sealed
record that checks the build against limits you state.

!!! warning "Not a certificate of conformity"
    The record states what the models predict and how far each model has been validated. Qualification
    of arc-deposited parts rests on witnessed builds, test pieces and inspection. Put the record beside
    those; it does not replace them.

## One command

```bash
openwaam certify bracket.stl --material ER70S-6 --voxel 3e-3 --distortion block --part-id BRK-0007
openwaam verify out/certify_bracket/record.json
openwaam verify out/certify_bracket/record.json --log build_log.csv
```

or in Python:

```python
from openwaam.solids import VoxelSolid
from openwaam.certify import AcceptanceCriteria, certify_part, verify_record, compare_with_log

part = VoxelSolid.from_stl("bracket.stl")
rec = certify_part(part, material="ER70S-6", outdir="out/bracket", distortion="block",
                   criteria=AcceptanceCriteria(max_distortion_mm=3.0, max_build_time_s=4 * 3600))
print(rec["verdict"], rec["failed_checks"])
verify_record("out/bracket/record.json")            # {"ok": True, "problems": []}
```

The folder then holds `record.json`, `report.html` (one self-contained page), `defect_map.png`,
`defect_map.vtk`, `defect_regions.csv`, `history_maps.png`, `distortion.png`, the robot programs and
`part.stl`.

## The defect map

```python
from openwaam.defects import defect_map
dm = defect_map(model.fields())       # model: the ThermalModel after the build
dm.summary(); dm.regions[:5]
dm.plot("defect_map.png"); dm.to_vtk("defect_map.vtk"); dm.regions_csv("regions.csv")
```

![Defect map of a flanged hub](images/defect_map_hub.png)

Each voxel of the part is marked sound, possible lack of fusion, possible porosity, or both.

| Mark | Rule |
|---|---|
| Lack of fusion, between beads | metal that a later bead was laid on or beside, and whose shared face the later bead did not bring back to the solidus (0.13; before, the voxel centre) |
| Lack of fusion, at the plate | first-layer metal over plate that never reached the solidus |
| Porosity, vaporisation | peak temperature close to boiling |
| Porosity, gas entrapment | cooling through the freezing range fast enough to trap gas; off by default since 0.13 |

Connected marks are grouped into regions with volume, position, layer range and cause.

**Read the map for where, not how much.** The thresholds are not calibrated against sectioned or
scanned builds, and the marked share depends on the grid. On a 40 x 40 x 12 mm steel block
(default process, `examples/defect_grid/defect_grid_block.py`):

| Voxel (mm) | Lack of fusion, 0.12 rule | Lack of fusion, 0.13 | Porosity, 0.12 | Porosity, 0.13 |
|---|---|---|---|---|
| 3.0 | 15 % | 8.0 % | 29 % | 29 % |
| 2.0 | 15 % | 8.0 % | 26 % | 24 % |
| 1.5 | 16 % | 8.8 % | 15 % | 14.5 % |

The table in versions before 0.13 (24 to 31 % lack of fusion, 0.6 to 16 % porosity) was made with
earlier process defaults and is not reproduced by this script.

- **Lack of fusion.** Judging fusion at the shared face halves the marked share and makes it
  nearly independent of the grid. It is still more than sound practice produces.
- **Porosity.** On this block it is almost all vaporisation: the model's pool overheats. It is not
  converged.
- **Against radiographs.** On the PIONEER walls, see `docs/validation.md`. Hydrogen porosity in aluminium is not a thermal-history
effect and is not on the map. For these reasons the four defect limits of the record are off by
default.

## Distortion settings

```python
from openwaam.partscale import estimate_distortion, DISTORTION_SETTINGS
d = estimate_distortion(model, setting="block", clamp="bottom")
d["max_displacement"], d["confidence"], d["calibrated_on"], d["fails_on"]
```

| Setting | Strain (along, across, vertical) as a share of the yield strain | Calibrated on | Fails on |
|---|---|---|---|
| `wall` | 1, 0, 0 | single-bead wall (Ding 2011): 2.6 of 3.4 mm bow | multi-bead blocks: wrong sign for parallel beads |
| `block` | 0.35, 1.5, 0 | 80 mm square block in four patterns (Li 2021) | walls: 1.2 of 3.4 mm |
| `isotropic` | 1, 1, 1 | nothing; the neutral choice for unknown geometry | pattern dependence |

The strain follows the bead direction recorded at each voxel during the build. Neither calibrated
setting transfers to the other geometry, so every result carries the statement "order of magnitude
only". In a case file: `distortion: {setting: block}`.

## What the record holds

| Part | Content |
|---|---|
| Identity | part id, SHA-256 of the geometry, software version, time |
| Process | current, voltage, wire feed, travel speed, heat input, and the current this wire feed draws |
| Plan | layers, bead length, build time, waits, robot reach and joint speed |
| Layers | start time, wait and temperature at arc start, layer by layer |
| Evidence | thermal summary, defect map summary and regions, distortion with its confidence, cost, melt-pool runs if supplied |
| Model status | how far each model has been validated |
| Checks | value, limit, pass / fail / not evaluated, basis and confidence |
| Files and seal | SHA-256 of each file and of the record |

### Checks

| Check | Default limit | Confidence |
|---|---|---|
| Lack-of-fusion share and largest region | off | uncalibrated |
| Porosity share and largest region | off | uncalibrated |
| Interpass temperature | the limit the build was simulated with | model validated on one benchmark |
| Distortion | 5 mm | order of magnitude only |
| Robot reach | every point reachable | geometry agrees with the manufacturer's data |
| Joint speed | within the limits | limits are the manufacturer's |
| Arc consistency | current within 15 % of what the wire feed draws | within 8 % on measured points, 1.2 mm steel |
| Build time | off | model validated on one benchmark |

Limits can be given in a YAML file (`--criteria limits.yaml`) with the field names of
`AcceptanceCriteria`.

### Melt-pool checks

The part-scale model sees the pool as a few voxels. A resolved pool run at one place in the build gives
seven more checks. All are off until you set a limit, and each takes the worst of the places supplied.

| Check | Limit in `AcceptanceCriteria` | What it guards against | Confidence |
|---|---|---|---|
| Penetration | `min_pool_penetration_mm` | lack of fusion with the layer below | under-predicted: no plasma jet in the model |
| Dilution | `max_dilution` | too much remelted metal in the bead | follows the penetration |
| Bead width | `max_bead_width_error` | a bead that differs from the planned one | three steel beads: 8 to 18 % too wide |
| Bead height | `max_bead_height_error` | a layer that differs from the planned height | three steel beads: 5 to 15 % too low |
| Pool width to wall | `max_pool_width_to_wall` | a pool that spills over a thin wall | pool on flat metal, not on the wall |
| Margin to boiling | `min_boiling_margin_C` | vaporisation and element loss | surface temperature not compared with measurements |
| Steadiness | `max_pool_length_drift` | a run stopped before the pool reached its size | none needed |

```python
from openwaam.certify import AcceptanceCriteria, certify_part, simulate_pool
from openwaam.meltpool import MeltPoolConfig

cfg = MeltPoolConfig(h=0.25e-3, lx=30e-3, ly=10e-3, lz=8e-3, substrate_thickness=3.6e-3, torch_x0=5e-3)
hub = simulate_pool("Ti-6Al-4V", process, 2.0, location="hub, layer 14", config=cfg, T_initial=473.15,
                    layer_height=plan.layer_height, bead_width=plan.step_over)
rec = certify_part(part, material="Ti-6Al-4V", process=process, pools=[hub],
                   criteria=AcceptanceCriteria(min_boiling_margin_C=200, max_bead_width_error=0.25))
```

`pool_evidence(sim, ...)` builds the same block from a `MeltPoolSim` you have already run. Three limits apply:

- A pool run is one bead on flat metal at the starting temperature you give it. It does not see the part's shape.
- A fine run takes about an hour, so use it for a few representative places (first layer, a thick section, a thin wall).
- A pool that reaches the side of its domain is recorded but not judged, because the domain sets its size. Make the
  domain at least a few millimetres wider than the pool.

### The seal

The seal is a SHA-256 digest of the record; each file is listed with its own digest.
`openwaam verify` recomputes both and names what changed. The seal shows that nothing changed
since the record was written. It is not a signature and does not show who wrote it; sign the record
with your organisation's own tools if you need that.

### As built

`compare_with_log` (or `openwaam verify record.json --log build_log.csv`) reads one row per layer
with `layer` and any of `current_A`, `voltage_V`, `travel_speed_mm_s`, `wire_feed_m_min`,
`interpass_temperature_C`. Values more than 10 % from the plan, interpass temperatures above the
limit, and layers missing from the log are listed as deviations, and a new sealed
`record_as_built.json` is written. It compares logged values with the plan; it does not simulate the
build again as it was made.

A complete example is in `examples/certification/certify_hub.py`.
