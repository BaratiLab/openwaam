# 5. A build record, and the cost

**You start with** a part, a process and your own limits. **You end with** a sealed folder that says what was
simulated, what was checked and what it costs. Script: `examples/tutorials/t5_certify.py` (about 3 minutes).

One call runs tutorials 2 to 4 and writes the result down.

## Step 1. State your limits

```python
from openwaam.certify import AcceptanceCriteria

limits = AcceptanceCriteria(max_distortion_mm=3.0, max_build_time_s=3 * 3600)
```

Anything you leave out is reported but not judged. The defect-map limits are left out here on purpose: the map is
not calibrated (tutorial 4), so a limit on it would be a guess.

## Step 2. Run and seal

```python
from openwaam.certify import certify_part, verify_record

rec = certify_part(part, material="ER70S-6", process=process, outdir="hub_record",
                   voxel=3e-3, interpass_temperature=473.15, distortion="block",
                   criteria=limits, part_id="HUB-0001", operator="tutorial")
print(rec["verdict"])                                  # meets the stated limits
```

![The checks of the build record with value, limit and result](../images/tutorials/t5_checks.png)

**What to look at.** Six checks have a limit and pass. Four are grey: a value is recorded, nobody set a limit, so
nothing is claimed. The verdict is "meets the stated limits", never "certified".

The folder holds:

| File | What it is |
|---|---|
| `report.html`, `report.json` | the record for a person to read, and its content as data |
| `record.json` | the sealed record, with a hash of every other file |
| `part.mod`, `part.gcode`, `part.stl` | the programs and the shape that were checked |
| `defect_map.png`, `defect_maps.png`, `defect_regions.csv`, `defect_map.vtk` | the defect map, its regions, and a ParaView file |
| `distortion.png`, `history_maps.png` | distortion and thermal-history pictures |

## Step 3. Check that nothing was changed later

```python
verify_record("hub_record/record.json")
# {'ok': True, 'problems': [], 'files_checked': 9, 'verdict': 'meets the stated limits'}
```

Edit any file in the folder and `ok` becomes `False`, with the file named.

## Step 4. Read the cost

```python
c = rec["evidence"]["cost"]          # wire, gas, electricity, machine, labour, setup, total, per_kg
```

![Cost of the hub by item, and the same part in four wires](../images/tutorials/t5_cost.png)

The hub comes to 140 GBP at the default rates, 72 GBP per kilogram deposited. Wire is 6 GBP of that. Machine and
labour time are 99 GBP, and half of the build time is waiting between layers, so the interpass limit is the main
cost lever for a steel part. In titanium or Inconel the wire takes over.

Change the rates with `openwaam.cost.CostRates(machine_rate=..., labour_rate=..., ...)` and pass `rates=` to
`certify_part`. See [cost of a build](../cost.md).

## Adding melt-pool checks

Penetration, dilution and bead-size checks need a melt-pool run. `certify.simulate_pool(...)` makes one and
`certify_part(..., pools=[...])` adds it to the record: see
[melt-pool checks](../certification.md#melt-pool-checks).

## What this is good for, and what it is not

- **Good for:** a traceable statement of what was planned and simulated, with the software version, inputs and limits.
- **It is not a certificate.** Nothing here was measured on a real part, and no standard is claimed. The default cost
  rates are assumptions; the figure excludes the plate, heat treatment, machining and inspection.

Next: [bead size from data](ml.md).
