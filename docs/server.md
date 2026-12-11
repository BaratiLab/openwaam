# Web server

A browser front end to the planning and build-simulation chain. Someone uploads a part, chooses an alloy, arc
settings and a robot, and gets the weld beads, the robot motion, the programs and, on request, a simulated build.

A public instance runs at <http://3.139.215.116:8000/> (plain HTTP, shared, one job at a time).

```bash
pip install "openwaam[server]"
openwaam serve                      # http://127.0.0.1:8000
openwaam serve --host 0.0.0.0 --port 8000 --jobs /var/openwaam_jobs
```

## What a visitor does

1. **Part.** An STL mesh (with its units, since an STL has none) or one photo. A photo needs the largest dimension
   of the part and, for best results, whether it shows a flat part from above or a round part from the side.
2. **Material.** Any alloy of the library (`openwaam materials`).
3. **Arc settings.** Current, voltage, wire feed, travel speed, wire diameter. They are used as given.
4. **Machine.** One of the arms the package knows (`openwaam robots`).
5. **How far to go.**
    - *Plan* (seconds): slicing, bead size, inverse kinematics along the path, RAPID (ABB arms) and G-code.
    - *Build* (minutes): adds the part-scale thermal simulation: build time with interpass waits, thermal-history
      maps, the defect map and a rough cost.
    - *Full record* (ten minutes or more): adds a melt-pool run of one bead on a coarse grid, a distortion
      estimate, and the [sealed build record](certification.md) checked against limits the visitor may give.

The page has four views:

- **Build**: beads appear in welding order, the arm follows its solved joint angles, and with a simulated build the
  clock includes the waits.
- **Melt pool** (full record): temperature on a cut along the travel direction and from above, frame by frame, with
  the melting front and the pool's length, width and depth.
- **Defect modes** (build, full record): the voxels marked as possible lack of fusion, possible porosity or both,
  inside a ghost of the part, with the largest regions and their causes.
- **Record** (full record): every check with its value, limit and result, the seal, and the sealed report itself.

A result can be reopened from its address (`#job=...`) for as long as the server keeps it.

## What it is, and what it is not

- A photo gives an outline, not depth ([any part from images](generic.md)). The page says so next to the upload.
- Programs are checked as text and by kinematics only. Collisions are not checked; nothing has run on a controller.
- The defect map is a screening map with uncalibrated thresholds. Cost uses default rates.
- The melt-pool run of the full record uses a 0.5 mm grid for 3 s so that it fits a shared queue: read its bead
  size as a check on the plan, not as a measurement. Penetration is under-predicted. Distortion is an order of magnitude.

## Limits and safety for a public server

| Setting (`openwaam.server.app.Limits`) | Default | Why |
|---|---|---|
| `max_upload_mb` | 25 | refuse large files before reading them |
| `max_size_m` | 0.5 | largest part dimension |
| `max_weld_m` | 600 | longest bead one job may plan |
| `job_timeout_s` | 1800 | a job running longer is stopped |
| `max_queue` | 12 | waiting jobs; more are refused |
| `jobs_per_hour` | 10 | per client address |
| `keep_hours` | 24 | uploads and results are then deleted |

- Each job runs in its own process, one at a time. A crash or a timeout ends that job only.
- An upload is parsed and rewritten (mesh to a clean STL, photo to a PNG) before anything else touches it. The
  visitor's file name is never used, and the upload is never served back.
- A result is reachable only through its job id, a random 128-bit number. There are no accounts.
- The thermal grid is coarsened for large parts so that a job stays within minutes; the result states the grid used.

To change the limits, start the app yourself:

```python
import uvicorn
from openwaam.server.app import Limits, create_app

uvicorn.run(create_app("/var/openwaam_jobs", Limits(max_size_m=0.3, jobs_per_hour=4)), host="0.0.0.0", port=8000)
```

## Putting it on the internet

The repository has a `Dockerfile`:

```bash
docker build -t openwaam .
docker run -d -p 8000:8000 -v openwaam_jobs:/data openwaam
```

Without Docker, on an Ubuntu or Debian machine such as an AWS Lightsail instance, one script installs the server
and runs it as a service (read it first: its header lists what it changes):

```bash
curl -fsSL https://raw.githubusercontent.com/BaratiLab/openwaam/main/deploy/lightsail.sh | bash
```

It does not open a firewall port; do that in the provider's console.

Put it behind a reverse proxy that terminates HTTPS (Caddy, nginx, or the platform's own). The per-address limit
uses the address the server sees: behind a proxy, run uvicorn with `--proxy-headers` or limit at the proxy.
One job uses one core and up to about 2 GB of memory; two cores and 4 GB are enough for one job at a time.

## The HTTP interface

| | |
|---|---|
| `GET /` | the page |
| `GET /api/options` | alloys, arms, defaults, limits |
| `POST /api/jobs` | multipart form: `file` and the settings; returns `{"id": ...}` with status 202 |
| `GET /api/jobs/{id}` | `state` (`queued`, `running`, `done`, `failed`), and `result` when done |
| `GET /api/jobs/{id}/files/{name}` | `part.gcode`, `part.mod`, `part.stl`, `scene.json`, `history_maps.png`, `defect_map.png`, ... |

```bash
curl -F file=@bracket.stl -F units=mm -F material=Ti-6Al-4V -F level=plan http://127.0.0.1:8000/api/jobs
```
