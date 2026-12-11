"""The HTTP side: upload, queue, status, files, and the page.

    from openwaam.server.app import create_app
    app = create_app("jobs")            # then: uvicorn.run(app)

Jobs run one at a time, each in its own process with a time limit. Nothing is kept in memory that a restart would lose:
every job is a folder under the work directory.
"""
from __future__ import annotations

import contextlib
import json
import os
import queue
import shutil
import subprocess
import sys
import threading
import time
import uuid
from collections import defaultdict, deque
from dataclasses import asdict, dataclass

from fastapi import FastAPI, File, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from ..materials import MATERIALS, get_material
from ..robot import ARMS, get_arm
from .jobs import IMAGE_KINDS, UNITS, WIRES_MM, JobSpec, SpecError, check_upload, normalise_upload
from .worker import write_status

STATIC = os.path.join(os.path.dirname(__file__), "static")
SERVED = ("gcode", "mod", "stl", "png", "csv", "json", "html", "vtk")


@dataclass
class Limits:
    max_upload_mb: float = 25.0
    max_size_m: float = 0.5             # largest part dimension
    max_weld_m: float = 600.0           # longest bead a job may plan
    job_timeout_s: float = 1800.0       # a job running longer is stopped
    max_queue: int = 12                 # jobs waiting; more are refused
    jobs_per_hour: int = 10             # per client address
    keep_hours: float = 24.0            # results are deleted after this


def create_app(workdir="openwaam_jobs", limits: Limits | None = None) -> FastAPI:
    limits = limits or Limits()
    workdir = os.path.abspath(str(workdir)); os.makedirs(workdir, exist_ok=True)
    app = FastAPI(title="OpenWAAM", docs_url=None, redoc_url=None, openapi_url=None)
    app.state.workdir = workdir
    q: "queue.Queue[str]" = queue.Queue()
    recent = defaultdict(deque)                         # client address -> submission times
    lock = threading.Lock()
    stop = threading.Event()

    def jobdir(job):
        if not (len(job) == 32 and all(c in "0123456789abcdef" for c in job)):
            raise HTTPException(404, "no such job")
        d = os.path.join(workdir, job)
        if not os.path.isdir(d):
            raise HTTPException(404, "no such job")
        return d

    def run_one(job):
        d = os.path.join(workdir, job)
        if not os.path.isdir(d):
            return
        env = dict(os.environ, OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MPLBACKEND="Agg")
        with open(os.path.join(d, "log.txt"), "w") as log:
            p = subprocess.Popen([sys.executable, "-m", "openwaam.server.worker", d], stdout=log, stderr=subprocess.STDOUT, env=env)
            t0 = time.time()
            while p.poll() is None:
                if stop.is_set() or time.time() - t0 > limits.job_timeout_s:
                    p.kill(); p.wait()
                    write_status(d, state="failed", finished=time.time(),
                                 error="the server stopped" if stop.is_set() else
                                 f"the run was stopped after {limits.job_timeout_s / 60:.0f} minutes, the limit of this server; try a smaller part or level 'plan'")
                    return
                time.sleep(0.2)
        st = json.load(open(os.path.join(d, "status.json")))
        if st.get("state") not in ("done", "failed"):
            write_status(d, state="failed", error="the run ended without a result", finished=time.time())

    def dispatcher():
        while not stop.is_set():
            try:
                job = q.get(timeout=0.3)
            except queue.Empty:
                sweep()
                continue
            try:
                run_one(job)
            except Exception:
                pass

    last_sweep = [0.0]

    def sweep():
        if time.time() - last_sweep[0] < 600:
            return
        last_sweep[0] = time.time()
        for name in os.listdir(workdir):
            d = os.path.join(workdir, name)
            try:
                if os.path.isdir(d) and time.time() - os.path.getmtime(d) > 3600 * limits.keep_hours:
                    shutil.rmtree(d, ignore_errors=True)
            except OSError:
                pass

    @contextlib.asynccontextmanager
    async def lifespan(_app):
        # jobs that were waiting or running when the server last stopped
        for name in sorted(os.listdir(workdir)):
            sp = os.path.join(workdir, name, "status.json")
            if os.path.exists(sp):
                st = json.load(open(sp))
                if st.get("state") == "queued":
                    q.put(name)
                elif st.get("state") == "running":
                    write_status(os.path.join(workdir, name), state="failed", error="the server restarted during this run; submit it again")
        threading.Thread(target=dispatcher, daemon=True).start()
        yield
        stop.set()

    app.router.lifespan_context = lifespan
    app.mount("/static", StaticFiles(directory=STATIC), name="static")

    @app.exception_handler(SpecError)
    async def _spec_error(request, exc):
        return JSONResponse({"detail": str(exc)}, status_code=422)

    @app.get("/", response_class=HTMLResponse)
    def page():
        return FileResponse(os.path.join(STATIC, "index.html"), media_type="text/html")

    @app.get("/api/options")
    def options():
        d = JobSpec()
        mats = []
        for k in sorted(MATERIALS):
            m = get_material(k)
            mats.append(dict(id=k, name=m.name, density=round(m.rho), liquidus_C=round(m.T_liquidus - 273.15)))
        return dict(materials=mats, arms=[dict(id=k, name=get_arm(k).name) for k in sorted(ARMS)], units=sorted(UNITS), wires_mm=list(WIRES_MM),
                    image_kinds=list(IMAGE_KINDS), defaults=asdict(d), limits=asdict(limits), version=_version())

    @app.post("/api/jobs", status_code=202)
    async def submit(request: Request, file: UploadFile = File(...)):
        form = {k: v for k, v in (await request.form()).items() if isinstance(v, str)}
        stored = None
        try:
            stored = check_upload(file.filename or "", b"")
        except SpecError as e:
            raise HTTPException(400, str(e)) from None
        cap = int(limits.max_upload_mb * 1024 * 1024)
        data = await file.read(cap + 1)
        if len(data) > cap:
            raise HTTPException(413, f"the file is larger than {limits.max_upload_mb:g} MB, the limit of this server")
        spec = JobSpec.from_form(form)                              # SpecError -> 422
        if spec.size_mm > 1e3 * limits.max_size_m:
            raise SpecError(f"size_mm: larger than the {1e3 * limits.max_size_m:.0f} mm this server builds")
        who = request.client.host if request.client else "?"
        now = time.time()
        with lock:
            times = recent[who]
            while times and now - times[0] > 3600:
                times.popleft()
            if len(times) >= limits.jobs_per_hour:
                raise HTTPException(429, f"this server runs {limits.jobs_per_hour} jobs an hour for one address; try again later")
            if q.qsize() >= limits.max_queue:
                raise HTTPException(503, "the queue is full; try again in a few minutes")
            job = uuid.uuid4().hex
            d = os.path.join(workdir, job); os.makedirs(d)
            try:
                normalise_upload(stored, data, os.path.join(d, stored))
            except SpecError as e:
                shutil.rmtree(d, ignore_errors=True)
                raise HTTPException(400, str(e)) from None
            json.dump(dict(spec=asdict(spec), input=stored, max_size_m=limits.max_size_m, max_weld_m=limits.max_weld_m, submitted=now),
                      open(os.path.join(d, "job.json"), "w"))
            write_status(d, state="queued", stage="queued", message="waiting for its turn", submitted=now)
            times.append(now)
            q.put(job)
        return dict(id=job, ahead=max(q.qsize() - 1, 0))

    @app.get("/api/jobs/{job}")
    def status(job: str):
        d = jobdir(job)
        st = json.load(open(os.path.join(d, "status.json")))
        out = {k: st.get(k) for k in ("state", "stage", "message", "error", "submitted", "started", "finished") if k in st}
        if st.get("state") == "queued":
            waiting = list(q.queue)
            out["ahead"] = waiting.index(job) + 1 if job in waiting else 0      # the one running counts
        if st.get("state") == "done":
            out["result"] = json.load(open(os.path.join(d, "result.json")))
        return out

    @app.get("/api/jobs/{job}/files/{name}")
    def fetch(job: str, name: str):
        d = jobdir(job)
        if name != os.path.basename(name) or name.startswith(("input", "job", "status", "log", ".")) or name.rsplit(".", 1)[-1] not in SERVED:
            raise HTTPException(404, "no such file")
        p = os.path.join(d, name)
        if not os.path.isfile(p):
            raise HTTPException(404, "no such file")
        # a report is a page made by this server: it may be shown, but never run scripts or reach anything
        headers = {"X-Content-Type-Options": "nosniff"}
        if name.endswith(".html"):
            headers["Content-Security-Policy"] = "sandbox; default-src 'none'; img-src 'self' data:; style-src 'unsafe-inline'"
        return FileResponse(p, filename=name if name.rsplit(".", 1)[-1] in ("gcode", "mod", "stl", "csv", "vtk") else None, headers=headers)

    return app


def _version():
    from .. import __version__
    return __version__


def serve(host="127.0.0.1", port=8000, workdir="openwaam_jobs", limits: Limits | None = None):
    import uvicorn
    uvicorn.run(create_app(workdir, limits), host=host, port=port, log_level="info")
