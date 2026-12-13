"""Runs one job in its own process, so that the server can stop it and a crash cannot take the server down.

    python -m openwaam.server.worker JOBDIR
"""
import json
import os
import sys
import time
import traceback


def write_status(jobdir, **kw):
    path = os.path.join(jobdir, "status.json")
    cur = {}
    if os.path.exists(path):
        try:
            cur = json.load(open(path))
        except Exception:
            cur = {}
    cur.update(kw, updated=time.time())
    tmp = path + ".tmp"
    json.dump(cur, open(tmp, "w"))
    os.replace(tmp, path)


def main(jobdir):
    from .jobs import JobSpec, SpecError, run_job
    job = json.load(open(os.path.join(jobdir, "job.json")))
    write_status(jobdir, state="running", stage="geometry", message="starting", started=time.time())
    try:
        from .. import overrides
        if not overrides.APPLIED and (os.getenv(overrides.ENV_SET) or os.getenv(overrides.ENV_PROFILE)):
            rows = overrides.apply_from_env()
            with open(os.path.join(jobdir, "overrides_applied.json"), "w") as f:
                json.dump(dict(overrides=overrides.changes_json(rows)), f, indent=2, default=str)
        spec = JobSpec(**job["spec"])
        run_job(spec, jobdir, job["input"], progress=lambda stage, message: write_status(jobdir, stage=stage, message=message),
                max_size_m=job.get("max_size_m", 0.5), max_weld_m=job.get("max_weld_m", 600.0), pool_options=job.get("pool_options"))
        write_status(jobdir, state="done", stage="done", message="finished", finished=time.time())
    except SpecError as e:
        write_status(jobdir, state="failed", error=str(e), finished=time.time())
    except Exception as e:                               # the person sees one line; the log keeps the rest
        traceback.print_exc()
        write_status(jobdir, state="failed", error=f"the run stopped with an internal error ({type(e).__name__}); nothing was produced",
                     finished=time.time())


if __name__ == "__main__":
    main(sys.argv[1])
