"""Applies OpenWAAM overrides at interpreter start-up in processes started by `override_defaults.py serve`.

The web server runs each job in a new process (`python -m openwaam.server.worker JOBDIR`). This file is on that
process's PYTHONPATH, so Python imports it before the worker and the overrides apply there too. It does nothing
unless OPENWAAM_OVERRIDES_SET (or OPENWAAM_OVERRIDES) is set. If applying fails, the process stops: a job must not
run silently with the package defaults when overrides were asked for.
"""
import os
import sys

if os.environ.get("OPENWAAM_OVERRIDES_SET") or os.environ.get("OPENWAAM_OVERRIDES"):
    try:
        sys.path.insert(0, os.environ["OPENWAAM_OVERRIDE_TOOLS"])
        import override_defaults as _od
        _rows = _od.apply_from_env()
        _jobdir = sys.argv[-1] if len(sys.argv) > 1 else ""
        if _jobdir and os.path.isfile(os.path.join(_jobdir, "job.json")):     # a server job: keep what was applied
            import json
            import time
            with open(os.path.join(_jobdir, "overrides_applied.json"), "w") as _f:
                json.dump(dict(overrides=_od.changes_json(_rows), applied=time.strftime("%Y-%m-%dT%H:%M:%S")), _f, indent=1, default=str)
    except Exception as _e:                                       # noqa: BLE001
        sys.stderr.write(f"openwaam overrides could not be applied in this process: {type(_e).__name__}: {_e}\n")
        os._exit(3)
