"""Validate profiles, launch isolated jobs, and summarise completion without streaming solver logs."""
from pathlib import Path
import concurrent.futures
import os
import shutil
import subprocess
import sys

tools = Path(__file__).resolve().parent
out = tools.parents[1] / "plan/results/best_guess_dec2026"
out.mkdir(exist_ok=True, parents=True)
env = dict(os.environ, NUMBA_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1",
           NUMBA_THREADING_LAYER="omp", MKL_NUM_THREADS="1", PYTHONUNBUFFERED="1")
cli = [sys.executable, tools / "override_defaults.py"]
jobs = [(group, str(case), i) for group, cases in {
    "impeller": ["Al-5356", "Ti-6Al-4V", "ER70S-6", "IN718", "316L"],
    "dellarre": ["idle2","idle30"], "pioneer": ["M1_"+str(x) for x in (60,0,30,90,120,240)],
    "elsokaty": [1,2,3]}.items() for case in cases for i in range(1,4)]


def directory(job):
    return out / "_".join(map(str,job))


def launch(job):
    group, case, i = job
    work = directory(job)
    if (work / "result.json").exists():
        return
    work.mkdir(exist_ok=True)
    args = []
    for name in (["pioneer_thermal","pioneer_defects"] if group=="pioneer" else [group]):
        profile = tools / "profiles" / ("best_"+name+("" if i==1 else f"_{i}")+".yaml")
        shutil.copy2(profile,work)
        args.extend(["-c",work / profile.name])
    with (work / "run.log").open("w") as log:
        subprocess.run(["git","-C",tools,"rev-parse","HEAD"],stdout=log)
        ret = subprocess.run(cli + ["run",*args,"--",tools/"posthoc_case.py",group,case],
                             cwd=work, env=env, stdout=log, stderr=subprocess.STDOUT)
        (work / "exit").write_text(str(ret.returncode))


if __name__ == "__main__":
    if sys.argv[1:] == ["launch"]:
        with (out/"checks.log").open("w") as log:
            for path in sorted((tools/"profiles").glob("best_*.yaml")):
                subprocess.run(cli+["check","-c",path],env=env,stdout=log,stderr=log,check=True)
        with concurrent.futures.ThreadPoolExecutor(max_workers=45) as pool:
            list(pool.map(launch,jobs))
    for family in sorted(set(x[0] for x in jobs)):
        dirs = [directory(j) for j in jobs if j[0]==family]
        done = [d for d in dirs if (d/"result.json").exists()]
        errors = [d.name for d in dirs if (d/"exit").exists() and (d/"exit").read_text()!="0"]
        prog = []
        for d in dirs:
            if d not in done and (d/"progress").exists():
                t, total, elapsed = map(float,(d/"progress").read_text().split())
                prog.append(round(100*t/(total+(1200 if family=="pioneer" else 900 if family=="impeller" else 0)),1))
        print(family,f"{len(done)}/{len(dirs)}",errors or "",sorted(prog))
