"""Command line interface: ``openwaam <command> case.yaml``."""
from __future__ import annotations

import argparse
import sys

from pathlib import Path

from .pipeline import load_case, run_case

CASE_DIR = Path(__file__).parent / "cases"


def builtin_cases():
    return sorted(p.stem for p in CASE_DIR.glob("*.yaml"))


def resolve_case(name):
    """A path to a YAML file, or the name of a case shipped with the package."""
    p = Path(name)
    if p.exists():
        return p
    q = CASE_DIR / (p.stem + ".yaml")
    if q.exists():
        return q
    raise SystemExit(f"case {name!r} not found. Built-in cases: {', '.join(builtin_cases())}")

STAGES = {
    "run": ("meltpool", "plan", "thermal", "distortion"),
    "plan": ("plan",),
    "thermal": ("plan", "thermal"),
    "distortion": ("plan", "thermal", "distortion"),
    "meltpool": ("meltpool",),
}


def main(argv=None):
    ap = argparse.ArgumentParser(prog="openwaam", description=__doc__)
    ap.add_argument("command", choices=sorted(STAGES) + ["cosim", "materials", "cases", "robots"],
                    help="cosim = robot (PyBullet) and melt-pool solver coupled both ways; "
                         "run = every stage enabled in the case file; plan = toolpath + robot only; "
                         "thermal / distortion = part-scale models; meltpool = single-bead CFD")
    ap.add_argument("case", nargs="?", help="case file (YAML) or the name of a built-in case; "
                                            "with 'cases <name>' the case file is printed")
    ap.add_argument("-o", "--out", default=None, help="output directory (default: out/<case name>)")
    ap.add_argument("-q", "--quiet", action="store_true")
    a = ap.parse_args(argv)
    if a.command == "materials":
        from .materials import MATERIALS
        for k, m in MATERIALS.items():
            print(f"{k:12s} {m.name}: solidus {m.T_solidus:.0f} K, liquidus {m.T_liquidus:.0f} K, "
                  f"rho {m.rho:.0f} kg/m3")
        return 0
    if a.command == "cases":
        if a.case:
            print(resolve_case(a.case).read_text(), end="")
        else:
            for n in builtin_cases():
                first = (CASE_DIR / f"{n}.yaml").read_text().splitlines()[0].lstrip("# ")
                print(f"{n:24s} {first}")
            print("\nopenwaam cases <name> > my_case.yaml   copies one to edit")
        return 0
    if a.command == "robots":
        from .robot import ARMS, get_arm
        for n in ARMS:
            arm = get_arm(n)
            reach = max(float(abs(arm.fk(arm.q_home)[0, 3])), 0.0)
            print(f"{n:12s} {arm.name}, {arm.n} axes, TCP at home {reach:.2f} m from the base axis")
        return 0
    if not a.case:
        ap.error("a case file is required")
    case = load_case(resolve_case(a.case))
    if a.command == "cosim":
        from .pipeline import run_cosim
        out = a.out or f"out/{case.get('name', 'cosim')}"
        run_cosim(case, out, verbose=not a.quiet)
        if not a.quiet:
            print(f"\nresults written to {out}/")
        return 0
    if a.command == "meltpool":
        case.setdefault("meltpool", {})["enabled"] = True
        case = {k: v for k, v in case.items() if k != "part"}
    out = a.out or f"out/{case.get('name', 'case')}"
    run_case(case, out, stages=STAGES[a.command], verbose=not a.quiet)
    if not a.quiet:
        print(f"\nresults written to {out}/")
    return 0


if __name__ == "__main__":
    sys.exit(main())
