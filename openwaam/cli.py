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
    ap.add_argument("command", choices=sorted(STAGES) + ["cosim", "from-image", "materials", "cases", "robots", "certify", "verify", "serve"],
                    help="serve = web server where a part (STL or photo) is uploaded, planned and its build simulated; certify = plan and simulate a part (STL), map possible defects, check acceptance limits and write a sealed build record; "
                         "verify = recompute the seal and file hashes of a build record; from-image = photo of an impeller to model, robot program, thermal maps and defect indicators; cosim = robot (PyBullet) and melt-pool solver coupled both ways; "
                         "run = every stage enabled in the case file; plan = toolpath + robot only; "
                         "thermal / distortion = part-scale models; meltpool = single-bead CFD")
    ap.add_argument("case", nargs="?", help="case file (YAML) or the name of a built-in case; "
                                            "with 'cases <name>' the case file is printed")
    ap.add_argument("-o", "--out", default=None, help="output directory (default: out/<case name>)")
    ap.add_argument("-q", "--quiet", action="store_true")
    ap.add_argument("--diameter", "--size", dest="diameter", type=float,
                    help="from-image: outer diameter (impeller) or largest extent in the photo (other kinds), m")
    ap.add_argument("--kind", default="impeller", choices=["impeller", "auto", "extrude", "revolve", "learned", "mesh"],
                    help="from-image: impeller template; silhouette routes (auto, extrude, revolve); "
                         "learned = image-to-3-D model; mesh = the input is a mesh file")
    ap.add_argument("--backend", default="trellis2-space", choices=["trellis2-space", "trellis2-local"],
                    help="from-image --kind learned: where TRELLIS.2 runs")
    ap.add_argument("--space", help="from-image --backend trellis2-space: Space id or URL (default: the official demo)")
    ap.add_argument("--host", default="127.0.0.1", help="serve: address to listen on (0.0.0.0 for every interface)")
    ap.add_argument("--port", type=int, default=8000, help="serve: port")
    ap.add_argument("--jobs", default="openwaam_jobs", help="serve: folder for uploads and results")
    ap.add_argument("--height", type=float, help="from-image --kind extrude: thickness of the part, m")
    ap.add_argument("--bore", type=float, default=0.0, help="from-image --kind revolve: radius of a through bore, m")
    ap.add_argument("--material", default="IN718", help="from-image: alloy (see 'openwaam materials')")
    ap.add_argument("--index", type=int, default=0, help="from-image: which part, if the photo shows several")
    ap.add_argument("--voxel", type=float, default=4e-3, help="from-image: thermal voxel size, m")
    ap.add_argument("--interpass", type=float, default=473.15, help="from-image: interpass temperature limit, K")
    ap.add_argument("--criteria", help="certify: YAML file of acceptance limits (see openwaam.certify.AcceptanceCriteria)")
    ap.add_argument("--distortion", default="isotropic", choices=["wall", "block", "isotropic", "none"],
                    help="certify: distortion setting; wall = single-bead walls, block = solid multi-bead sections")
    ap.add_argument("--part-id", help="certify: identifier written into the record")
    ap.add_argument("--operator", help="certify: who the record is for")
    ap.add_argument("--log", help="verify: CSV log of the real build to compare with the record (one row per layer)")
    ap.add_argument("--profile", action="append", default=[], help="trusted YAML overrides (repeatable)")
    ap.add_argument("--set", action="append", default=[], metavar="KEY=VALUE", help="override a named parameter")
    a = ap.parse_args(argv)
    if a.profile or a.set:
        from .overrides import apply_profiles, print_changes
        print_changes(apply_profiles(*a.profile, settings=a.set, workers=a.command == "serve"), file=sys.stderr)
    if a.command == "certify":
        from .certify import AcceptanceCriteria, certify_part
        from .solids import VoxelSolid
        if not a.case:
            ap.error("certify needs a part: an STL file")
        solid = VoxelSolid.from_stl(a.case)
        rec = certify_part(solid, material=a.material,
                           outdir=a.out or f"out/certify_{Path(a.case).stem}", voxel=a.voxel, interpass_temperature=a.interpass,
                           criteria=AcceptanceCriteria.from_file(a.criteria) if a.criteria else None,
                           distortion=None if a.distortion == "none" else a.distortion, part_id=a.part_id, operator=a.operator,
                           verbose=not a.quiet)
        print(f"{rec['verdict']}  ->  {a.out or f'out/certify_{Path(a.case).stem}'}/report.html")
        return 0 if rec["verdict"] == "meets the stated limits" else 2
    if a.command == "verify":
        from .certify import compare_with_log, verify_record
        if not a.case:
            ap.error("verify needs a record.json")
        v = verify_record(a.case)
        print("record intact" if v["ok"] else "record NOT intact:")
        for p in v["problems"]:
            print("  " + p)
        if a.log:
            rec = compare_with_log(a.case, a.log)
            print(f"as built: {rec['as_built']['verdict']} ({len(rec['as_built']['deviations'])} deviations); written to record_as_built.json")
        return 0 if v["ok"] else 2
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
    if a.command == "serve":
        try:
            from .server.app import serve
        except ImportError as e:
            raise SystemExit(f"the web server needs extra packages ({e.name}): pip install \"openwaam[server]\"") from None
        serve(a.host, a.port, a.jobs)
        return 0
    if a.command == "from-image":
        if not a.case or not a.diameter:
            ap.error("from-image needs an image file and --diameter")
        from .workflow import from_image, from_images
        out = a.out or "out/from_image"
        if a.kind == "impeller":
            est, plan, model, rep = from_image(a.case, a.diameter, material=a.material, outdir=out, index=a.index,
                                               voxel=a.voxel, interpass_temperature=a.interpass, verbose=not a.quiet)
        else:
            solid, plan, model, rep = from_images(a.case, a.diameter, kind=a.kind, height=a.height, bore=a.bore, backend=a.backend,
                                                  backend_options=({"space": a.space} if a.space else None),
                                                  material=a.material, outdir=out, voxel=a.voxel,
                                                  interpass_temperature=a.interpass, verbose=not a.quiet)
        if not a.quiet:
            score = "not resolved" if rep.score is None else f"{rep.score:.3f}"
            print(f"Defect score {score}. Results written to {out}/")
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
