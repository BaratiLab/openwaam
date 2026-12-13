"""Rebuild the paper analysis and check the outputs against the archived results."""

import argparse
import hashlib
import json
import math
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def check_tables(output):
    # Compare normalized text to allow platform-specific line endings.
    expected = json.loads((ROOT / "data/table_checksums.json").read_text())
    for name, digest in expected.items():
        path = output / "tables" / name
        actual = hashlib.sha256(path.read_text(encoding="utf-8").encode()).hexdigest()
        if actual != digest:
            raise ValueError(f"Unexpected table contents in {path}")
    print(f"Matched {len(expected)} reference tables.")


def check_verification(output):
    actual = json.loads((output / "tables/verif.json").read_text())
    expected = json.loads((ROOT / "data/historical/verif.json").read_text())
    for key in ("erf_max_err_K", "bimetal_rel_err"):
        if not math.isclose(actual[key], expected[key], rel_tol=1e-5, abs_tol=1e-9):
            raise ValueError(f"Verification failed for {key}: {actual[key]}")
    for key in ("mean", "max"):
        if not math.isclose(actual["rosenthal"][key], expected["rosenthal"][key], rel_tol=1e-5):
            raise ValueError(f"Rosenthal {key} error differs from the reference")
    for row, ref in zip(actual["laplace"], expected["laplace"], strict=True):
        if not all(math.isclose(x, y, rel_tol=1e-5, abs_tol=1e-9) for x, y in zip(row, ref, strict=True)):
            raise ValueError(f"Laplace result differs from the reference: {row}")
    print("Matched all four verification cases.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output", type=Path, default=ROOT / "out", help="Output directory (default: out beside this script)"
    )
    parser.add_argument(
        "--skip-verification", action="store_true", help="Only rebuild the saved-result analyses and figures"
    )
    args = parser.parse_args()
    output = args.output.resolve()
    env = dict(os.environ, OPENWAAM_PAPER_OUTPUT=str(output), MPLBACKEND="Agg")
    env.setdefault("NUMBA_NUM_THREADS", "2")
    env.setdefault("OPENBLAS_NUM_THREADS", "1")

    def run(script):
        print(f"Running {script}", flush=True)
        subprocess.run([sys.executable, ROOT / "scripts" / script], env=env, check=True)

    for script in (
        "gen_tables.py",
        "gen_prospective_tables.py",
        "gen_posthoc.py",
        "make_prospective_figure.py",
        "make_selected_figures.py",
        "summary.py",
    ):
        run(script)
    check_tables(output)
    if not args.skip_verification:
        run("make_verif.py")
        check_verification(output)
    print(f"Results written to {output}")


if __name__ == "__main__":
    main()
