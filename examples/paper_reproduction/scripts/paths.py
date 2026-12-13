"""Portable paths for the paper analysis scripts."""

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REPO = ROOT.parents[1]
CAMPAIGN = REPO / "examples/revision_2026"
DATA = ROOT / "data"
OUTPUT = Path(os.environ.get("OPENWAAM_PAPER_OUTPUT", ROOT / "out")).resolve()
TABLES = OUTPUT / "tables"
FIGURES = OUTPUT / "figures"
for directory in (TABLES, FIGURES):
    directory.mkdir(exist_ok=True, parents=True)


def campaign_json(*parts):
    import json

    return json.loads(CAMPAIGN.joinpath(*parts).read_text(encoding="utf-8"))


def campaign_rows(*parts):
    import csv

    with CAMPAIGN.joinpath(*parts).open(encoding="utf-8", newline="") as src:
        return list(csv.DictReader(src))
