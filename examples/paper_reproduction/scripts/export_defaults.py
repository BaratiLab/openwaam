"""Run with a campaign-0.14.0 checkout on PYTHONPATH to refresh the archived defaults."""

import json
from dataclasses import asdict

import openwaam
from openwaam import Process
from openwaam.cosim import CouplingConfig
from openwaam.meltpool import MeltPoolConfig
from openwaam.partscale import ThermalConfig
from openwaam.robot.bullet import DriveModel

if openwaam.__version__ != "0.14.0":
    raise SystemExit("Use the campaign-0.14.0 checkout to export the original defaults")
classes = (DriveModel, CouplingConfig, ThermalConfig, MeltPoolConfig, Process)
print(json.dumps({cls.__name__: asdict(cls()) for cls in classes}, indent=2))
