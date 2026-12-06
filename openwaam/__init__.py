"""OpenWAAM: multi-scale simulation of wire arc additive manufacturing."""
from .materials import Material, get_material, MATERIALS
from .process import Process

__version__ = "0.14.0"
__all__ = ["Material", "get_material", "MATERIALS", "Process"]
