"""Machine-learning section of OpenWAAM (experimental).

Data-driven estimators trained on published measurements. They sit beside the simulation code and nothing in the
simulation depends on them: ``import openwaam`` does not load this section, and it needs two extra packages
(``pip install openwaam[ml]``: scikit-learn and pandas).

Contents

``load_beads``       published single-bead measurements (wire arc processes), screened by a mass balance
``load_sources``     the papers and datasets they come from
``BeadModel``        bead width and height from wire feed, travel speed, wire size, alloy, and optionally voltage and current;
                     can be calibrated to one cell with a few of its own beads
"""
from .beads import BeadModel, alloy_properties, load_beads, load_sources

__all__ = ["BeadModel", "alloy_properties", "load_beads", "load_sources"]
