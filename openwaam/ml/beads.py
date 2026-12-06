"""Bead width and height from process settings, learned from published single-bead measurements.

What to expect (tests in docs/ml.md): about 5 % error for a cell whose beads are in the training data, about 17 % for width
and 12 % for height on a cell the model has not seen, and a few of the cell's own beads bring that most of the way down.
Trained almost entirely on steel and stainless GMAW and CMT beads; one source each for titanium (cold-wire GTAW),
aluminium and magnesium, where it should not be relied on. It does not predict penetration.
"""
from __future__ import annotations

import re
from importlib import resources

import numpy as np

# Properties that let alloys share information. Round handbook-level values (conductivity near room temperature, liquidus,
# density), entered to rank the alloy groups; they are not a material database and have not been checked against a reference.
_GROUPS = (
    ("austenitic stainless", r"316|309|308|304|austenit", 15.0, 1700.0, 7950.0),
    ("duplex stainless", r"2209|2507|dss|duplex", 15.0, 1720.0, 7800.0),
    ("martensitic stainless", r"\b410\b|\b420\b|ss410|martensit", 25.0, 1780.0, 7750.0),
    ("Ti-6Al-4V", r"ti-?6|tc4|ti64", 7.0, 1920.0, 4430.0),
    ("aluminium", r"4047|4043|5356|2319|5183|\bal\b|alumin", 150.0, 880.0, 2680.0),
    ("magnesium", r"az61|az31|az91|magnes", 70.0, 890.0, 1800.0),
    ("5Cr steel", r"\bb6\b|b6c|5cr", 35.0, 1780.0, 7800.0),
    ("carbon / low-alloy steel", r"er70|er80|er90|er100|er110|er120|g3si|l-5\d|steel|hsla|80b2|megafil|rm535|low-carbon|low-alloy|mild", 45.0, 1790.0, 7850.0),
)
_FEATURES = ("logA", "logTS", "V", "I", "wire", "gtaw", "logk", "Tliq", "rho", "heat_per_melt")


def alloy_properties(alloy: str) -> dict:
    """The property group an alloy name falls in. Raises for a name that matches none, instead of guessing."""
    a = str(alloy).lower()
    for name, pat, k, tliq, rho in _GROUPS:
        if re.search(pat, a):
            return dict(group=name, conductivity_W_mK=k, liquidus_K=tliq, density_kg_m3=rho)
    raise ValueError(f"no property group for alloy {alloy!r}; known groups: " + ", ".join(g[0] for g in _GROUPS))


def _read(name):
    import pandas as pd
    with resources.files("openwaam.ml").joinpath("data", name).open("r", encoding="utf-8") as f:
        return pd.read_csv(f)


def load_sources():
    """One row per paper or dataset: reference (DOI or URL), alloy, process, beads extracted, beads used for training."""
    return _read("sources.csv")


def load_beads(screened: bool = True):
    """Published single-bead measurements as a DataFrame.

    Columns: source, alloy, process, family, wire_mm, wfs_m_min, ts_mm_s, V, I (empty where a paper does not give them),
    width_mm, height_mm, penetration_mm (few), deposit_mm2 (wire volume per bead length), fill (deposit / (width x height)),
    mass_ok, notes.

    screened=True keeps the beads that have wire feed, travel speed and wire size and whose section agrees with the wire fed
    (fill between 0.45 and 1.05, and a source median between 0.5 and 1.0). screened=False returns every extracted single
    bead, including sources that fail that check or lack a setting.

    The values were extracted from the papers' tables, partly by an automatic page reader; check a value against its
    source (load_sources) before reusing it.
    """
    b = _read("waam_beads.csv")
    b["notes"] = b["notes"].fillna("")
    return b[b.mass_ok.astype(bool)].reset_index(drop=True) if screened else b


def _features(d):
    import pandas as pd
    p = [alloy_properties(a) for a in d["alloy"]]
    k = np.array([q["conductivity_W_mK"] for q in p]); tliq = np.array([q["liquidus_K"] for q in p]); rho = np.array([q["density_kg_m3"] for q in p])
    wire = d["wire_mm"].to_numpy(float); wfs = d["wfs_m_min"].to_numpy(float); ts = d["ts_mm_s"].to_numpy(float)
    V = pd.to_numeric(d["V"], errors="coerce").to_numpy(float) if "V" in d else np.full(len(d), np.nan)
    I = pd.to_numeric(d["I"], errors="coerce").to_numpy(float) if "I" in d else np.full(len(d), np.nan)
    A = np.pi * wire**2 / 4 * (wfs * 1e3 / 60) / ts                       # wire volume per bead length, mm2
    if "deposit_mm2" in d:                                               # a measured deposit area, where a source gives one, takes precedence
        given = pd.to_numeric(d["deposit_mm2"], errors="coerce").to_numpy(float)
        A = np.where(np.isfinite(given), given, A)
    gtaw = d["process"].fillna("").str.contains("GTAW|TIG", case=False).to_numpy(float) if "process" in d else np.zeros(len(d))
    heat = V * I / ts / (rho * 1e-9 * 500.0 * (tliq - 300.0))             # arc energy per length over a melting-enthalpy scale; empty without V and I
    return pd.DataFrame(dict(logA=np.log(A), logTS=np.log(ts), V=V, I=I, wire=wire, gtaw=gtaw, logk=np.log(k), Tliq=tliq, rho=rho, heat_per_melt=heat),
                        index=d.index)[list(_FEATURES)]


class BeadModel:
    """Gradient-boosted estimate of bead width and height.

    >>> from openwaam.ml import BeadModel, load_beads
    >>> m = BeadModel().fit(load_beads())
    >>> m.predict("ER70S-6", wire_mm=1.2, wfs_m_min=4.0, ts_mm_s=6.0, V=17.8, I=164)
    {'width_mm': ..., 'height_mm': ..., 'in_range': True, 'calibrated': False}
    >>> m.calibrate(my_beads)        # a DataFrame of beads measured on your own cell, same columns as load_beads()
    """

    def __init__(self):
        self._models = None
        self._range = None
        self._empty = []
        self._offset = {"width_mm": 0.0, "height_mm": 0.0}
        self.calibrated = False

    def fit(self, beads):
        from sklearn.ensemble import HistGradientBoostingRegressor
        X = _features(beads)
        self._empty = [c for c in X.columns if X[c].isna().all()]      # an input no training bead has (often current) is left out of the fit
        X = X.drop(columns=self._empty)
        self._models = {t: HistGradientBoostingRegressor(random_state=0, max_iter=300, learning_rate=0.05, min_samples_leaf=5).fit(X, np.log(beads[t].to_numpy(float)))
                        for t in ("width_mm", "height_mm")}
        self._range = {c: (float(X[c].min()), float(X[c].max())) for c in ("logA", "logTS", "wire")}
        self.calibrate(None)
        return self

    def predict_frame(self, beads):
        """Width and height for a DataFrame of settings (columns alloy, wire_mm, wfs_m_min, ts_mm_s; optional V, I, process)."""
        import pandas as pd
        if self._models is None:
            raise RuntimeError("fit the model first: BeadModel().fit(load_beads())")
        X = _features(beads)
        Xm = X.drop(columns=self._empty)
        out = pd.DataFrame({t: np.exp(self._models[t].predict(Xm) + self._offset[t]) for t in ("width_mm", "height_mm")}, index=beads.index)
        out["in_range"] = np.logical_and.reduce([X[c].between(lo - 1e-9, hi + 1e-9) for c, (lo, hi) in self._range.items()])
        return out

    def predict(self, alloy, wire_mm, wfs_m_min, ts_mm_s, V=None, I=None, process="GMAW") -> dict:
        """Width and height of one bead. in_range is False when the wire volume per length, the travel speed or the wire
        size lies outside the training data; the numbers are then an extrapolation."""
        import pandas as pd
        row = pd.DataFrame([dict(alloy=alloy, wire_mm=wire_mm, wfs_m_min=wfs_m_min, ts_mm_s=ts_mm_s, V=np.nan if V is None else V,
                                 I=np.nan if I is None else I, process=process)])
        p = self.predict_frame(row).iloc[0]
        return dict(width_mm=float(p.width_mm), height_mm=float(p.height_mm), in_range=bool(p.in_range), calibrated=self.calibrated)

    def calibrate(self, beads) -> dict:
        """Fit one multiplying factor for width and one for height from beads measured on your own cell, and apply them to
        later predictions. A handful of beads removes most of the cell-to-cell offset (docs/ml.md). calibrate(None) removes it.

        Returns the two factors."""
        self._offset = {"width_mm": 0.0, "height_mm": 0.0}
        self.calibrated = False
        if beads is not None and len(beads):
            base = self.predict_frame(beads)
            for t in ("width_mm", "height_mm"):
                self._offset[t] = float(np.mean(np.log(beads[t].to_numpy(float)) - np.log(base[t].to_numpy(float))))
            self.calibrated = True
        return dict(width=float(np.exp(self._offset["width_mm"])), height=float(np.exp(self._offset["height_mm"])))
