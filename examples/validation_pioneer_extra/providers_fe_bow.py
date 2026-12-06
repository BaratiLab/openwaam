"""Plate bow in the providers' own FE distortion results (PIONEER, 3. CAE/Distortion/M1/M1_<d>/M1_<d>.vmap,
CalculiX 2.22), measured exactly as on the scans: parabola through the vertical displacement of the
plate-top nodes 3-10 mm from each long edge, sagitta at x = +-125 mm. For comparison only.
"""
import argparse, json, os, re
import h5py
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))


def bow(path):
    f = h5py.File(path, "r")
    g = f["VMAP/SIMULATION/GEOMETRY/1/POINTS"]
    X, Y, Z = (g["MYCOORDINATES_" + c][()] for c in "XYZ")
    states = sorted(int(re.sub(r"\D", "", k)) for k in f["VMAP/SIMULATION/VARIABLES"].keys())
    top = np.abs(Z) < 1e-3
    out = dict(file=os.path.basename(path), nodes=int(len(X)), states=len(states), per_state=[])
    for s in states:
        v = f[f"VMAP/SIMULATION/VARIABLES/STATE-{s}/1"]
        uz = v["DISP/MYVALUES_2"][()]
        T = v["NDTEMP/MYVALUES_0"][()]
        sag = {}
        for name, m in (("edge", top & (75 - np.abs(Y) >= 3) & (75 - np.abs(Y) <= 10)),
                        ("wall", top & (np.abs(Y) >= 12) & (np.abs(Y) <= 22))):
            p = np.polyfit(X[m], uz[m], 2)
            sag[name] = float(p[0] * 125.0 ** 2)
        out["per_state"].append(dict(state=s, T_max=float(T.max()), T_min=float(T.min()), uz_min_mm=float(uz.min()), uz_max_mm=float(uz.max()),
                                     edge_sagitta_mm=sag["edge"], wall_sagitta_mm=sag["wall"]))
    out["final"] = out["per_state"][-1]
    out["max_edge_sagitta_mm"] = max(p["edge_sagitta_mm"] for p in out["per_state"])
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=os.path.join(os.environ.get("PIONEER_ROOT", "."), "3. CAE", "Distortion", "M1"))
    ap.add_argument("--out", default=os.path.join(HERE, "results", "providers_fe_bow.json"))
    a = ap.parse_args()
    res = {}
    for d in (30, 60, 120):
        r = bow(os.path.join(a.root, f"M1_{d}", f"M1_{d}.vmap")); res[f"M1_{d}"] = r
        fz = r["final"]
        print(f"M1_{d}: {r['states']} states; final T {fz['T_min']:.0f}-{fz['T_max']:.0f}, uz {fz['uz_min_mm']:.3f}..{fz['uz_max_mm']:.3f} mm, "
              f"edge sagitta {fz['edge_sagitta_mm']:+.3f} mm, beside wall {fz['wall_sagitta_mm']:+.3f}; max over states {r['max_edge_sagitta_mm']:+.3f}")
    json.dump(res, open(a.out, "w"), indent=1)
