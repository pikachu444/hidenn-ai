"""Recompute E5 shape metrics from saved fields.

The first run measured the foot half-width only among nodes with y < 0.5 mm,
but in plane strain the bottom corner lifts off the wall and jets outward,
so that measure is ill-defined. Here: lateral spread = max final x of all
nodes, plus final length (max y).
"""
import json
from pathlib import Path

import numpy as np

R = Path(__file__).resolve().parents[1] / "reports" / "e5"
W, L = 3.2, 32.4
d = json.loads((R / "results.json").read_text())
ref = np.load(R / "reference.npz")
xr = ref["X"] + ref["u"]
d["ref"]["max_halfwidth"] = float(xr[:, 0].max())
for r in d["rows"]:
    f = np.load(R / f"{r['method']}_{r['mesh']}.npz")
    x = f["X"] + f["u"]
    r["max_halfwidth"] = float(x[:, 0].max())
    r["spread_err"] = abs(r["max_halfwidth"] - d["ref"]["max_halfwidth"]) / (d["ref"]["max_halfwidth"] - W)
(R / "results.json").write_text(json.dumps(d, indent=1))
print(d["ref"]["max_halfwidth"], d["ref"]["final_length"])
for r in d["rows"]:
    print(r["method"], r["mesh"], round(r["final_length"], 3), round(r["length_err"], 4), round(r["max_halfwidth"], 3),
          round(r["spread_err"], 4), round(r["mean_disp_err"], 3), round(r["ep_max"], 2), round(r["wall_s"], 1))
