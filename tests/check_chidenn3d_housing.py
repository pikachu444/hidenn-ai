"""Run a standalone housing check at a chosen mesh size."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "examples"))
from e10_chidenn_housing import check


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("h", type=float)
    parser.add_argument("kind", choices=["T4", "CH"])
    parser.add_argument("--save", type=Path, help="Save the CalculiX (T4) or C-HiDeNN (CH) field.")
    args = parser.parse_args()
    X, conn, u, stats = check(args.h, args.kind)
    if args.save:
        np.savez(args.save, X=X, conn=conn, u=u, stats=json.dumps(stats))
