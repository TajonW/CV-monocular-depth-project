"""Recompute the post-hoc CPU half-curve experiment from its image table."""
import argparse
import csv
import json
from pathlib import Path
from statistics import mean, median

import numpy as np


METHODS = ("raw", "fixed094", "curve", "half_curve")
METRICS = ("absrel", "rmse", "delta1")
TOLERANCE = 1e-12


def read_csv(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def assert_close(actual, expected):
    np.testing.assert_allclose(actual, expected, rtol=0, atol=TOLERANCE)


def regressions(rows, candidate, reference):
    deltas = [float(row[f"{candidate}_absrel"]) - float(row[f"{reference}_absrel"]) for row in rows]
    worse = [d for d in deltas if d > TOLERANCE]
    return dict(mean=mean(deltas), median=median(deltas), wins=sum(d < -TOLERANCE for d in deltas),
                losses=len(worse), ties=sum(abs(d) <= TOLERANCE for d in deltas),
                loss_p95=float(np.quantile(worse, .95)), loss_max=max(worse))


def verify(run, curve):
    rows = read_csv(run / "per_image.csv")
    old = {(r["matlab_id"], r["method"]): r for r in read_csv(curve / "per_image.csv")}
    scopes = {"cv240": rows, "exclude_initial_tuning_scenes": [
        row for row in rows if row["prior_tuning_scene"] == "False"]}
    expected_ids = {i for i, method in old if method == "raw"}
    if len(rows) != 240 or {r["matlab_id"] for r in rows} != expected_ids:
        raise ValueError("Half-curve predictions do not match the original 240-image CV selection")
    for row in rows:
        i = row["matlab_id"]
        valid = {int(row[f"{method}_valid_pixels"]) for method in METHODS}
        if len(valid) != 1 or min(valid) <= 0:
            raise ValueError(f"Half-curve valid pixel counts differ for image {i}")
        for method in METHODS[:-1]:
            frozen = old[i, method]
            for key in ("scene", "fold", "prior_tuning_scene"):
                if row[key] != frozen[key]:
                    raise ValueError(f"Half-curve scene or split differs for image {i}")
            if int(frozen["valid_pixels"]) not in valid:
                raise ValueError(f"Previous valid pixel count differs for image {i}")
            assert_close([float(row[f"{method}_{m}"]) for m in METRICS], [float(frozen[m]) for m in METRICS])
    summary = json.loads((run / "summary.json").read_text(encoding="utf-8"))
    receipt = {}
    for scope, group in scopes.items():
        target = summary[scope]
        coverage = (len(group), len({row["scene"] for row in group}))
        if coverage != (target["images"], target["scenes"]):
            raise ValueError(f"Half-curve scope differs for {scope}")
        for method in METHODS:
            for metric in METRICS:
                assert_close(mean(float(r[f"{method}_{metric}"]) for r in group), target["means"][method][metric])
        for reference, key in (("raw", "reductions_vs_raw"), ("fixed094", "reductions_vs_fixed094")):
            for method, expected in target[key].items():
                actual = regressions(group, method, reference)
                assert_close(list(actual.values()), [expected[name] for name in actual])
        receipt[scope] = {"images": coverage[0], "scenes": coverage[1]}
    return dict(status="passed", scope="Independent CSV aggregation and comparison to archived CV metrics",
                paired_cohorts=receipt)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--curve", type=Path, required=True)
    parser.add_argument("--receipt", type=Path)
    args = parser.parse_args()
    result = verify(args.run, args.curve)
    content = json.dumps(result, indent=2) + "\n"
    if args.receipt:
        with args.receipt.open("x", encoding="utf-8") as stream:
            stream.write(content)
    print(content, end="")


if __name__ == "__main__":
    main()

