"""Fit the four class-specific quadratic speed emission factors from MOVES curves."""
import csv
import json
from pathlib import Path
import numpy as np
from . import CLASSES


def fit_traffic_curves(csv_file):
    """CSV: edge,density_veh_km,speed_kmh,capacity_veh_h[,weight]."""
    groups = {}
    with open(csv_file, encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            groups.setdefault(row["edge"], []).append(
                [float(row["density_veh_km"]), float(row["speed_kmh"]),
                 float(row["capacity_veh_h"]), float(row.get("weight", 1))])
    result = {}
    for edge, rows in groups.items():
        values = np.asarray(rows)
        density, speed, capacity, weight = values.T
        if len(rows) < 2 or not np.isfinite(values).all() or (values < 0).any():
            raise ValueError("two or more finite observations per edge required")
        if (weight <= 0).any() or not np.allclose(capacity, capacity[0]) or capacity[0] <= 0:
            raise ValueError("positive weights and a consistent supplied edge capacity required")
        x = np.column_stack([np.ones(len(rows)), density])
        coef, _, rank, _ = np.linalg.lstsq(x*np.sqrt(weight[:, None]),
                                          speed*np.sqrt(weight), rcond=None)
        if rank != 2 or coef[0] <= 0 or coef[1] >= 0:
            raise ValueError("a positive free speed and decreasing speed-density fit are required")
        result[edge] = {"capacity_veh_h": float(capacity[0]), "free_speed_kmh": float(coef[0]),
                        "jam_density_veh_km": float(-coef[0]/coef[1])}
    if not result:
        raise ValueError("no traffic observations")
    return result


def export_curve_samples(response_files, output_csv):
    """Extract factor samples from matched native Inventory and SUMO activity."""
    rows = []
    for file in response_files:
        data = json.loads(Path(file).read_text(encoding="utf-8-sig"))
        if not data.get("success", True) or data.get("inventory_kg") is None:
            raise ValueError("successful SUMO/MOVES Inventory response required")
        q, mass = np.asarray(data["flow_veh_h"]), np.asarray(data["inventory_kg"])
        speed = np.asarray(data["speed_kmh"])
        length, duration = np.asarray(data["length_km"]), np.asarray(data["duration_h"])
        distance = q*length[None, :, None]*duration[:, None, None]
        if mass.shape != q.shape or speed.shape != q.shape[:2]:
            raise ValueError("matched [T,L,4] Inventory and [T,L] mean speed required")
        for t, l, k in np.argwhere(distance > 0):
            rows.append({"class": CLASSES[k], "speed_kmh": float(speed[t, l]),
                         "factor_kg_per_veh_km": float(mass[t,l,k]/distance[t,l,k]),
                         "weight": float(distance[t,l,k])})
    if not rows:
        raise ValueError("no positive-distance curve samples")
    output_csv = Path(output_csv)
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    with output_csv.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    return len(rows)


def fit_emission_curves(csv_file):
    """CSV: class,speed_kmh,factor_kg_per_veh_km[,weight]."""
    groups = {name: [] for name in CLASSES}
    with open(csv_file, encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            name = row["class"]
            if name not in groups:
                raise ValueError("unrecognized emission class: "+name)
            groups[name].append([float(row["speed_kmh"]),
                                 float(row["factor_kg_per_veh_km"]),
                                 float(row.get("weight", 1))])
    coefficients, diagnostics, ranges = [], {}, []
    for name, rows in groups.items():
        a = np.asarray(rows, dtype=float)
        if a.shape[0] < 3 or not np.isfinite(a).all() or (a < 0).any() or (a[:, 2] <= 0).any():
            raise ValueError("three or more finite nonnegative curve samples per class required")
        v, y, w = a.T
        if len(np.unique(v)) < 3:
            raise ValueError("three distinct speeds per class required")
        x = np.column_stack([v*v, v, np.ones_like(v)])
        coef, _, rank, _ = np.linalg.lstsq(x*np.sqrt(w[:, None]), y*np.sqrt(w), rcond=None)
        if rank != 3:
            raise ValueError("rank-deficient quadratic fit")
        predicted = x@coef
        candidates = [v.min(), v.max()]
        if coef[0] != 0 and v.min() <= -coef[1]/(2*coef[0]) <= v.max():
            candidates.append(-coef[1]/(2*coef[0]))
        if min(np.polyval(coef, candidates)) < 0:
            raise ValueError(f"negative fitted factor within calibration range for {name}")
        coefficients.append(coef.tolist())
        ranges.append((float(v.min()), float(v.max())))
        rss = float(np.sum(w*(predicted-y)**2))
        tss = float(np.sum(w*(y-np.average(y, weights=w))**2))
        diagnostics[name] = {"n": len(v), "rmse_kg_per_veh_km": float(np.sqrt(rss/w.sum())),
                             "r_squared": 1-rss/tss if tss > 0 else None,
                             "speed_range_kmh": list(ranges[-1])}
    common_range = [max(r[0] for r in ranges), min(r[1] for r in ranges)]
    if common_range[1] <= common_range[0]:
        raise ValueError("no common calibrated speed range across the four classes")
    return {"emissions": {"mode": "polynomial", "coefficients": coefficients,
                          "speed_range_kmh": common_range},
            "fit": {"method": "weighted quadratic least squares",
                    "factor_unit": "kg CO2e/(veh km)", "by_class": diagnostics}}


def main():
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input")
    parser.add_argument("--responses", nargs="+")
    parser.add_argument("--kind", choices=("emission","traffic"), default="emission")
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    path = Path(args.output)
    path.parent.mkdir(parents=True, exist_ok=True)
    if args.responses:
        export_curve_samples(args.responses, path)
    elif args.input:
        fitted = fit_traffic_curves(args.input) if args.kind == "traffic" else fit_emission_curves(args.input)
        path.write_text(json.dumps(fitted, indent=2, allow_nan=False),
                        encoding="utf-8")
    else:
        parser.error("provide --input for fitting or --responses for sample export")


if __name__ == "__main__":
    main()
