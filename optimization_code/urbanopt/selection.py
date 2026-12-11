"""Reproducible maximum-distance selection and boundary sensitivity."""
import numpy as np
from .common import array


def nondominated_mask(points):
    f = array(points, "objective pairs")
    if f.ndim != 2 or f.shape[1] != 2:
        raise ValueError("expected [N,2] minimization objective pairs")
    return np.array([not np.any(np.all(f <= row, axis=1) & np.any(f < row, axis=1))
                     for row in f], dtype=bool)


def knee_point(points, include_endpoints=True, trim_each_end=0, zero_tolerance=1e-12):
    f = array(points, "objective pairs")
    mask = nondominated_mask(f)
    ids = np.flatnonzero(mask)
    ids = np.array(sorted(ids, key=lambda i: (f[i, 0], f[i, 1], int(i))))
    if trim_each_end < 0:
        raise ValueError("negative trim count")
    if trim_each_end:
        ids = ids[trim_each_end:-trim_each_end]
    if len(ids) < 3:
        return {"defined": False, "reason": "fewer than three retained nondominated points"}
    retained = f[ids]
    lo, hi = retained.min(axis=0), retained.max(axis=0)
    span = hi - lo
    if np.any(span <= zero_tolerance):
        return {"defined": False, "reason": "zero objective range"}
    normalized = (retained - lo) / span
    p, q = normalized[0], normalized[-1]
    # A*x + B*y + C = 0 for the endpoint line.
    A, B = p[1]-q[1], q[0]-p[0]
    C = p[0]*q[1] - q[0]*p[1]
    denominator = np.hypot(A, B)
    distances = np.abs(A*normalized[:, 0] + B*normalized[:, 1] + C) / denominator
    eligible = np.arange(len(ids)) if include_endpoints else np.arange(1, len(ids)-1)
    maximum = float(distances[eligible].max())
    common = {"endpoint_indices": [int(ids[0]), int(ids[-1])],
              "endpoints_raw": f[[ids[0], ids[-1]]].tolist(),
              "endpoints_normalized": [p.tolist(), q.tolist()],
              "normalization_min": lo.tolist(), "normalization_max": hi.tolist(),
              "line_ABC": [float(A), float(B), float(C)],
              "retained_indices": ids.tolist(), "distances": distances.tolist(),
              "include_endpoints": include_endpoints, "trim_each_end": trim_each_end}
    if maximum <= zero_tolerance:
        return {"defined": False, "reason": "collinear front; no unique distance knee", **common}
    ties = eligible[np.isclose(distances[eligible], maximum, rtol=0, atol=zero_tolerance)]
    # Explicit tie rule: lower emissions, then lower cost, then input index.
    best = min(ties, key=lambda i: (retained[i, 0], retained[i, 1], int(ids[i])))
    return {"defined": True, "index": int(ids[best]), "objective_values": f[ids[best]].tolist(),
            "normalized_coordinates": normalized[best].tolist(),
            "maximum_distance": maximum, **common}


def boundary_sensitivity(solutions):
    if len(solutions) < 3:
        return {"defined": False, "reason": "fewer than three feasible solutions"}
    f = np.array([[r["emission_kg"], r["cost_cny"]] for r in solutions])
    reports = {}
    for name, include, trim in [
            ("full_front", True, 0), ("endpoint_candidates_excluded", False, 0),
            ("one_solution_trimmed_at_each_end", True, 1)]:
        report = knee_point(f, include, trim)
        if report.get("defined"):
            report["bus_share"] = float(solutions[report["index"]]["shares"][3])
        reports[name] = report
    base = reports["full_front"]
    for report in reports.values():
        report["same_solution_as_full_front"] = (
            report["index"] == base["index"]
            if base.get("defined") and report.get("defined") else None)
    return reports
