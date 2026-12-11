"""Ten-run statistics and selection of the run closest to median emission."""
import numpy as np


def summarize_runs(records, baseline=None):
    eligible, omitted = [], []
    for record in records:
        result = record["result"]
        if result["status"] != "feasible":
            omitted.append({"optimizer_seed": record["optimizer_seed"], "reason": result["status"]})
            continue
        if record["scenario"] == "signal":
            row = {"optimizer_seed": record["optimizer_seed"], "emission_kg": result["emission_kg"]}
        else:
            knee = result["boundary_sensitivity"].get("full_front", {})
            if not knee.get("defined"):
                omitted.append({"optimizer_seed": record["optimizer_seed"], "reason": "undefined knee"})
                continue
            solution = result["solutions"][knee["index"]]
            row = {"optimizer_seed": record["optimizer_seed"], "emission_kg": solution["emission_kg"],
                   "cost_cny": solution["cost_cny"], "bus_share": solution["shares"][3]}
        if baseline:
            if baseline.get("emission_kg", 0) <= 0:
                raise ValueError("positive baseline emission mass required")
            row["emission_reduction_pct"] = (1-row["emission_kg"]/baseline["emission_kg"])*100
            if "cost_cny" in row and "cost_cny" in baseline:
                if baseline["cost_cny"] <= 0:
                    raise ValueError("positive baseline cost required")
                row["cost_increase_pct"] = (row["cost_cny"]/baseline["cost_cny"]-1)*100
        eligible.append(row)
    if not eligible:
        return {"eligible_runs": [], "omitted_runs": omitted, "representative_seed": None}
    summary = {}
    for name in eligible[0]:
        if name == "optimizer_seed":
            continue
        values = np.array([row[name] for row in eligible])
        mean = float(values.mean())
        sd = float(values.std(ddof=1)) if len(values) > 1 else None
        summary[name] = {"mean": mean, "sample_standard_deviation": sd,
                         "coefficient_of_variation_pct":
                             sd/abs(mean)*100 if sd is not None and mean != 0 else None,
                         "minimum": float(values.min()), "maximum": float(values.max())}
    median = float(np.median([r["emission_kg"] for r in eligible]))
    representative = min(eligible, key=lambda r: (abs(r["emission_kg"]-median), r["optimizer_seed"]))
    return {"eligible_runs": eligible, "omitted_runs": omitted, "statistics": summary,
            "representative_seed": representative["optimizer_seed"],
            "representative_rule": "closest to median emission; ties resolved by lower seed"}
