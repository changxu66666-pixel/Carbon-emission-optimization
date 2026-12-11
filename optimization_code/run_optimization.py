"""Run optimization with a project-specific case module."""
import argparse
import importlib
import importlib.metadata
import json
from pathlib import Path
from dataclasses import asdict
from urbanopt.signal_control import run_signal_ga
from urbanopt.modal_share import run_modal_nsga3, ModalAlgorithmSettings
from urbanopt.selection import boundary_sensitivity
from urbanopt.reporting import summarize_runs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case-module", required=True,
                        help="Private module exposing build_signal_problem/build_modal_problem")
    parser.add_argument("--scenario", required=True, choices=("signal", "modal"))
    parser.add_argument("--optimizer-seeds", required=True, type=int, nargs=10)
    parser.add_argument("--simulation-seed", required=True, type=int)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    if len(set(args.optimizer_seeds)) != 10:
        parser.error("provide ten distinct optimizer seeds")
    case = importlib.import_module(args.case_module)
    args.output.mkdir(parents=True, exist_ok=True)
    versions = {name: importlib.metadata.version(name)
                for name in ("numpy", "scipy", "scikit-opt", "pymoo")}
    records, full_records = [], []
    for seed in args.optimizer_seeds:
        factory = getattr(case, "build_"+args.scenario+"_problem")
        evaluator = factory(simulation_seed=args.simulation_seed)
        if getattr(evaluator.backend, "synthetic", False):
            raise ValueError("provide a SUMO/MOVES project backend")
        if evaluator.simulation_seed != args.simulation_seed:
            raise ValueError("case factory did not retain the requested fixed SUMO seed")
        if args.scenario == "signal":
            result = run_signal_ga(evaluator, seed)
        else:
            algorithm = (case.get_modal_algorithm_settings()
                         if hasattr(case, "get_modal_algorithm_settings") else
                         getattr(case, "modal_algorithm_settings", ModalAlgorithmSettings()))
            result = run_modal_nsga3(evaluator, seed, algorithm)
            result["boundary_sensitivity"] = boundary_sensitivity(result["solutions"])
        record = {"implementation": "reference implementation",
                  "scenario": args.scenario, "optimizer_seed": seed,
                  "simulation_seed": args.simulation_seed, "versions": versions, "result": result}
        (args.output/f"{args.scenario}_seed_{seed}.json").write_text(
            json.dumps(record, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
        records.append({"optimizer_seed": seed, "status": result["status"]})
        full_records.append(record)
    (args.output/"run_index.json").write_text(json.dumps(records, indent=2), encoding="utf-8")
    baseline = (case.get_study_baseline() if hasattr(case, "get_study_baseline")
                else getattr(case, "study_baseline", None))
    (args.output/"study_summary.json").write_text(
        json.dumps(summarize_runs(full_records, baseline), indent=2, allow_nan=False), encoding="utf-8")
    print(json.dumps(records))


if __name__ == "__main__":
    main()

