"""Execute one SUMO/MOVES candidate through the request/response interface."""
import argparse
from dataclasses import asdict
import json
from pathlib import Path
from urbanopt.common import SimulationResult
from urbanopt.demand import ModalSettings
from urbanopt.signal_control import SignalSettings
from urbanopt.sumo_backend import SumoBackend, jsonable


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--settings", required=True, type=Path)
    parser.add_argument("--request", required=True, type=Path)
    parser.add_argument("--response", required=True, type=Path)
    args = parser.parse_args()
    try:
        data = json.loads(args.settings.read_text(encoding="utf-8-sig"))
        request = json.loads(args.request.read_text(encoding="utf-8-sig"))
        if request.get("schema_version") != 1:
            raise ValueError("request schema_version must be 1")
        backend_settings = data["sumo_backend"]
        backend_settings["run_moves_inventory"] = data["emissions"]["mode"] == "inventory"
        backend = SumoBackend(backend_settings,
            signal_settings=SignalSettings(**data["signal"]) if "signal" in data else None,
            modal_settings=ModalSettings(**data["modal"]) if "modal" in data else None)
        result = backend.evaluate(request["scenario"], request["candidate"], request["simulation_seed"])
    except Exception as exc:
        result = SimulationResult(None, None, None, None, None, {}, success=False, reason=str(exc))
    args.response.parent.mkdir(parents=True, exist_ok=True)
    args.response.write_text(json.dumps(jsonable(asdict(result)), indent=2, allow_nan=False),
                             encoding="utf-8")


if __name__ == "__main__":
    main()
