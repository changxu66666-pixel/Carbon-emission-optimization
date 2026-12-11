"""Build evaluators from a local project settings file.

Set URBANOPT_PRIVATE_SETTINGS to an absolute JSON path and specify the
project simulation adapter under its backend field.
"""
import json
import os
from pathlib import Path
from urbanopt.backends import CommandBackend
from urbanopt.common import EmissionModel
from urbanopt.demand import ModalSettings
from urbanopt.signal_control import SignalSettings, SignalEvaluator
from urbanopt.modal_share import ModalEvaluator
from urbanopt.modal_share import ModalAlgorithmSettings
from urbanopt.sumo_backend import SumoBackend


def _read():
    name = os.environ.get("URBANOPT_PRIVATE_SETTINGS")
    if not name:
        raise ValueError("Set URBANOPT_PRIVATE_SETTINGS to your actual private settings file")
    path = Path(name)
    if not path.is_absolute() or not path.is_file():
        raise ValueError("private settings must name an existing absolute file")
    data = json.loads(path.read_text(encoding="utf-8-sig"))
    model = EmissionModel(**data["emissions"])
    return data, model


def build_signal_problem(simulation_seed):
    data, model = _read()
    settings = SignalSettings(**data["signal"])
    if "sumo_backend" in data:
        data["sumo_backend"]["run_moves_inventory"] = model.mode == "inventory"
        backend = SumoBackend(data["sumo_backend"], signal_settings=settings)
    else:
        backend = CommandBackend(**data["backend"])
    return SignalEvaluator(settings, backend, model, simulation_seed)


def build_modal_problem(simulation_seed):
    data, model = _read()
    settings = ModalSettings(**data["modal"])
    if "sumo_backend" in data:
        data["sumo_backend"]["run_moves_inventory"] = model.mode == "inventory"
        backend = SumoBackend(data["sumo_backend"], modal_settings=settings)
    else:
        backend = CommandBackend(**data["backend"])
    return ModalEvaluator(settings, backend, model, simulation_seed)


def get_study_baseline():
    return _read()[0].get("study_baseline")


def get_modal_algorithm_settings():
    return ModalAlgorithmSettings(**_read()[0].get("modal_algorithm", {}))

