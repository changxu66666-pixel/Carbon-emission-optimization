"""Command-line SUMO routing, simulation and mileage helpers."""
from pathlib import Path
import subprocess
import xml.etree.ElementTree as ET
import numpy as np


def _existing(*paths):
    for path in paths:
        if not Path(path).is_file():
            raise FileNotFoundError(path)


def _run(command, cwd=None, timeout_s=3600):
    try:
        result = subprocess.run([str(x) for x in command], cwd=cwd, shell=False,
                                capture_output=True, text=True, timeout=timeout_s)
    except subprocess.TimeoutExpired as exc:
        raise RuntimeError(f"{command[0]} timed out after {timeout_s}s") from exc
    if result.returncode:
        raise RuntimeError(f"{command[0]} failed: {result.stderr[-400:]}")
    return result


def run_dfrouter(executable, net_file, detector_file, measured_flow_file,
                 routes_output, emitters_output, seed, timeout_s=3600):
    """Detector-flow routing, as named in the manuscript.

    Provide the network, detector definitions and detector-flow measurements.
    The project adapter maps the candidate demand to those detector inputs.
    """
    _existing(net_file, detector_file, measured_flow_file)
    Path(routes_output).parent.mkdir(parents=True, exist_ok=True)
    Path(emitters_output).parent.mkdir(parents=True, exist_ok=True)
    _run([executable, "--net-file", Path(net_file).resolve(),
          "--detector-files", Path(detector_file).resolve(),
          "--measure-files", Path(measured_flow_file).resolve(),
          "--routes-output", Path(routes_output).resolve(),
          "--emitters-output", Path(emitters_output).resolve(),
          "--seed", int(seed)], timeout_s=timeout_s)
    _existing(routes_output, emitters_output)
    return Path(routes_output), Path(emitters_output)


def run_sumo(executable, config_file, tripinfo_output, seed, route_files=None,
             extra_arguments=(), timeout_s=3600):
    _existing(config_file)
    output = Path(tripinfo_output).resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    command = [executable, "-c", Path(config_file).resolve(), "--seed", int(seed),
               "--tripinfo-output", output, "--tripinfo-output.write-unfinished", "true"]
    if route_files:
        _existing(*route_files)
        command += ["--route-files", ",".join(str(Path(p).resolve()) for p in route_files)]
    command += list(extra_arguments)
    _run(command, timeout_s=timeout_s)
    _existing(output)
    return output


def trip_mileage_from_xml(path, vehicle_id_to_class):
    """Aggregate actual tripinfo routeLength (m -> veh km); no trip-length guess."""
    total = np.zeros(4)
    unfinished = 0
    seen = set()
    for _, element in ET.iterparse(path, events=("end",)):
        if element.tag != "tripinfo":
            continue
        vehicle = element.attrib["id"]
        if vehicle in seen:
            raise ValueError(f"duplicate vehicle in tripinfo: {vehicle}")
        seen.add(vehicle)
        if vehicle not in vehicle_id_to_class:
            raise ValueError(f"unknown vehicle in tripinfo: {vehicle}")
        k = vehicle_id_to_class[vehicle]
        if not isinstance(k, int) or not 0 <= k < 4:
            raise ValueError("vehicle mapping must use class indices 0..3")
        distance_m = float(element.attrib["routeLength"])
        if not np.isfinite(distance_m) or distance_m < 0:
            raise ValueError("invalid simulated mileage")
        total[k] += distance_m / 1000
        unfinished += float(element.attrib.get("arrival", "-1")) < 0
        element.clear()
    if set(vehicle_id_to_class) != seen:
        raise ValueError("tripinfo vehicle IDs do not match the candidate demand")
    return total, int(unfinished)

