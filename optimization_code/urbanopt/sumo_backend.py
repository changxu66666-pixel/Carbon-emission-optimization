"""Candidate demand -> dfrouter -> TraCI -> activity -> emission-model inputs."""
from dataclasses import asdict
from pathlib import Path
import csv
import json
import tempfile
import time
import traceback
import uuid
import xml.etree.ElementTree as ET
import numpy as np
from .activity import write_measurements, read_activity
from .common import SimulationResult, base_constraints
from .network_model import RoadNetwork
from .routing import read_baseline, write_routes, DetectorRouter
from .traffic_control import SignalController
from .moves3 import ModeCollector, Moves3Runner


def jsonable(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, dict):
        return {k: jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [jsonable(v) for v in value]
    return value


class SumoBackend:
    synthetic = False

    def __init__(self, settings, signal_settings=None, modal_settings=None):
        self.s = settings
        self.signal_settings, self.modal_settings = signal_settings, modal_settings
        self.sumo = settings["sumo"]
        self.network = RoadNetwork.read(self.sumo["network_file"], settings["traffic_parameters"])
        self.begin, self.end = float(self.sumo["begin_s"]), float(self.sumo["end_s"])
        self.period = float(self.sumo["aggregation_period_s"])
        self.simulation_begin = float(self.sumo.get("simulation_begin_s", self.begin))
        self.step_s = float(self.sumo.get("step_s", 1.))
        if not self.simulation_begin <= self.begin < self.end or min(self.step_s, self.period) <= 0:
            raise ValueError("invalid simulation or aggregation period")
        if abs(round((self.end-self.simulation_begin)/self.step_s)*self.step_s
               -(self.end-self.simulation_begin)) > 1e-8:
            raise ValueError("simulation end must align with the simulation step")
        self.baseline, self.types = read_baseline(
            self.sumo["baseline_route_files"], settings["type_to_class"])
        self.baseline = [r for r in self.baseline if self.simulation_begin <= r["depart"] < self.end]
        self.class_types = [[t for t, k in settings["type_to_class"].items() if k == i] for i in range(4)]
        if any(not v for v in self.class_types):
            raise ValueError("map SUMO vehicle types to all four classes")
        self.router = None
        if modal_settings is not None:
            routing = dict(settings["routing"])
            routing["network_file"] = self.sumo["network_file"]
            self.router = DetectorRouter(routing, self.baseline, self.network,
                                         modal_settings.occupancy, self.begin, self.end)
        self.moves = Moves3Runner(settings["moves3"]) if "moves3" in settings else None
        if settings.get("run_moves_inventory", False) and not self.moves:
            raise ValueError("Inventory mode requires the moves3 backend settings")
        if self.moves and abs(self.step_s-1.) > 1e-9:
            raise ValueError("MOVES3 operating-mode trajectories use a one-second SUMO step")
        self.bins = self.moves.operating_bins() if self.moves else None
        self.run_directory = Path(settings["run_directory"]).resolve()
        self.run_directory.mkdir(parents=True, exist_ok=True)

    def _additional(self, folder, measurement_file, signal):
        outputs = [str(measurement_file)]
        known = set()
        for i, source in enumerate(self.sumo.get("additional_files", [])):
            tree = ET.parse(source)
            for e in tree.getroot().iter():
                if e.get("id"):
                    known.add(e.get("id"))
                if e.tag in {"edgeData", "laneData", "inductionLoop", "laneAreaDetector",
                              "multiEntryExitDetector"} and e.get("file"):
                    e.set("file", str(folder/f"extra_{i}_{Path(e.get('file')).name}"))
            destination = folder/f"additional_{i}.xml"
            tree.write(destination, encoding="utf-8", xml_declaration=True)
            outputs.append(str(destination))
        if signal:
            root = ET.Element("additional")
            definitions = ET.parse(self.s["signal_control"]["detector_definition_file"])
            for e in definitions.getroot().iter():
                if e.tag in ("detectorDefinition", "inductionLoop") and e.get("id") not in known:
                    ET.SubElement(root, "inductionLoop", id=e.get("id"), lane=e.get("lane"),
                                  pos=e.get("pos"), period="1",
                                  file=str(folder/"loop_measurements.xml"))
            file = folder/"loops.add.xml"
            ET.ElementTree(root).write(file, encoding="utf-8", xml_declaration=True)
            outputs.append(str(file))
        return outputs

    def evaluate(self, scenario, candidate, simulation_seed):
        import traci
        from traci import constants as tc
        folder = Path(tempfile.mkdtemp(prefix=scenario+"_", dir=self.run_directory))
        (folder/"candidate.json").write_text(json.dumps(candidate, indent=2), encoding="utf-8")
        connection = None
        try:
            if scenario == "modal":
                if self.router is None:
                    raise ValueError("modal settings required by the SUMO backend")
                routes, records, route_log = self.router.build(
                    candidate["integer_vehicle_trips"], self.types, folder/"demand", simulation_seed)
            elif scenario == "signal":
                if self.signal_settings is None:
                    raise ValueError("signal settings required by the SUMO backend")
                records, route_log = self.baseline, []
                routes = write_routes(records, self.types, folder/"baseline.rou.xml")
            else:
                raise ValueError("unknown optimization scenario")
            measurement, files = write_measurements(folder, self.class_types, self.network.edge_ids,
                                                     self.begin, self.end, self.period)
            additional = self._additional(folder, measurement, scenario == "signal")
            command = [self.sumo["executable"], "--net-file", self.sumo["network_file"],
                       "--route-files", str(routes), "--additional-files", ",".join(additional),
                       "--seed", str(int(simulation_seed)), "--begin", str(self.simulation_begin),
                       "--end", str(self.end), "--step-length", str(self.step_s),
                       "--tripinfo-output", str(folder/"tripinfo.xml"),
                       "--tripinfo-output.write-unfinished", "true",
                       "--time-to-teleport", "-1", "--no-step-log", "true"]
            command += list(self.sumo.get("extra_arguments", []))
            label = "urbanopt_"+uuid.uuid4().hex
            with (folder/"sumo.log").open("w", encoding="utf-8") as log:
                traci.start(command, label=label, stdout=log, doSwitch=False)
                connection = traci.getConnection(label)
                controller = SignalController(connection, self.s["signal_control"],
                    self.signal_settings, self.network, candidate, self.simulation_begin
                    ) if scenario == "signal" else None
                modes = ModeCollector(self.s["moves3"]["physics"], self.bins,
                    self.network.edge_ids, self.begin, self.end, self.period) if self.moves else None
                variables = [tc.VAR_ROAD_ID, tc.VAR_SPEED, tc.VAR_ACCELERATION, tc.VAR_TYPE]
                arrived, teleported, trajectory_rows = set(), set(), 0
                clock_start = time.monotonic()
                trajectory_handle = (folder/"trajectory.csv").open("w", encoding="utf-8", newline="")
                with trajectory_handle:
                    writer = csv.writer(trajectory_handle)
                    writer.writerow(["time_s", "vehicle_id", "class", "edge", "speed_m_s",
                                     "acceleration_m_s2"])
                    while connection.simulation.getTime() < self.end-1e-8:
                        if time.monotonic()-clock_start > self.sumo.get("timeout_s", 3600):
                            raise RuntimeError("SUMO candidate evaluation timed out")
                        previous_time = connection.simulation.getTime()
                        connection.simulationStep()
                        now = connection.simulation.getTime()
                        arrived.update(connection.simulation.getArrivedIDList())
                        teleported.update(connection.simulation.getStartingTeleportIDList())
                        for vehicle in connection.simulation.getDepartedIDList():
                            if vehicle in connection.vehicle.getIDList():
                                connection.vehicle.subscribe(vehicle, variables)
                        if controller:
                            controller.step(now, now-previous_time)
                        if modes or self.sumo.get("write_trajectory", False):
                            for vehicle, values in connection.vehicle.getAllSubscriptionResults().items():
                                if not values:
                                    continue
                                k = self.s["type_to_class"].get(values[tc.VAR_TYPE])
                                if k is None:
                                    raise ValueError("unmapped simulated vehicle type")
                                edge, speed, acceleration = (values[tc.VAR_ROAD_ID],
                                    values[tc.VAR_SPEED], values[tc.VAR_ACCELERATION])
                                if modes:
                                    grade = (self.s["moves3"]["link_attributes"].get(edge, {})
                                             .get("grade_percent", 0))
                                    modes.add(previous_time, vehicle, k, edge, speed, acceleration,
                                              now-previous_time, grade)
                                if self.sumo.get("write_trajectory", False):
                                    writer.writerow([previous_time, vehicle, k, edge, speed, acceleration])
                                    trajectory_rows += 1
                control = controller.finish(self.end-self.simulation_begin) if controller else {}
                version = connection.getVersion()
                connection.close()
                connection = None
            activity = read_activity(files, self.network, self.begin, self.end, self.period)
            demand = self.network.od_demand(records, self.begin, self.end, self.period)
            checks = base_constraints(activity.flow_veh_h.sum(axis=2), self.network.incidence,
                demand, self.network.capacity_veh_h, self.s["flow_tolerance_veh_h"],
                activity.speed_kmh, self.network.free_speed_kmh, self.network.jam_density_veh_km,
                self.s["speed_flow_tolerance_veh_h"])
            expected = {r["id"] for r in records}
            unfinished = len(expected-arrived)
            fraction = unfinished/max(len(expected), 1)
            if fraction > self.s["maximum_unfinished_fraction"]:
                raise RuntimeError("unfinished vehicle fraction exceeds the configured limit")
            if len(teleported) > int(self.s.get("maximum_teleported_vehicles", 0)):
                raise RuntimeError("teleported vehicle count exceeds the configured limit")
            inventory = (self.moves.run(activity, self.network, modes, folder/"moves3")
                         if self.s.get("run_moves_inventory", False) and self.moves else None)
            speeds = None
            if scenario == "signal":
                speeds = []
                for group in self.s["signal_control"]["progression_edges"]:
                    ids = [self.network.edge_ids.index(e) for e in group]
                    seconds = activity.sampled_seconds[:, ids].sum()
                    if seconds <= 0:
                        raise ValueError("no simulated activity on a progression link group")
                    speeds.append(float(activity.vkt_by_link[:, ids].sum()*3600/seconds))
            result = SimulationResult(
                flow_veh_h=activity.flow_veh_h, speed_kmh=activity.speed_kmh,
                length_km=self.network.length_km, duration_h=activity.durations_h,
                mileage_veh_km=activity.mileage_veh_km, base_violations=checks,
                inventory_kg=inventory, signal_flow_veh_h=control.get("coordinated_flow_veh_h"),
                progression_link_speed_kmh=speeds, previous_cycle_s=control.get("previous_cycle_s"),
                cycle_trace_s=control.get("cycle_trace_s"),
                metadata={"backend": "SUMO/TraCI", "sumo_version": list(version),
                          "simulation_seed": int(simulation_seed), "run_directory": str(folder),
                          "unfinished_vehicles": unfinished, "unfinished_fraction": fraction,
                          "teleported_vehicles": len(teleported), "routing": route_log,
                          "trajectory_rows": trajectory_rows,
                          "activity_scope": "external network edges; fixed analysis window",
                          "flow_definition": "Edie distance/(link length * interval duration)",
                          **control})
            result.validate()
            (folder/"response.json").write_text(json.dumps(jsonable(asdict(result)), indent=2,
                allow_nan=False), encoding="utf-8")
            if modes:
                rows = [{"interval": t, "edge": edge, "class": k, "opModeID": mode,
                         "vehicle_seconds": seconds}
                        for (t, edge, k, mode), seconds in sorted(modes.seconds.items())]
                (folder/"operating_modes.json").write_text(json.dumps(rows), encoding="utf-8")
            return result
        except Exception as exc:
            if connection is not None:
                try:
                    connection.close()
                except Exception:
                    pass
            (folder/"failure.txt").write_text(traceback.format_exc(), encoding="utf-8")
            raise RuntimeError(f"candidate failed in {folder.name}: {exc}") from exc
