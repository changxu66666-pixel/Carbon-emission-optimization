"""Exact class vehicle counts, detector-flow routing and explicit SUMO demand."""
from collections import Counter, defaultdict
from copy import deepcopy
from pathlib import Path
import xml.etree.ElementTree as ET
import numpy as np
from .demand import allocate_counts
from .sumo_tools import _run


def read_baseline(route_files, type_to_class, seed=0):
    rng = np.random.default_rng(seed)
    roots = [ET.parse(f).getroot() for f in route_files]
    routes, distributions, types = {}, {}, {}
    for root in roots:
        for e in root.findall("route"):
            routes[e.get("id")] = e.get("edges", "").split()
        for e in root.findall("routeDistribution"):
            distributions[e.get("id")] = e
        for e in root.findall("vType"):
            types[e.get("id")] = deepcopy(e)

    def edges_for(element):
        child = element.find("route")
        if child is not None:
            return child.get("edges", "").split()
        name = element.get("route")
        if name in routes:
            return routes[name]
        if name in distributions:
            d = distributions[name]
            candidates = d.findall("route")
            weights = np.array([float(r.get("probability", 1)) for r in candidates])
            selected = candidates[int(rng.choice(len(candidates), p=weights/weights.sum()))]
            return (selected.get("edges", "").split() or routes[selected.get("refId")])
        raise ValueError("baseline vehicle/flow needs an explicit resolved route")

    records = []
    for root in roots:
        for e in list(root.findall("vehicle"))+list(root.findall("flow")):
            type_id = e.get("type", "DEFAULT_VEHTYPE")
            if type_id not in type_to_class:
                raise ValueError("unmapped baseline SUMO type: "+type_id)
            edges = edges_for(e)
            if not edges:
                raise ValueError("empty baseline route")
            if e.tag == "vehicle":
                departures = [float(e.get("depart"))]
            else:
                begin, end = float(e.get("begin", 0)), float(e.get("end"))
                if e.get("number") is not None:
                    n = int(e.get("number"))
                elif e.get("vehsPerHour") is not None:
                    n = int(round(float(e.get("vehsPerHour"))*(end-begin)/3600))
                else:
                    raise ValueError("baseline flow needs number or vehsPerHour")
                departures = begin+(np.arange(n)+.5)*(end-begin)/max(n, 1)
            for i, depart in enumerate(departures):
                records.append({"id": e.get("id")+(f"_{i}" if e.tag == "flow" else ""),
                                "type": type_id, "class": int(type_to_class[type_id]),
                                "depart": float(depart), "edges": list(edges)})
    if len({r["id"] for r in records}) != len(records):
        raise ValueError("duplicate baseline vehicle IDs")
    return sorted(records, key=lambda r: (r["depart"], r["id"])), types


def write_routes(records, types, path):
    root = ET.Element("routes")
    for type_id in sorted({r["type"] for r in records}):
        if type_id == "DEFAULT_VEHTYPE" and type_id not in types:
            continue
        if type_id not in types:
            raise ValueError("missing vType definition: "+type_id)
        root.append(deepcopy(types[type_id]))
    for r in sorted(records, key=lambda r: (r["depart"], r["id"])):
        e = ET.SubElement(root, "vehicle", id=r["id"], type=r["type"],
                          depart=str(r["depart"]), departLane="best", departSpeed="max")
        ET.SubElement(e, "route", edges=" ".join(r["edges"]))
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    ET.ElementTree(root).write(path, encoding="utf-8", xml_declaration=True)
    return path


class DetectorRouter:
    """Use dfrouter route alternatives while preserving fixed OD/time weights.

    Detector counts follow passenger-weighted baseline paths. Candidate integer
    class totals are allocated to baseline OD/time cells by largest remainder;
    within each cell, routes are sampled from the dfrouter-generated catalogue.
    """
    def __init__(self, settings, baseline, network, occupancy, begin_s, end_s):
        self.s = settings
        self.network = network
        self.begin, self.end = begin_s, end_s
        self.period = float(settings["departure_period_s"])
        if self.period <= 0:
            raise ValueError("positive departure_period_s required")
        self.detectors = {}
        for e in ET.parse(settings["detector_file"]).getroot().iter():
            if e.tag in ("detectorDefinition", "inductionLoop"):
                lane = e.get("lane")
                if lane not in network.lane_to_edge:
                    raise ValueError("detector references unknown external lane")
                self.detectors[e.get("id")] = network.lane_to_edge[lane]
        if not self.detectors:
            raise ValueError("no routing detectors")
        cells_by_group = [defaultdict(float), defaultdict(float)]
        profile_by_group = [defaultdict(float), defaultdict(float)]
        self.type_counts = [Counter() for _ in range(4)]
        by_edge = defaultdict(list)
        for detector, edge in self.detectors.items():
            by_edge[edge].append(detector)
        for r in baseline:
            if not begin_s <= r["depart"] < end_s:
                continue
            t = int((r["depart"]-begin_s)//self.period)
            weight = float(occupancy[r["class"]])
            group = 1 if r["class"] == 2 else 0
            cells_by_group[group][(r["edges"][0], r["edges"][-1], t)] += weight
            self.type_counts[r["class"]][r["type"]] += 1
            for edge in r["edges"]:
                for detector in by_edge[edge]:
                    profile_by_group[group][(detector, t)] += weight/len(by_edge[edge])
        # Fixed coach demand retains its own OD/time distribution.
        # Car/taxi/bus reallocation preserves the remaining aggregate person OD.
        self.cells_by_class = [cells_by_group[0], cells_by_group[0],
                               cells_by_group[1], cells_by_group[0]]
        self.profile_by_class = [profile_by_group[0], profile_by_group[0],
                                 profile_by_group[1], profile_by_group[0]]
        if sum(cells_by_group[0].values()) <= 0 or sum(cells_by_group[1].values()) <= 0:
            raise ValueError("baseline has no passenger demand in the analysis window")

    def build(self, integer_counts, types, folder, seed):
        if len(integer_counts) != 4:
            raise ValueError("four integer class totals required")
        folder = Path(folder)
        folder.mkdir(parents=True, exist_ok=True)
        rng = np.random.default_rng(seed)
        records, logs = [], []
        for k, total in enumerate(integer_counts):
            if total != int(total) or total < 0:
                raise ValueError("nonnegative integer vehicle counts required")
            if total == 0:
                continue
            cell_weights, profile = self.cells_by_class[k], self.profile_by_class[k]
            cells = sorted(cell_weights)
            total_weight = sum(cell_weights.values())
            sub = folder/f"class_{k}"
            sub.mkdir(exist_ok=True)
            flow_file = sub/"detector_counts.csv"
            # Counts are per detector interval, not veh/h. Time is seconds below.
            with flow_file.open("w", encoding="utf-8", newline="") as f:
                f.write("Detector;Time;qPKW;qLKW;vPKW;vLKW\n")
                nt = int(np.ceil((self.end-self.begin)/self.period))
                for detector in sorted(self.detectors):
                    for t in range(nt):
                        count = int(np.floor(profile[(detector, t)]*total/total_weight+.5))
                        speed = float(self.s["routing_speed_kmh"])
                        f.write(f"{detector};{self.begin+t*self.period};{count};0;{speed};{speed}\n")
            routes, emitters = sub/"routes.xml", sub/"emitters.xml"
            command = [self.s["executable"], "--net-file", self.s["network_file"],
                       "--detector-files", self.s["detector_file"], "--measure-files", str(flow_file),
                       "--routes-output", str(routes), "--emitters-output", str(emitters),
                       "--vclass", self.s["vehicle_classes"][k], "--time-factor", "1",
                       "--time-step", str(self.period), "--seed", str(int(seed)),
                       "--include-unused-routes", "true"]
            command += list(self.s.get("extra_arguments", []))
            completed = _run(command, timeout_s=self.s.get("timeout_s", 3600))
            (sub/"router.log").write_text(completed.stdout+"\n"+completed.stderr, encoding="utf-8")
            catalogue = defaultdict(list)
            seen = set()
            for route in ET.parse(routes).getroot().iter("route"):
                edges = tuple(route.get("edges", "").split())
                if not edges or edges in seen:
                    continue
                if not set(edges) <= set(self.network.edge_ids):
                    raise ValueError("router produced unknown external road")
                seen.add(edges)
                catalogue[(edges[0], edges[-1])].append(
                    (edges, float(route.get("probability", 1))))
            allocations = allocate_counts(int(total), [cell_weights[c] for c in cells])
            type_ids = sorted(self.type_counts[k])
            if not type_ids:
                raise ValueError("baseline contains no SUMO type for an active class")
            type_weights = np.array([self.type_counts[k][t] for t in type_ids], dtype=float)
            type_weights /= type_weights.sum()
            serial = 0
            for (origin, destination, t), count in zip(cells, allocations):
                if count == 0:
                    continue
                alternatives = catalogue[(origin, destination)]
                if not alternatives:
                    raise ValueError(f"dfrouter has no route for class {k}, OD {origin}->{destination}")
                weights = np.array([a[1] for a in alternatives])
                if np.any(weights < 0) or weights.sum() <= 0:
                    raise ValueError("invalid dfrouter route probabilities")
                for depart in np.sort(rng.uniform(
                        self.begin+t*self.period, min(self.begin+(t+1)*self.period, self.end), count)):
                    edges = alternatives[int(rng.choice(len(alternatives), p=weights/weights.sum()))][0]
                    type_id = str(rng.choice(type_ids, p=type_weights))
                    records.append({"id": f"class{k}_{serial}", "class": k, "type": type_id,
                                    "depart": float(depart), "edges": list(edges)})
                    serial += 1
            logs.append({"class": k, "vehicles": serial, "dfrouter_routes": len(seen)})
        actual = np.bincount([r["class"] for r in records], minlength=4)
        if not np.array_equal(actual, integer_counts):
            raise ValueError("generated demand does not match candidate class totals")
        output = write_routes(records, types, folder/"candidate.rou.xml")
        return output, records, logs
