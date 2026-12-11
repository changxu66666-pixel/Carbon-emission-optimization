"""Passenger-share -> vehicle counts -> explicit OD/departure demand.

Vehicle counts are rounded to integers and allocated across OD/departure
cells by the largest-remainder method.
"""
from dataclasses import dataclass
from pathlib import Path
import xml.etree.ElementTree as ET
import numpy as np
from .common import array
from . import CLASSES


@dataclass
class ModalSettings:
    passenger_trips: float
    capacity: object
    load_factor: object
    baseline_mileage_veh_km: object
    passenger_rounding_relative_tolerance: float
    turnover_relative_tolerance: float
    coach_share: float = 0.0651
    car_upper: float = 0.4843
    taxi_upper: float = 0.2667
    car_lower: float = 0.05
    taxi_lower: float = 0.05
    bus_lower: float = 0.4
    bus_upper: float = 1.0
    bus_unit_cost: float = 15.85
    external_unit_cost: float = 4.78

    def __post_init__(self):
        array([self.coach_share, self.car_upper, self.taxi_upper, self.car_lower,
               self.taxi_lower, self.bus_lower, self.bus_upper,
               self.bus_unit_cost, self.external_unit_cost,
               self.passenger_rounding_relative_tolerance, self.turnover_relative_tolerance],
              "modal settings", nonnegative=True)
        self.capacity = array(self.capacity, "capacity", (4,), True)
        self.load_factor = array(self.load_factor, "load_factor", (4,), True)
        self.baseline_mileage_veh_km = array(
            self.baseline_mileage_veh_km, "baseline mileage", (4,), True)
        if not np.isfinite(self.passenger_trips) or self.passenger_trips <= 0:
            raise ValueError("fixed passenger-trip demand must be positive")
        if np.any(self.capacity <= 0) or np.any(self.load_factor <= 0):
            raise ValueError("positive capacity and occupancy factors required")
        if np.any(self.load_factor > 1):
            raise ValueError("load factor must be <=1 in this no-overloading formulation")
        if self.passenger_rounding_relative_tolerance < 0 or self.turnover_relative_tolerance < 0:
            raise ValueError("negative tolerance")
        lo, hi = self.bounds
        if not 0 <= self.coach_share < 1 or np.any(lo > hi) or np.any(hi > 1):
            raise ValueError("invalid modal bounds")
        if lo.sum() > 1 + 1e-12 or hi.sum() < 1 - 1e-12:
            raise ValueError("share bounds admit no simplex")
        if self.baseline_turnover <= 0:
            raise ValueError("baseline passenger-km turnover must be positive")

    @property
    def occupancy(self):
        return self.capacity * self.load_factor

    @property
    def baseline_turnover(self):
        return float(self.occupancy @ self.baseline_mileage_veh_km)

    @property
    def bounds(self):
        return (np.array([self.car_lower, self.taxi_lower, self.coach_share, self.bus_lower]),
                np.array([self.car_upper, self.taxi_upper, self.coach_share, self.bus_upper]))


def project_shares(values, settings):
    """Euclidean projection onto the bounded four-mode simplex; coach fixed."""
    x = array(values, "modal shares", (4,)).copy()
    lo, hi = settings.bounds
    left, right = float(np.min(x - hi) - 1), float(np.max(x - lo) + 1)
    for _ in range(90):
        mid = (left + right) / 2
        if np.clip(x - mid, lo, hi).sum() > 1:
            left = mid
        else:
            right = mid
    x = np.clip(x - (left + right) / 2, lo, hi)
    x[2] = settings.coach_share
    if abs(x.sum() - 1) > 1e-10:
        raise ValueError("simplex projection failed")
    return x


def vehicle_demand(shares, settings):
    x = array(shares, "modal shares", (4,), True)
    lo, hi = settings.bounds
    if abs(x.sum() - 1) > 1e-9 or np.any(x < lo - 1e-9) or np.any(x > hi + 1e-9):
        raise ValueError("invalid modal-share vector")
    continuous = x * settings.passenger_trips / settings.occupancy  # Eq.14
    integer = np.floor(continuous + 0.5).astype(int)
    # Record the passenger-trip error introduced by integer rounding.
    realized = integer * settings.occupancy
    relative_error = float(np.max(np.abs(realized - x * settings.passenger_trips))
                           / settings.passenger_trips)
    return {"shares": x.tolist(), "continuous_vehicle_trips": continuous.tolist(),
            "integer_vehicle_trips": integer.tolist(),
            "passenger_trip_rounding_relative_error": relative_error,
            "occupancy_persons_per_vehicle": settings.occupancy.tolist()}


def allocate_counts(total, weights):
    w = array(weights, "OD/departure weights", nonnegative=True)
    if w.ndim != 1 or w.size == 0 or w.sum() <= 0 or total < 0:
        raise ValueError("invalid allocation")
    exact = int(total) * w / w.sum()
    n = np.floor(exact).astype(int)
    order = np.argsort(-(exact - n), kind="stable")
    n[order[:int(total) - int(n.sum())]] += 1
    return n


@dataclass(frozen=True)
class DemandCell:
    from_edge: str
    to_edge: str
    begin_s: float
    end_s: float
    weight: float


def write_sumo_trips(demand, cells, vehicle_type_ids, output, seed):
    """Write explicit typed trips for a PRIVATE router/assignment adapter.

    Use the generated trips with the project assignment adapter. For detector-
    flow routing with dfrouter, use the separate helper in sumo_tools.py.
    """
    if len(vehicle_type_ids) != 4 or len(set(vehicle_type_ids)) != 4 or not cells:
        raise ValueError("four distinct type IDs and baseline OD/departure cells required")
    if any(c.end_s <= c.begin_s or c.begin_s < 0 for c in cells):
        raise ValueError("invalid departure interval")
    rng = np.random.default_rng(seed)
    records = []
    for k, count in enumerate(demand["integer_vehicle_trips"]):
        allocations = allocate_counts(count, [c.weight for c in cells])
        serial = 0
        for cell, n in zip(cells, allocations):
            departures = np.sort(rng.uniform(cell.begin_s, cell.end_s, int(n)))
            for depart in departures:
                records.append((float(depart), {
                    "id": f"{CLASSES[k]}_{serial}", "type": vehicle_type_ids[k],
                    "depart": f"{depart:.6f}", "from": cell.from_edge, "to": cell.to_edge}))
                serial += 1
    root = ET.Element("routes")
    for _, attributes in sorted(records, key=lambda item: (item[0], item[1]["id"])):
        ET.SubElement(root, "trip", attributes)
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    ET.ElementTree(root).write(output, encoding="utf-8", xml_declaration=True)
    return output
