"""Validated simulation contracts and the objectives of Equations (1), (2), (16), (19).

Distance-based factors use kg CO2e/(vehicle km), and time uses hours.
Inventory mode directly sums the supplied MOVES mass outputs.
"""
from dataclasses import dataclass, field
from typing import Protocol
import numpy as np

BASE_CHECKS = ("flow_balance", "capacity", "speed_flow")


def array(value, name, shape=None, nonnegative=False):
    a = np.asarray(value, dtype=float)
    if not np.all(np.isfinite(a)):
        raise ValueError(f"{name}: non-finite input")
    if shape is not None and a.shape != shape:
        raise ValueError(f"{name}: expected {shape}, got {a.shape}")
    if nonnegative and np.any(a < 0):
        raise ValueError(f"{name}: negative input")
    return a


@dataclass
class SimulationResult:
    # q: [time, link, class]. v: common [time, link] or a transport [time, link,4].
    flow_veh_h: object
    speed_kmh: object
    length_km: object
    duration_h: object
    mileage_veh_km: object
    base_violations: dict
    success: bool = True
    reason: str = ""
    inventory_kg: object = None
    signal_flow_veh_h: object = None
    progression_link_speed_kmh: object = None
    previous_cycle_s: object = None
    cycle_trace_s: object = None
    metadata: dict = field(default_factory=dict)

    def validate(self):
        if not self.success:
            raise RuntimeError(self.reason or "simulation failed")
        q = array(self.flow_veh_h, "flow", nonnegative=True)
        if q.ndim != 3 or q.shape[2] != 4:
            raise ValueError("flow must have shape [T,L,4]")
        nt, nl, _ = q.shape
        v = array(self.speed_kmh, "speed", nonnegative=True)
        if v.shape == (nt, nl):
            v = np.broadcast_to(v[:, :, None], q.shape)
        elif v.shape != q.shape:
            raise ValueError("speed must have shape [T,L] or [T,L,4]")
        lengths = array(self.length_km, "length", (nl,), True)
        durations = array(self.duration_h, "duration", (nt,), True)
        if np.any(durations <= 0) or np.any(lengths <= 0):
            raise ValueError("positive durations and on-road link lengths required")
        array(self.mileage_veh_km, "simulated mileage", (4,), True)
        if set(self.base_violations) != set(BASE_CHECKS):
            raise ValueError("backend must report flow_balance, capacity, speed_flow checks")
        array([self.base_violations[k] for k in BASE_CHECKS], "base constraints")
        return q, v, lengths, durations


class Backend(Protocol):
    def evaluate(self, scenario: str, candidate: dict, simulation_seed: int) -> SimulationResult:
        """Run a fresh candidate simulation; return normalized g<=0 constraints."""
        ...


@dataclass
class EmissionModel:
    # [class, (quadratic, linear, constant)], required for polynomial mode.
    coefficients: object = None
    speed_range_kmh: object = None
    mode: str = "polynomial"

    def mass_kg(self, result):
        q, v, lengths, durations = result.validate()
        if self.mode == "inventory":
            if result.inventory_kg is None:
                raise ValueError("inventory mode requires actual MOVES mass output")
            return float(array(result.inventory_kg, "inventory mass", nonnegative=True).sum())
        if self.mode != "polynomial":
            raise ValueError("mode must be polynomial or inventory")
        coef = array(self.coefficients, "calibrated coefficients", (4, 3))
        lohi = array(self.speed_range_kmh, "calibration speed range", (2,), True)
        if lohi[1] <= lohi[0]:
            raise ValueError("invalid calibration speed range")
        active = q > 0
        # The manuscript uses a common link-time speed v_l,t in Eq.2.
        # A [T,L,4] transport array is accepted only if active classes agree.
        first_active = active.argmax(axis=2)
        link_speed = np.take_along_axis(v, first_active[:, :, None], axis=2)
        if np.any(active & ~np.isclose(v, link_speed, rtol=0, atol=1e-9)):
            raise ValueError("Eq.2 requires a common link-time mean speed for active classes")
        if np.any(active & ((v < lohi[0]) | (v > lohi[1]))):
            raise ValueError("speed outside fitted calibration range; extrapolation refused")
        active_speed = np.where(active, v, 0)
        factors = coef[:, 0] * active_speed**2 + coef[:, 1] * active_speed + coef[:, 2]
        if not np.all(np.isfinite(factors[active])):
            raise ValueError("non-finite fitted emission factor")
        if np.any(active & (factors < 0)):
            raise ValueError("negative fitted emission factor; calibration must be checked")
        # Eq.16: omega_k*x equals class flow q_k. No double weighting, no 1e-3.
        vkt = q * lengths[None, :, None] * durations[:, None, None]
        return float(np.sum(np.where(active, factors, 0) * vkt))


def operating_cost_cny(mileage, bus_unit_cost=15.85, external_unit_cost=4.78):
    q = array(mileage, "mileage", (4,), True)
    array([bus_unit_cost, external_unit_cost], "cost parameters", (2,), True)
    return float(bus_unit_cost * q[3] + external_unit_cost * (q[0] + q[1]))


def vehicle_weights(flow):
    q = array(flow, "flow", nonnegative=True)
    total = q.sum(axis=-1, keepdims=True)
    return np.divide(q, total, out=np.zeros_like(q), where=total > 0)


def base_constraints(flow_veh_h, incidence, net_demand_veh_h, capacities_veh_h,
                     flow_tolerance_veh_h, speed_kmh, free_speed_kmh, jam_density_veh_km,
                     speed_flow_tolerance_veh_h):
    """Eqs.3-5 residuals, scaled to dimensionless g<=0.

    Specify the flow-balance and fitted speed-flow residual tolerances in veh/h.
    """
    q = array(flow_veh_h, "total link flow", nonnegative=True)
    if q.ndim != 2:
        raise ValueError("total flow shape must be [T,L]")
    nt, nl = q.shape
    a = array(incidence, "node-link incidence")
    if a.ndim != 2 or a.shape[1] != nl:
        raise ValueError("invalid incidence matrix")
    demand = array(net_demand_veh_h, "node demand", (nt, a.shape[0]))
    cap = array(capacities_veh_h, "capacity", (nl,), True)
    vf = array(free_speed_kmh, "free speed", (nl,), True)
    kj = array(jam_density_veh_km, "jam density", (nl,), True)
    v = array(speed_kmh, "link speed", q.shape, True)
    if np.any(cap <= 0) or np.any(vf <= 0) or np.any(kj <= 0):
        raise ValueError("positive traffic parameters required")
    if flow_tolerance_veh_h <= 0 or speed_flow_tolerance_veh_h <= 0:
        raise ValueError("explicit positive residual tolerances required")
    predicted = kj * v * (1 - v / vf)
    return {
        "flow_balance": float(np.max(np.abs(q @ a.T - demand))
                              / flow_tolerance_veh_h - 1),
        "capacity": float(np.max(q / cap - 1)),
        "speed_flow": float(np.max(np.abs(q - predicted))
                            / speed_flow_tolerance_veh_h - 1),
    }


@dataclass
class Assessment:
    objectives: object
    violations: object
    feasible: bool
    reason: str = ""
    details: dict = field(default_factory=dict)


class ConsecutiveStability:
    def __init__(self, tolerance, changes=10):
        self.tolerance = tolerance
        self.changes = changes
        self.values = []

    def update(self, value):
        if value is None or not np.isfinite(value):
            self.values.clear()
            return False
        self.values.append(float(value))
        self.values = self.values[-(self.changes + 1):]
        if len(self.values) != self.changes + 1:
            return False
        a = np.asarray(self.values)
        return bool(np.all(np.abs(np.diff(a)) / np.maximum(np.abs(a[:-1]), 1e-12)
                           < self.tolerance))


class LaggedStability(ConsecutiveStability):
    """Signal stopping rule: compare current best with the best ten generations ago."""

    def update(self, value):
        super().update(value)
        if len(self.values) != self.changes + 1:
            return False
        return (abs(self.values[-1] - self.values[0])
                / max(abs(self.values[0]), 1e-12) < self.tolerance)
