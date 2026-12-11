"""TraCI phase plans, detector observations and Eq.6 control-period updates."""
from collections import deque
from copy import deepcopy
import numpy as np
from .signal_control import cycle_response, circular_time_difference, target_offset_s


def phase_durations(phases, coordinated_indices, cycle_s, split, other_minimum_s):
    coordinated = set(coordinated_indices)
    greens = {i for i, p in enumerate(phases) if any(c in p.state for c in "Gg")
              and not any(c in p.state for c in "yY")}
    other = sorted(greens-coordinated)
    if not coordinated or not coordinated <= greens or not other:
        raise ValueError("identify coordinated and noncoordinated green phases")
    fixed = set(range(len(phases)))-greens
    durations = np.array([float(p.duration) for p in phases])
    coordinated_time = split*cycle_s
    other_time = cycle_s-durations[list(fixed)].sum()-coordinated_time
    if other_time < other_minimum_s*len(other) or coordinated_time <= 0:
        raise ValueError("cycle/split leaves insufficient noncoordinated green time")
    for indices, budget in [(sorted(coordinated), coordinated_time), (other, other_time)]:
        weights = durations[indices]/durations[indices].sum()
        durations[indices] = budget*weights
    if np.any(durations[other] < other_minimum_s-1e-9):
        raise ValueError("noncoordinated phase minimum violated")
    return durations


class SignalController:
    def __init__(self, connection, settings, signal_settings, network, candidate, begin_s):
        self.c, self.s, self.parameters, self.network = connection, settings, signal_settings, network
        self.plan = deepcopy(candidate)
        self.ids = list(settings["tls_ids"])
        n = len(self.ids)
        if n != signal_settings.n_intersections:
            raise ValueError("TLS mapping must match the signal decision vector")
        for name in ("coordinated_phase_indices", "detector_ids", "coordinated_edges"):
            if len(settings[name]) != n:
                raise ValueError("incomplete signal mapping: "+name)
        if len(settings["progression_edges"]) != n-1:
            raise ValueError("one progression edge group per adjacent intersection pair required")
        self.base = []
        for tls in self.ids:
            active = connection.trafficlight.getProgram(tls)
            self.base.append(deepcopy(next(p for p in connection.trafficlight.getAllProgramLogics(tls)
                                           if p.programID == active)))
        self.previous_cycle_s = float(sum(p.duration for p in self.base[0].phases))
        self.cycle = float(candidate["cycle_s"])
        self.period = float(settings["control_period_s"])
        if self.period <= 0 or not .5 <= float(settings["gamma"]) <= 1.2:
            raise ValueError("positive control period and gamma in [0.5,1.2] required")
        if not .1 <= float(settings["delta"]) <= .3:
            raise ValueError("delta must be in [0.1,0.3]")
        if settings["density_reference_veh_km"] <= 0:
            raise ValueError("positive density normalization reference required")
        self.last_update, self.next_update = begin_s, begin_s+self.period
        self.records, self.clearance_events = [], []
        self.observed_cycles, self.last_green_start = [], None
        self.previous_phase = None
        self.events = [deque() for _ in self.ids]
        self.seen = set()
        self.total_counts = np.zeros(n)
        self.density_integral = self.density_seconds = 0.
        self.pending = None
        self.pending_response = None
        self.change_at = None
        self.state = "running"
        self.stage_end = None
        self.yellow_s = max((float(p.duration) for b in self.base for p in b.phases
                             if any(c in p.state for c in "yY")), default=0.)
        self.all_red_s = max((float(p.duration) for b in self.base for p in b.phases
                              if set(p.state.lower()) <= {"r"}), default=0.)
        self._apply(begin_s, self.cycle, {"initial_candidate": True})

    def _speeds(self):
        speeds = []
        for group in self.s["progression_edges"]:
            data = []
            for edge in group:
                count = self.c.edge.getLastStepVehicleNumber(edge)
                speed = self.c.edge.getLastStepMeanSpeed(edge)*3.6
                if count > 0 and speed > 0:
                    data.extend([speed]*count)
            indices = [self.network.edge_ids.index(edge) for edge in group]
            speeds.append(float(np.mean(data)) if data else float(
                np.mean(self.network.free_speed_kmh[indices])))
        return np.asarray(speeds)

    def _apply(self, now, cycle, information):
        n = len(self.ids)
        offsets = np.asarray(self.plan["offsets_s"]) % cycle
        absolute = np.r_[0., np.cumsum(offsets)] % cycle
        durations_by_tls = []
        for j, tls in enumerate(self.ids):
            logic = deepcopy(self.base[j])
            durations = phase_durations(logic.phases, self.s["coordinated_phase_indices"][j],
                                        cycle, self.plan["green_splits"][j],
                                        float(self.s["noncoordinated_phase_min_s"]))
            logic.programID, logic.type = "urbanopt", 0
            for phase, duration in zip(logic.phases, durations):
                phase.duration = phase.minDur = phase.maxDur = float(duration)
            # Offset zero denotes the start of the first coordinated green.
            first = int(self.s["coordinated_phase_indices"][j][0])
            phases = list(logic.phases)
            logic.phases = tuple(phases[first:]+phases[:first])
            durations = np.r_[durations[first:], durations[:first]]
            self.c.trafficlight.setProgramLogic(tls, logic)
            self.c.trafficlight.setProgram(tls, "urbanopt")
            position = (-absolute[j]) % cycle
            cumulative = np.cumsum(durations)
            index = min(int(np.searchsorted(cumulative, position, side="right")), len(durations)-1)
            self.c.trafficlight.setPhase(tls, index)
            self.c.trafficlight.setPhaseDuration(tls, float(cumulative[index]-position))
            durations_by_tls.append(durations.tolist())
        self.cycle = float(cycle)
        self.records.append({"time_s": float(now), "cycle_s": self.cycle,
                             "green_splits": list(self.plan["green_splits"]),
                             "offsets_s": offsets.tolist(),
                             "progression_link_speed_kmh": self._speeds().tolist(),
                             "phase_durations_s": durations_by_tls, **information})
        # The reference intersection has just entered phase zero.
        if self.last_green_start is not None and now > self.last_green_start+1e-8:
            self.observed_cycles.append(float(now-self.last_green_start))
        self.last_green_start, self.previous_phase = float(now), 0

    def _begin_clearance(self, now, target, information):
        # Use the existing program's transition durations for the plan change.
        yellow, red = self.yellow_s, self.all_red_s
        if yellow <= 0:
            raise ValueError("a yellow transition is required for dynamic plan changes")
        for tls in self.ids:
            state = self.c.trafficlight.getRedYellowGreenState(tls)
            self.c.trafficlight.setRedYellowGreenState(
                tls, "".join("y" if c in "GgyY" else "r" for c in state))
        self.pending = (target, information, red)
        self.state, self.stage_end = "yellow", now+yellow
        self.clearance_events.append({"time_s": float(now), "yellow_s": yellow, "all_red_s": red})

    def step(self, now, step_s):
        for j, detectors in enumerate(self.s["detector_ids"]):
            for detector in detectors:
                for vehicle, _, entry, _, _ in self.c.inductionloop.getVehicleData(detector):
                    key = (detector, vehicle, entry)
                    if key not in self.seen:
                        self.seen.add(key)
                        self.events[j].append((float(entry), vehicle))
                        self.total_counts[j] += 1
            while self.events[j] and self.events[j][0][0] < now-self.period:
                self.events[j].popleft()
        edges = sorted({e for group in self.s["coordinated_edges"] for e in group})
        length = sum(self.network.length_km[self.network.edge_ids.index(e)] for e in edges)
        if length <= 0:
            raise ValueError("positive coordinated road length required")
        density = sum(self.c.edge.getLastStepVehicleNumber(e) for e in edges)/length
        self.density_integral += density*step_s
        self.density_seconds += step_s
        phase = self.c.trafficlight.getPhase(self.ids[0])
        if self.state == "running" and phase == 0 and self.previous_phase != 0:
            start = now-self.c.trafficlight.getSpentDuration(self.ids[0])
            if self.last_green_start is not None:
                self.observed_cycles.append(float(start-self.last_green_start))
            self.last_green_start = float(start)
        self.previous_phase = phase
        if self.state == "running" and self.pending_response is not None:
            if now >= self.change_at-self.yellow_s-self.all_red_s-1e-8:
                ready = True
                for j, tls in enumerate(self.ids):
                    state = self.c.trafficlight.getRedYellowGreenState(tls)
                    if any(c in state for c in "Gg"):
                        first = self.s["coordinated_phase_indices"][j][0]
                        original_phase = (self.c.trafficlight.getPhase(tls)+first) % len(self.base[j].phases)
                        coordinated = self.s["coordinated_phase_indices"][j]
                        if original_phase in coordinated:
                            weight = (self.base[j].phases[original_phase].duration
                                      / sum(self.base[j].phases[i].duration for i in coordinated))
                            minimum = self.parameters.minimum_green_s[j]*weight
                        else:
                            minimum = float(self.s["noncoordinated_phase_min_s"])
                        if self.c.trafficlight.getSpentDuration(tls) < minimum-1e-8:
                            ready = False
                if ready:
                    target, information = self.pending_response
                    self._begin_clearance(now, target, information)
                    self.pending_response = None
                else:
                    self.change_at += self.cycle
        if self.state == "yellow" and now >= self.stage_end-1e-8:
            target, information, red = self.pending
            for tls in self.ids:
                self.c.trafficlight.setRedYellowGreenState(
                    tls, "r"*len(self.c.trafficlight.getRedYellowGreenState(tls)))
            self.state, self.stage_end = "red", now+red
        if self.state == "red" and now >= self.stage_end-1e-8:
            target, information, _ = self.pending
            self._apply(now, target, information)
            self.pending, self.state = None, "running"
        if self.state != "running" or self.pending_response is not None or now < self.next_update-1e-8:
            return
        q = np.array([len(events)*3600/self.period for events in self.events])
        rho = self.density_integral/max(self.density_seconds, 1e-12)
        raw = cycle_response(float(self.s["lost_time_s"]), float(self.s["gamma"]),
                             float(self.s["delta"]), float(np.sum(q/self.parameters.saturation_flow_veh_h)),
                             rho/float(self.s["density_reference_veh_km"]))
        lower = max(self.parameters.cycle_bounds_s[0], .8*self.cycle)
        upper = min(self.parameters.cycle_bounds_s[1], 1.2*self.cycle)
        target = float(np.clip(raw, lower, upper))
        information = {"equation6_cycle_s": raw, "density_veh_km": rho,
                       "normalized_density": rho/self.s["density_reference_veh_km"],
                       "coordinated_flow_veh_h": q.tolist()}
        self.last_update, self.next_update = now, now+self.period
        self.density_integral = self.density_seconds = 0.
        if abs(target-self.cycle) > 1e-6:
            self.pending_response = (target, information)
            self.change_at = self.last_green_start+self.cycle
            while self.change_at-self.yellow_s-self.all_red_s <= now:
                self.change_at += self.cycle
        else:
            self.records.append({**self.records[-1], "time_s": float(now), **information})

    def finish(self, duration_s):
        p = self.parameters
        violations = []
        for record in self.records:
            cycle = record["cycle_s"]
            splits = np.asarray(record["green_splits"])
            q = np.asarray(record.get("coordinated_flow_veh_h",
                                      self.total_counts*3600/duration_s))
            speed = np.asarray(record["progression_link_speed_kmh"])
            target = target_offset_s(p.intersection_distance_km,
                                     self.plan["greenwave_speed_kmh"], speed)
            violations.extend((p.minimum_green_s/cycle-splits).tolist())
            violations.extend((q/p.saturation_flow_veh_h-splits).tolist())
            violations.extend((splits-(1-p.noncoordinated_min_share)).tolist())
            violations.extend((np.abs(circular_time_difference(
                record["offsets_s"], target, cycle))/p.offset_tolerance_s-1).tolist())
        nominal = [r["cycle_s"] for r in self.records]
        sequence = np.r_[self.previous_cycle_s, nominal]
        violations.extend((np.abs(np.diff(sequence))/sequence[:-1]-.2).tolist())
        actual = self.observed_cycles
        # Include physical cycles, including any inter-plan clearance interval.
        if actual:
            sequence = np.r_[self.previous_cycle_s, actual]
            violations.extend((np.abs(np.diff(sequence))/sequence[:-1]-.2).tolist())
            violations.extend(((p.cycle_bounds_s[0]-np.asarray(actual))/p.cycle_bounds_s[0]).tolist())
            violations.extend(((np.asarray(actual)-p.cycle_bounds_s[1])/p.cycle_bounds_s[1]).tolist())
        return {"control_records": self.records, "clearance_events": self.clearance_events,
                "control_violations": violations, "observed_reference_cycles_s": actual,
                "cycle_trace_s": nominal, "previous_cycle_s": self.previous_cycle_s,
                "coordinated_flow_veh_h": (self.total_counts*3600/duration_s).tolist()}
