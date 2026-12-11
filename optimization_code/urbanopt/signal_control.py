"""scikit-opt GA core for joint cycle, green-split, offset and progression speed.

The private backend applies each plan through TraCI and returns SUMO/MOVES
activity through the simulation interface.
"""
from dataclasses import dataclass
import numpy as np
from .common import array, Assessment, LaggedStability, BASE_CHECKS


def cycle_response(lost_time_s, gamma, delta, flow_ratio, rho):
    """Literal Eq.6: (T_L + gamma*delta)/(1 - Y + rho*delta).

    Call this helper from the simulation controller for dynamic cycle updates.
    Supply gamma*delta in seconds and rho*delta as a dimensionless value.
    The GA cycle variable is supplied separately in the candidate plan.
    """
    vals = array([lost_time_s, gamma, delta, flow_ratio, rho], "cycle response")
    denominator = 1 - vals[3] + vals[4] * vals[2]
    if denominator <= 0:
        raise ValueError("nonpositive Eq.6 denominator")
    return float((vals[0] + vals[1] * vals[2]) / denominator)


def circular_time_difference(a, b, cycle_s):
    if cycle_s <= 0:
        raise ValueError("cycle must be positive")
    return (np.asarray(a) - np.asarray(b) + cycle_s / 2) % cycle_s - cycle_s / 2


def target_offset_s(distance_km, progression_kmh, link_speed_kmh):
    if progression_kmh <= 0 or np.any(np.asarray(link_speed_kmh) <= 0):
        raise ValueError("positive speeds required for offsets")
    return 3600 * np.asarray(distance_km) * (1 / progression_kmh
                                            - 1 / np.asarray(link_speed_kmh))


@dataclass
class SignalSettings:
    saturation_flow_veh_h: object
    noncoordinated_min_share: object
    intersection_distance_km: object
    greenwave_speed_bounds_kmh: tuple
    baseline_emission_kg: float
    minimum_green_s: tuple = (45., 45., 45., 37.)
    cycle_bounds_s: tuple = (60., 180.)
    offset_tolerance_s: float = 5.
    theta_min: float = .3
    theta_max: float = .9
    penalty_weight: float = 1e5
    population: int = 50
    generations: int = 200
    crossover_probability: float = .8
    mutation_probability: float = .1
    stability_tolerance: float = 1e-4
    stability_changes: int = 10
    initial_vectors: tuple = ()

    def __post_init__(self):
        array([self.baseline_emission_kg, self.penalty_weight, self.theta_min, self.theta_max,
               self.crossover_probability, self.mutation_probability], "signal settings",
              nonnegative=True)
        self.minimum_green_s = array(self.minimum_green_s, "minimum green", nonnegative=True)
        self.n_intersections = len(self.minimum_green_s)
        n = self.n_intersections
        if n < 2:
            raise ValueError("at least two coordinated intersections required")
        self.saturation_flow_veh_h = array(self.saturation_flow_veh_h, "saturation", (n,), True)
        self.noncoordinated_min_share = array(
            self.noncoordinated_min_share, "noncoordinated share", (n,), True)
        self.intersection_distance_km = array(
            self.intersection_distance_km, "distance", (n - 1,), True)
        if np.any(self.saturation_flow_veh_h <= 0):
            raise ValueError("positive saturation flows required")
        if np.any(self.noncoordinated_min_share >= 1):
            raise ValueError("noncoordinated shares must be <1")
        if not 0 < self.cycle_bounds_s[0] < self.cycle_bounds_s[1]:
            raise ValueError("invalid cycle bounds")
        if not 0 < self.greenwave_speed_bounds_kmh[0] < self.greenwave_speed_bounds_kmh[1]:
            raise ValueError("author-specified progression-speed bounds required")
        if self.baseline_emission_kg <= 0 or self.offset_tolerance_s <= 0:
            raise ValueError("positive baseline emissions and offset tolerance required")
        if self.population % 2 or self.population < 4 or self.generations < 1:
            raise ValueError("even population >=4 and positive generation count required")
        if not 0 <= self.theta_min <= self.theta_max <= 1:
            raise ValueError("invalid adaptive weight")
        if not 0 <= self.crossover_probability <= 1 or not 0 <= self.mutation_probability <= 1:
            raise ValueError("invalid GA probability")
        if self.penalty_weight <= 0:
            raise ValueError("positive penalty weight required")

    @property
    def bounds(self):
        n = self.n_intersections
        # Offsets encoded as fractions of the candidate cycle, always in [0,C).
        return (np.r_[self.cycle_bounds_s[0], np.zeros(n), np.zeros(n-1),
                      self.greenwave_speed_bounds_kmh[0]],
                np.r_[self.cycle_bounds_s[1], np.ones(n), np.ones(n-1),
                      self.greenwave_speed_bounds_kmh[1]])

    def decode(self, x):
        x = array(x, "signal chromosome", (2 * self.n_intersections + 1,))
        n = self.n_intersections
        return {"cycle_s": float(x[0]), "green_splits": x[1:1+n].tolist(),
                "offsets_s": ((x[1+n:2*n] % 1) * x[0]).tolist(),
                "greenwave_speed_kmh": float(x[-1])}


class SignalEvaluator:
    def __init__(self, settings, backend, emissions, simulation_seed):
        self.settings, self.backend, self.emissions = settings, backend, emissions
        self.simulation_seed = int(simulation_seed)
        self.cache = {}

    def evaluate(self, x):
        key = tuple(float(v) for v in x)
        if key in self.cache:
            return self.cache[key]
        s = self.settings
        try:
            lo, hi = s.bounds
            x = array(x, "signal chromosome", lo.shape)
            if np.any(x < lo - 1e-9) or np.any(x > hi + 1e-9):
                raise ValueError("signal chromosome outside bounds")
            plan = s.decode(x)
            result = self.backend.evaluate("signal", plan, self.simulation_seed)
            result.validate()
            cycle = plan["cycle_s"]
            splits = np.asarray(plan["green_splits"])
            q = array(result.signal_flow_veh_h, "coordinated flows", (s.n_intersections,), True)
            speeds = array(result.progression_link_speed_kmh, "progression link speeds",
                           (s.n_intersections - 1,), True)
            if np.any(speeds <= 0):
                raise ValueError("zero progression link speed")
            target = target_offset_s(s.intersection_distance_km,
                                     plan["greenwave_speed_kmh"], speeds)
            offset_error = np.abs(circular_time_difference(plan["offsets_s"], target, cycle))
            # Check Eq.9 against the applied control-period cycle trace.
            if result.cycle_trace_s is None or result.previous_cycle_s is None:
                raise ValueError("backend must report previous cycle and applied cycle trace")
            trace = array(result.cycle_trace_s, "applied cycle trace", nonnegative=True)
            if trace.ndim != 1 or trace.size == 0:
                raise ValueError("empty applied cycle trace")
            previous = float(result.previous_cycle_s)
            if not np.isfinite(previous) or previous <= 0 or np.any(trace <= 0):
                raise ValueError("positive previous/applied cycles required")
            sequence = np.r_[previous, trace]
            g = np.r_[
                s.minimum_green_s / cycle - splits,                 # Eq.7
                q / s.saturation_flow_veh_h - splits,               # Eq.7
                splits - (1 - s.noncoordinated_min_share),          # Eq.10
                offset_error / s.offset_tolerance_s - 1,            # Eq.11, periodic
                np.abs(np.diff(sequence)) / sequence[:-1] - .2,    # Eq.9
                (s.cycle_bounds_s[0] - trace) / s.cycle_bounds_s[0],
                (trace - s.cycle_bounds_s[1]) / s.cycle_bounds_s[1],
                [result.base_violations[k] for k in BASE_CHECKS]]
            # Include checks from every applied control-period plan.
            control_g = array(result.metadata.get("control_violations", []),
                              "applied control constraints")
            g = np.r_[g, control_g]
            mass = self.emissions.mass_kg(result)
            mismatch = float(np.mean(np.abs(plan["greenwave_speed_kmh"] - speeds) / speeds))
            a = Assessment([mass, mismatch], g, bool(np.all(g <= 1e-9)),
                           details={"plan": plan, "simulation_metadata": result.metadata})
        except (ValueError, RuntimeError, OSError, TimeoutError) as exc:
            a = Assessment([float("inf"), float("inf")], np.array([1.]),
                           False, str(exc))
        self.cache[key] = a
        return a

    def fitness(self, x, theta):
        a = self.evaluate(x)
        if not np.all(np.isfinite(a.objectives)):
            return 1e12
        e, mismatch = a.objectives
        return float(theta * e / self.settings.baseline_emission_kg
                     + (1 - theta) * mismatch
                     + self.settings.penalty_weight * np.maximum(a.violations, 0).sum())


def run_signal_ga(evaluator, optimizer_seed):
    from sko.GA import GA
    s = evaluator.settings
    lo, hi = s.bounds
    # Encoding resolution: 1 s, 0.001 for shares/offset fractions, and 0.1 km/h.
    precision = np.r_[1., np.full(s.n_intersections, .001),
                      np.full(s.n_intersections-1, .001), .1]
    state = np.random.get_state()
    np.random.seed(int(optimizer_seed))
    history = []
    stable = LaggedStability(s.stability_tolerance, s.stability_changes)
    archive = {}
    try:
        ga = GA(func=lambda x: evaluator.fitness(x, s.theta_min), n_dim=len(lo),
                size_pop=s.population, max_iter=s.generations, prob_mut=s.mutation_probability,
                lb=lo, ub=hi, precision=precision)
        for row, initial in enumerate(s.initial_vectors[:s.population]):
            initial = array(initial, "initial signal vector", lo.shape)
            if np.any(initial < lo) or np.any(initial > hi):
                raise ValueError("initial signal vector outside bounds")
            encoded = []
            extended = ga.ub_extend if ga.int_mode else ga.ub
            for value, low, high, bits in zip(initial, ga.lb, extended, ga.Lind):
                n = int(round((value-low)/(high-low) * (2**int(bits)-1)))
                gray = n ^ (n >> 1)
                encoded.extend((gray >> shift) & 1 for shift in range(int(bits)-1, -1, -1))
            ga.Chrom[row] = encoded

        def crossover(algorithm):
            # Per-mating two-point crossover, p=.8, followed by library mutation.
            for i in range(0, algorithm.size_pop, 2):
                if np.random.random() < s.crossover_probability:
                    a, b = np.sort(np.random.randint(0, algorithm.len_chrom + 1, 2))
                    left = algorithm.Chrom[i, a:b].copy()
                    algorithm.Chrom[i, a:b] = algorithm.Chrom[i+1, a:b]
                    algorithm.Chrom[i+1, a:b] = left
            return algorithm.Chrom

        ga.register("crossover", crossover)
        for generation in range(s.generations):
            theta = s.theta_min + (s.theta_max - s.theta_min) * generation / max(s.generations-1, 1)
            ga.X = ga.chrom2x(ga.Chrom)
            ga.Y = np.array([evaluator.fitness(x, theta) for x in ga.X])
            for x in ga.X:
                archive[tuple(x)] = x.copy()
            best = int(ga.Y.argmin())
            elite = ga.Chrom[best].copy()
            # Re-evaluate all archived candidates at a COMMON terminal theta.
            # This avoids comparing incompatible scores from adaptive weights.
            feasible = [x for x in archive.values() if evaluator.evaluate(x).feasible]
            common_best = min((evaluator.fitness(x, s.theta_max) for x in feasible), default=None)
            current_best = min((float(ga.Y[i]) for i, x in enumerate(ga.X)
                                if evaluator.evaluate(x).feasible), default=None)
            history.append({"generation": generation+1, "theta": theta,
                            "population_best_penalized_fitness": float(ga.Y[best]),
                            "current_best_feasible_fitness": current_best,
                            "best_feasible_terminal_weight_fitness": common_best})
            # Follow the manuscript's lagged F_best(t) comparison using each
            # generation's own theta. Terminal-weight scores are for the final
            # archive ranking, not a substitute convergence statistic.
            if stable.update(current_best) or generation == s.generations-1:
                break
            ga.ranking()
            ga.selection()
            ga.crossover()
            ga.mutation()
            ga.Chrom[0] = elite
        feasible = [x for x in archive.values() if evaluator.evaluate(x).feasible]
        if not feasible:
            return {"status": "no_feasible_solution", "history": history,
                    "evaluations": len(evaluator.cache)}
        best = min(feasible, key=lambda x: evaluator.fitness(x, s.theta_max))
        a = evaluator.evaluate(best)
        return {"status": "feasible", "plan": s.decode(best),
                "emission_kg": a.objectives[0], "mean_relative_speed_mismatch": a.objectives[1],
                "fitness_at_theta_max": evaluator.fitness(best, s.theta_max),
                "simulation_metadata": a.details.get("simulation_metadata", {}),
                "violations": a.violations.tolist(), "history": history,
                "evaluations": len(evaluator.cache)}
    finally:
        np.random.set_state(state)
