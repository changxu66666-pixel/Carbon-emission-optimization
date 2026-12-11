"""Constrained pymoo NSGA-III for modal-share optimization."""
from dataclasses import dataclass
import numpy as np
from .common import Assessment, BASE_CHECKS, ConsecutiveStability, operating_cost_cny
from .demand import project_shares, vehicle_demand


@dataclass
class ModalAlgorithmSettings:
    population: int = 92
    generations: int = 200
    reference_directions: int = 92
    crossover_probability: float = .9
    crossover_eta: float = 30.
    mutation_eta: float = 20.
    mutation_probability_per_variable: float = .25  # 1/4 for four modal shares
    stability_tolerance: float = .01
    stability_changes: int = 10


class ModalEvaluator:
    # Fixed constraint dimension: two share checks, rounding, turnover, three base checks,
    # and a simulation-status check. Fixed coach and normalization enforced by repair.
    n_constraints = 8

    def __init__(self, settings, backend, emissions, simulation_seed):
        self.settings, self.backend, self.emissions = settings, backend, emissions
        self.simulation_seed = int(simulation_seed)
        self.cache = {}

    def evaluate(self, shares):
        key = tuple(float(v) for v in shares)
        if key in self.cache:
            return self.cache[key]
        s = self.settings
        try:
            demand = vehicle_demand(shares, s)
            result = self.backend.evaluate("modal", demand, self.simulation_seed)
            result.validate()
            turnover = float(np.asarray(result.mileage_veh_km) @ s.occupancy)
            g = np.array([
                s.bus_lower - shares[3], shares[3] - s.bus_upper,
                demand["passenger_trip_rounding_relative_error"]
                - s.passenger_rounding_relative_tolerance,
                abs(turnover / s.baseline_turnover - 1) - s.turnover_relative_tolerance,
                *[result.base_violations[k] for k in BASE_CHECKS], -1.])
            objectives = [self.emissions.mass_kg(result),
                          operating_cost_cny(result.mileage_veh_km,
                                             s.bus_unit_cost, s.external_unit_cost)]
            a = Assessment(objectives, g, bool(np.all(g <= 1e-9)),
                           details={"demand": demand, "turnover_person_km": turnover,
                                    "mileage_veh_km": list(result.mileage_veh_km),
                                    "simulation_metadata": result.metadata})
        except (ValueError, RuntimeError, OSError, TimeoutError) as exc:
            # Return an infeasible assessment when simulation or input validation fails.
            a = Assessment([1e12, 1e12], np.ones(self.n_constraints),
                           False, str(exc))
        self.cache[key] = a
        return a


def run_modal_nsga3(evaluator, optimizer_seed, algorithm_settings=None):
    from pymoo.core.problem import ElementwiseProblem
    from pymoo.core.repair import Repair
    from pymoo.algorithms.moo.nsga3 import NSGA3
    from pymoo.operators.crossover.sbx import SBX
    from pymoo.operators.mutation.pm import PM
    from pymoo.util.ref_dirs import get_reference_directions
    settings = algorithm_settings or ModalAlgorithmSettings()
    s = evaluator.settings
    if settings.reference_directions < 2 or settings.population < 4 or settings.generations < 1:
        raise ValueError("invalid NSGA-III settings")

    class ShareRepair(Repair):
        def _do(self, problem, X, **kwargs):
            return np.array([project_shares(x, s) for x in X])

    class Problem(ElementwiseProblem):
        def __init__(self):
            lo, hi = s.bounds
            super().__init__(n_var=4, n_obj=2, n_ieq_constr=evaluator.n_constraints, xl=lo, xu=hi)

        def _evaluate(self, x, out, *args, **kwargs):
            a = evaluator.evaluate(x)
            out["F"], out["G"] = a.objectives, a.violations

    # For TWO objectives, H partitions produce H+1 Das-Dennis directions.
    directions = get_reference_directions("das-dennis", 2,
                                         n_partitions=settings.reference_directions-1)
    algorithm = NSGA3(
        ref_dirs=directions, pop_size=settings.population,
        crossover=SBX(prob=settings.crossover_probability, eta=settings.crossover_eta),
        mutation=PM(prob=1., prob_var=settings.mutation_probability_per_variable,
                    eta=settings.mutation_eta),
        repair=ShareRepair(), eliminate_duplicates=True)
    algorithm.setup(Problem(), termination=("n_gen", settings.generations),
                    seed=int(optimizer_seed), verbose=False)
    stable = ConsecutiveStability(settings.stability_tolerance, settings.stability_changes)
    history = []
    while algorithm.has_next():
        algorithm.next()
        pop = algorithm.pop
        G, F = pop.get("G"), pop.get("F")
        feasible = np.all(G <= 1e-9, axis=1)
        minimum = float(F[feasible, 0].min()) if feasible.any() else None
        history.append({"generation": int(algorithm.n_gen-1),
                        "feasible_population": int(feasible.sum()),
                        "minimum_feasible_emission_kg": minimum})
        if stable.update(minimum):
            break
    result = algorithm.result()
    if result.X is None:
        return {"status": "no_feasible_solution", "solutions": [], "history": history}
    X = np.atleast_2d(result.X)
    solutions = []
    for x in X:
        a = evaluator.evaluate(x)
        if a.feasible:
            solutions.append({"shares": x.tolist(), "emission_kg": float(a.objectives[0]),
                              "cost_cny": float(a.objectives[1]),
                              "violations": a.violations.tolist(), **a.details})
    solutions.sort(key=lambda row: (row["emission_kg"], row["cost_cny"], row["shares"]))
    return {"status": "feasible" if solutions else "no_feasible_solution",
            "solutions": solutions, "history": history, "evaluations": len(evaluator.cache)}
