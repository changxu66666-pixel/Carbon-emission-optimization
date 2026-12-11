# Optimization code: user guide

Reference implementation of the signal-control GA and travel-mode NSGA-III,
with SUMO/TraCI simulation, detector-flow routing and MOVES 3.0.1 interfaces.

## 1. Install

Use Python 3.12. From this folder:

```console
python -m pip install -r requirements.txt -r requirements-sumo.txt
```

Install SUMO separately and locate its `sumo` and `dfrouter` executables.
Native MOVES execution uses a local MOVES 3.0.1 installation and its
MySQL/MariaDB databases.

## 2. Supply local project inputs

Prepare the external JSON settings described in [INTERFACE.md](INTERFACE.md).
Set `URBANOPT_PRIVATE_SETTINGS` to its absolute path. The settings contain the
emission model, signal and/or modal parameters, and the built-in SUMO backend.
The network, detector definitions, demand, fleet inputs and calibrated
parameters are read from local project files.

## 3. Run the optimization

Run `run_optimization.py` with the following required arguments:

| Argument | Setting |
|---|---|
| `--case-module` | `case_from_local_files` for the supplied settings loader |
| `--scenario` | `signal` for signal control; `modal` for travel-mode optimization |
| `--optimizer-seeds` | Ten distinct optimization seeds from the study settings |
| `--simulation-seed` | The fixed SUMO simulation seed |
| `--output` | Directory for optimization result files |

The full argument list is available through:

```console
python run_optimization.py --help
```

Signal optimization applies the candidate timing plan through TraCI, reads
detectors, updates cycles using Eq.6 and evaluates emission, speed matching
and feasibility. Modal optimization converts passenger shares into vehicle
trips, generates detector-based routes, runs SUMO and returns emission and
cost objectives for feasible candidates.

## 4. Prepare calibrated parameters

Use `urbanopt.calibration` for emission-factor and traffic-parameter fitting.
Its arguments are listed by:

```console
python -m urbanopt.calibration --help
```

| Operation | Required inputs |
|---|---|
| Emission-factor fitting | `--input`: curve CSV; `--output`: fitted-parameter JSON |
| Traffic-parameter fitting | `--kind traffic`, `--input`: observation CSV, `--output`: parameter JSON |
| Inventory curve extraction | `--responses`: native response JSON files; `--output`: curve CSV |

Emission-curve columns are `class,speed_kmh,factor_kg_per_veh_km,weight`.
Class names are `private_car,taxi,coach,bus`. Supply three or more distinct
speeds per class; the optional weight defaults to one.

Traffic-observation columns are
`edge,density_veh_km,speed_kmh,capacity_veh_h,weight`.
Use fitted emission parameters under `emissions` and fitted road parameters
under `sumo_backend.traffic_parameters` in the local settings file.

## 5. Read results

Each optimization seed produces a JSON result file. `run_index.json` lists
run status. `study_summary.json` contains repeated-run statistics and identifies
the run closest to median emission. Supply `study_baseline.emission_kg` and,
for cost comparisons, `study_baseline.cost_cny` to obtain percentage changes.

Signal output contains the initial GA plan, applied control-period plans,
Eq.6 responses and observed cycle lengths. Modal output contains the Pareto
solutions, converted vehicle demand, simulated mileage, emission mass, cost
and knee-point boundary treatments.

Candidate directories contain routing/demand files, class-specific activity
XML, SUMO logs and `response.json`. Native MOVES jobs also save project input
CSVs, generated RunSpecs and execution logs.

Units: emissions are kg CO2e over the analysis period, cost is CNY and mileage
is veh-km. Vehicle-class order is private car, taxi, coach, bus.

## Main files

| File | Use |
|---|---|
| `urbanopt/signal_control.py` | GA and signal fitness/constraints |
| `urbanopt/modal_share.py` | NSGA-III and modal-share fitness/constraints |
| `urbanopt/sumo_backend.py` | Candidate-to-simulation execution |
| `urbanopt/traffic_control.py` | TraCI plans, detector readings and Eq.6 updates |
| `urbanopt/routing.py` | Detector-count mapping, dfrouter and explicit demand |
| `urbanopt/activity.py` | Class mileage, flow and space-mean speed |
| `urbanopt/moves3.py` | Operating modes and MOVES 3.0.1 Inventory execution |
| `urbanopt/calibration.py` | Emission and traffic parameter fitting |
| `urbanopt/reporting.py` | Repeated-run statistics and representative run |
| `run_adapter.py` | Single-candidate request/response execution |
