# Local project settings

The local settings file is read through `URBANOPT_PRIVATE_SETTINGS`. Use absolute
paths for project inputs, executable files and output directories.

## 1. Top-level fields

| Field | Meaning |
|---|---|
| `emissions` | `mode` and emission-model parameters |
| `signal` | `SignalSettings` for the signal scenario |
| `modal` | `ModalSettings` for the modal scenario |
| `sumo_backend` | Built-in simulation settings below |
| `modal_algorithm` | Optional `ModalAlgorithmSettings` overrides |
| `study_baseline` | Optional baseline `emission_kg` and `cost_cny` |

For `emissions.mode = "polynomial"`, supply `coefficients` with shape `[4,3]`
(quadratic, linear and constant terms) and `speed_range_kmh=[minimum,maximum]`.
The fitted factor has units kg CO2e/(veh-km). For `mode="inventory"`, configure
`sumo_backend.moves3`.

## 2. Signal and modal settings

Required signal fields:

- `saturation_flow_veh_h`: coordinated-direction saturation flows `[J]`;
- `noncoordinated_min_share`: retained noncoordinated green shares `[J]`;
- `intersection_distance_km`: adjacent-intersection distances `[J-1]`;
- `greenwave_speed_bounds_kmh`: `[minimum,maximum]`;
- `baseline_emission_kg`: baseline mass over the analysis period.

Optional signal fields include `minimum_green_s` (default 45/45/45/37 s),
`cycle_bounds_s` (60/180 s), `offset_tolerance_s` (5 s),
`population` (50), `generations` (200) and `initial_vectors`.
The initial vector order is cycle, J green splits, J-1 offset fractions, speed.

Required modal fields:

- `passenger_trips`: fixed passenger-trip demand;
- `capacity`: rated class passenger capacities `[4]`;
- `load_factor`: class load factors `[4]`;
- `baseline_mileage_veh_km`: baseline class mileage `[4]`;
- `passenger_rounding_relative_tolerance`: integer-demand rounding tolerance;
- `turnover_relative_tolerance`: passenger-km tolerance.

Effective occupancy is `capacity * load_factor`. Class order throughout is
private car, taxi, coach, bus. Share bounds and per-km costs are optional
`ModalSettings` fields. The default modal optimizer uses population 92 and
200 generations.

## 3. Built-in SUMO backend

The `sumo_backend` object contains:

- `run_directory`: root for separate candidate directories;
- `type_to_class`: map every baseline SUMO type ID to an integer 0..3;
- `traffic_parameters`: an object keyed by each external edge ID, with
  `capacity_veh_h`, `free_speed_kmh` and `jam_density_veh_km`;
- `flow_tolerance_veh_h`: allowed node-flow residual;
- `speed_flow_tolerance_veh_h`: allowed fitted flow-speed residual;
- `maximum_unfinished_fraction`: allowed unfinished fraction;
- `maximum_teleported_vehicles`: allowed count (default zero);
- `sumo` and the scenario-specific objects below.

The `sumo` object contains:

- `executable` and `network_file`;
- `baseline_route_files`: route/type files with explicit routes;
- `begin_s`, `end_s` and `aggregation_period_s`;
- optional `simulation_begin_s` for warm-up, `step_s` (default one),
  `additional_files`, `extra_arguments`, `timeout_s` and `write_trajectory`.

Baseline vehicle/flow routes are expanded and resolved before simulation.
Class-specific native edge measurements produce actual distance and sampled
vehicle-seconds. Flow is distance/(link length * interval duration); common
link speed is total distance/total vehicle time. Mileage and costs use the
same external-edge scope and analysis window.

## 4. Signal-control mapping

`sumo_backend.signal_control` contains:

- `tls_ids`: J traffic-light IDs in corridor order;
- `coordinated_phase_indices`: original program phase-index lists, one per TLS;
- `detector_ids`: coordinated-direction loop IDs, grouped by TLS;
- `detector_definition_file`: detectorDefinition/inductionLoop XML;
- `coordinated_edges`: density-observation edge groups, one per TLS;
- `progression_edges`: J-1 edge groups for progression-speed evaluation;
- `control_period_s`: detector aggregation/control-update period;
- `lost_time_s`, `gamma` and `delta` for Eq.6;
- `density_reference_veh_km` for converting measured density to the model's
  dimensionless density input;
- `noncoordinated_phase_min_s`: individual noncoordinated-phase minimum.

The GA cycle initializes the simulation. Eq.6 is evaluated from detector flows
and measured density at each control-update time. Its target is bounded by the
cycle limits and the 20% update limit. Plan changes are scheduled at a reference
cycle boundary using the program's yellow/all-red transition times and phase
minimums. The first coordinated green defines phase/offset zero.

Provide `gamma*delta` in seconds and the normalized `rho*delta` as a dimensionless
quantity. Recorded plans include raw Eq.6 targets and the applied bounded cycles.
Both applied-plan constraints and observed cycle changes enter GA feasibility.

## 5. Modal routing

`sumo_backend.routing` contains:

- `executable`: dfrouter executable;
- `detector_file`: routing detector definitions;
- `vehicle_classes`: four SUMO vClass names;
- `departure_period_s`: departure-allocation interval;
- `routing_speed_kmh`: speed supplied with the routing detector counts;
- optional `extra_arguments` and `timeout_s`.

Vehicle totals are computed from passenger shares and effective occupancy.
Coach demand retains its baseline OD/time distribution. Car, taxi and bus
reallocation retains the aggregate non-coach passenger OD/time distribution.
Counts are allocated by largest remainder. Detector counts are generated from
these passenger-weighted baseline paths. dfrouter is called separately per class.
Its route catalogue supplies alternatives for each OD; explicit vehicles then
preserve the requested integer totals and OD/time allocation.

Source/sink detector coverage and allowed routes are supplied by the project.
An absent OD route, failed simulation or violated traffic constraint produces an
infeasible candidate.

## 6. Native MOVES 3.0.1

Configure `sumo_backend.moves3` with:

- `version`: `"3.0.1"`;
- `installation_directory` and `runspec_template`;
- `ant_command`: executable argument list including `{runspec}`;
- `database`: PyMySQL connection fields, with `password_env` naming the environment
  variable containing the password;
- `default_database`: the MOVES 3.0.1 default database;
- `class_template_databases`: four local project-input databases containing the
  appropriate fleet, age, fuel and meteorological inputs;
- `class_source_type_ids`: four MOVES source-type IDs;
- `hour_day_ids`: one MOVES hourDayID per analysis hour;
- `pol_process_ids`: running-exhaust operating-mode process IDs from the
  MOVES3 project input template;
- `link_attributes`: edge-keyed `countyID`, `zoneID`, `roadTypeID` and
  `grade_percent`;
- `physics`: four dictionaries with `source_mass_tonne`, `fixed_mass_tonne`,
  `rolling_term_A`, `rotating_term_B` and `drag_term_C` from the selected MOVES3
  source/fleet physics;
- optional `database_prefix`, `environment` and `timeout_s`.

Use one-second SUMO steps and full one-hour aggregation bins for native MOVES.
The operatingMode table supplies speed, power and braking thresholds.
The physics expression is
`(A*v+B*v^2+C*v^3+mass*v*(acceleration+grade_acceleration))/fixed_mass`,
with speed in m/s and masses in tonnes.

For each class/hour, the runner creates new candidate databases from the local
templates and writes link, source-type and operating-mode inputs. It then
launches MOVES3 using the supplied Ant command. Configure the MOVES installation
to connect to the same database server. Native outputs select pollutant 98,
running exhaust process 1, in kg CO2e.

The MOVES input boundary converts km to miles and km/h to mph. Positive-distance
links preserve observed VKT and vehicle-hours through equivalent link flow and
space-mean speed. Zero-distance activity uses a zero-length idle queue link.
Input/output candidate databases are retained, and their names are saved under
each candidate's MOVES job folder.

## 7. Single-candidate adapter

Run `run_adapter.py` with the three required file arguments:

| Argument | Input/output |
|---|---|
| `--settings` | Local project settings JSON |
| `--request` | Candidate request JSON |
| `--response` | Destination for the simulation response JSON |

Requests contain `schema_version=1`, `scenario`, `simulation_seed` and `candidate`.
Signal candidates contain cycle, green splits, adjacent offsets and progression
speed. Modal candidates contain shares and converted class vehicle totals.

Responses contain `success`, `reason`, flow `[T,L,4]`, common speed `[T,L]`,
link lengths `[L]`, durations `[T]`, mileage `[4]`, base constraint residuals and
simulation metadata. Signal responses add applied control records and cycle
traces; native MOVES responses add Inventory mass `[T,L,4]`.

The optional legacy `backend.command` interface remains available for a custom
adapter. Its argument list uses `{request}`, `{response}` and optional `{workdir}`.

## Technical documentation

- [SUMO native edge measurements](https://sumo.dlr.de/docs/Simulation/Output/Lane-_or_Edge-based_Traffic_Measures.html)
- [dfrouter inputs and route generation](https://sumo.dlr.de/docs/Demand/Routes_from_Observation_Points.html)
- [TraCI traffic-light control](https://sumo.dlr.de/docs/Simulation/Traffic_Lights.html)
- [MOVES3 command-line execution](https://www.epa.gov/moves/how-do-i-create-scripts-run-moves3-command-line)
- [MOVES3 project input units](https://nepis.epa.gov/Exe/ZyPURL.cgi?Dockey=P1013NP8.txt)
