# ADIP Phase 7 — Simulation Assumptions Register

- **Register Version:** `1.0.0`
- **Simulation Engine Version:** `1.0.0`
- **Generated At:** `2026-12-11T07:21:15.951377+00:00`
- **Total Assumptions:** `46`

## Summary by Source Type

| Source Type | Count |
| :--- | :---: |
| `assumed` | 30 |
| `benchmark_derived` | 10 |
| `configured` | 6 |

## Summary by Validation Status

| Validation Status | Count |
| :--- | :---: |
| `needs_calibration` | 29 |
| `partially_validated` | 1 |
| `unvalidated` | 16 |

## Registered Modeling Assumptions

| ID | Component | Parameter | Value / Distribution | Unit | Source Type | Evidence Status | Validation Status |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `arr_steady_poisson` | `request_arrivals` | `steady_interarrival_distribution` | Exponential(mean = 1 / instant_rps), burstiness = 1.0 | seconds | `assumed` | `literature_informed` | `needs_calibration` |
| `arr_bursty_gamma` | `request_arrivals` | `bursty_interarrival_distribution` | Gamma(shape = 1 / burstiness, scale = mean_ia / shape); burstiness in [1.1, 1.6] | dimensionless burstiness factor | `assumed` | `heuristic` | `unvalidated` |
| `arr_default_rps` | `request_arrivals` | `default_base_rps` | 200.0 | requests/sec (RPS) | `configured` | `heuristic` | `unvalidated` |
| `arr_spike_window` | `request_arrivals` | `traffic_spike_window_and_multiplier` | spike_multiplier=2.5x over [0.30*T, 0.60*T] | multiplier / fraction of duration | `configured` | `heuristic` | `unvalidated` |
| `proc_service_time_dist` | `processing` | `service_time_distribution` | Lognormal(mean=base_service_time_ms, cv=0.35) | milliseconds (ms) | `assumed` | `literature_informed` | `needs_calibration` |
| `proc_capacity_formula` | `processing` | `effective_concurrency_capacity` | max(1, round(replicas * cpu_limit * concurrency_per_cpu * capacity_scale)) | concurrent request slots | `assumed` | `heuristic` | `needs_calibration` |
| `comp_api_gateway_service_time` | `api_gateway` | `base_service_time_ms` | 2.5 | milliseconds (ms) | `benchmark_derived` | `benchmark_backed` | `needs_calibration` |
| `comp_api_gateway_concurrency_per_cpu` | `api_gateway` | `concurrency_per_cpu` | 30 | slots/vCPU | `assumed` | `heuristic` | `needs_calibration` |
| `comp_api_gateway_failure_rate` | `api_gateway` | `failure_rate` | Bernoulli(p=0.0001) | probability [0, 1] | `assumed` | `heuristic` | `unvalidated` |
| `comp_load_balancer_service_time` | `load_balancer` | `base_service_time_ms` | 1.5 | milliseconds (ms) | `benchmark_derived` | `heuristic` | `needs_calibration` |
| `comp_load_balancer_concurrency_per_cpu` | `load_balancer` | `concurrency_per_cpu` | 40 | slots/vCPU | `assumed` | `heuristic` | `needs_calibration` |
| `comp_load_balancer_failure_rate` | `load_balancer` | `failure_rate` | Bernoulli(p=0.0001) | probability [0, 1] | `assumed` | `heuristic` | `unvalidated` |
| `comp_client_service_time` | `client` | `base_service_time_ms` | 0.5 | milliseconds (ms) | `benchmark_derived` | `heuristic` | `needs_calibration` |
| `comp_client_concurrency_per_cpu` | `client` | `concurrency_per_cpu` | 100 | slots/vCPU | `assumed` | `heuristic` | `needs_calibration` |
| `comp_client_failure_rate` | `client` | `failure_rate` | Bernoulli(p=0.0) | probability [0, 1] | `assumed` | `heuristic` | `unvalidated` |
| `comp_service_service_time` | `service` | `base_service_time_ms` | 12.0 | milliseconds (ms) | `benchmark_derived` | `benchmark_backed` | `needs_calibration` |
| `comp_service_concurrency_per_cpu` | `service` | `concurrency_per_cpu` | 12 | slots/vCPU | `assumed` | `heuristic` | `needs_calibration` |
| `comp_service_failure_rate` | `service` | `failure_rate` | Bernoulli(p=0.0005) | probability [0, 1] | `assumed` | `heuristic` | `unvalidated` |
| `comp_monolith_service_time` | `monolith` | `base_service_time_ms` | 18.0 | milliseconds (ms) | `benchmark_derived` | `heuristic` | `needs_calibration` |
| `comp_monolith_concurrency_per_cpu` | `monolith` | `concurrency_per_cpu` | 10 | slots/vCPU | `assumed` | `heuristic` | `needs_calibration` |
| `comp_monolith_failure_rate` | `monolith` | `failure_rate` | Bernoulli(p=0.0005) | probability [0, 1] | `assumed` | `heuristic` | `unvalidated` |
| `comp_worker_service_time` | `worker` | `base_service_time_ms` | 20.0 | milliseconds (ms) | `benchmark_derived` | `heuristic` | `needs_calibration` |
| `comp_worker_concurrency_per_cpu` | `worker` | `concurrency_per_cpu` | 8 | slots/vCPU | `assumed` | `heuristic` | `needs_calibration` |
| `comp_worker_failure_rate` | `worker` | `failure_rate` | Bernoulli(p=0.0008) | probability [0, 1] | `assumed` | `heuristic` | `unvalidated` |
| `comp_cache_service_time` | `cache` | `base_service_time_ms` | 1.5 | milliseconds (ms) | `benchmark_derived` | `benchmark_backed` | `needs_calibration` |
| `comp_cache_concurrency_per_cpu` | `cache` | `concurrency_per_cpu` | 50 | slots/vCPU | `assumed` | `heuristic` | `needs_calibration` |
| `comp_cache_failure_rate` | `cache` | `failure_rate` | Bernoulli(p=0.0001) | probability [0, 1] | `assumed` | `heuristic` | `unvalidated` |
| `comp_database_service_time` | `database` | `base_service_time_ms` | 15.0 | milliseconds (ms) | `benchmark_derived` | `benchmark_backed` | `needs_calibration` |
| `comp_database_concurrency_per_cpu` | `database` | `concurrency_per_cpu` | 8 | slots/vCPU | `assumed` | `heuristic` | `needs_calibration` |
| `comp_database_failure_rate` | `database` | `failure_rate` | Bernoulli(p=0.0003) | probability [0, 1] | `assumed` | `heuristic` | `unvalidated` |
| `comp_message_broker_service_time` | `message_broker` | `base_service_time_ms` | 3.0 | milliseconds (ms) | `benchmark_derived` | `heuristic` | `needs_calibration` |
| `comp_message_broker_concurrency_per_cpu` | `message_broker` | `concurrency_per_cpu` | 35 | slots/vCPU | `assumed` | `heuristic` | `needs_calibration` |
| `comp_message_broker_failure_rate` | `message_broker` | `failure_rate` | Bernoulli(p=0.0002) | probability [0, 1] | `assumed` | `heuristic` | `unvalidated` |
| `comp_queue_service_time` | `queue` | `base_service_time_ms` | 3.0 | milliseconds (ms) | `benchmark_derived` | `heuristic` | `needs_calibration` |
| `comp_queue_concurrency_per_cpu` | `queue` | `concurrency_per_cpu` | 35 | slots/vCPU | `assumed` | `heuristic` | `needs_calibration` |
| `comp_queue_failure_rate` | `queue` | `failure_rate` | Bernoulli(p=0.0002) | probability [0, 1] | `assumed` | `heuristic` | `unvalidated` |
| `db_read_write_ratio_default` | `database` | `read_write_ratio` | 0.80 (80% reads / 20% writes) | ratio [0, 1] | `configured` | `benchmark_backed` | `partially_validated` |
| `db_write_penalty_multiplier` | `database` | `write_service_time_multiplier` | 1.4 * base_service_time_ms for DATA category writes | multiplier | `assumed` | `heuristic` | `needs_calibration` |
| `db_contention_model` | `database` | `contention_queue_model` | FCFS SimPy Resource(capacity = replicas * cpu_limit * 8 * capacity_scale) | concurrent slots | `assumed` | `literature_informed` | `needs_calibration` |
| `cache_hit_rate_default` | `cache` | `cache_hit_rate` | Bernoulli(p=0.8) | ratio [0, 1] | `configured` | `heuristic` | `needs_calibration` |
| `cache_db_bypass_rule` | `cache` | `database_requests_avoided_on_hit` | db_needed = False on read cache hit; True on miss or write | boolean routing rule | `assumed` | `literature_informed` | `unvalidated` |
| `net_hop_delay_distribution` | `network` | `network_hop_delay_ms` | Gamma(shape=4.0, scale=(max(hops, 1) * 1.5) / 4.0) | milliseconds (ms) | `assumed` | `heuristic` | `needs_calibration` |
| `net_hop_counting` | `network` | `component_hop_count` | 1 hop per visited stage (round-robin within tier) | hops | `assumed` | `heuristic` | `unvalidated` |
| `scale_autoscaling_policy` | `scaling` | `autoscaling_monitor_and_warmup` | poll=2.0s, threshold=0.75, delay=5.0s, max_replicas=10 | seconds / ratio | `configured` | `heuristic` | `unvalidated` |
| `res_memory_utilization_formula` | `resource_utilization` | `memory_utilization_pct` | min(100.0, 20.0 + (peak_in_flight / max(capacity, 1)) * 65.0) | percentage [0, 100] | `assumed` | `heuristic` | `needs_calibration` |
| `sim_high_rps_rate_scaling` | `rate_scaling` | `max_arrival_rate_cap_scaling` | scale_factor = peak_expected_rps / 2500.0 when peak > cap | requests/sec cap | `configured` | `heuristic` | `needs_calibration` |

## Documented Engine Limitations

- Network hop latency: ComponentParamConfig defines `network_hop_ms`, but ArchitectureSimulator._run_single_replication v1.0.0 currently uses a fixed `hop_ms = 1.5` ms per traversed hop.
- Memory utilization model: _run_single_replication computes memory % as `20.0 + (peak_in_flight / max(capacity, 1)) * 65.0`, which does not yet depend on Component.memory_limit or request_size/data_size.
- Unmodeled requirement fields in v1.0.0: `concurrency`, `request_size`, and `data_size` are part of Dataset C / NormalizedRequirement but are not currently consumed inside ArchitectureSimulator.run().
- Auto-scaling asymmetry: Scale-out is modeled (up to max_replicas after scale_out_delay_sec), while scale-in / cool-down is not modeled within short interactive simulation windows.
- Failure model: Component failures are independent Bernoulli trials per request that immediately fail the request without retry storms, circuit breakers, or correlated multi-node outages.
- Experimental calibration status: Default component timings are benchmark-derived / assumed baselines and require controlled-experiment validation against ml/data/experiments/ before claiming real-world accuracy.
