# Phase 7 — Simulation Engine Technical Guide & Assumptions Register
**Author & Lead:** Anshika (AI/ML & Data Intelligence Lead)  
**Collaborators:** Akriti (API & Dashboard), Ananya (Validation & Sensitivity), Shruti (Load Execution Environment)  
**Specification Reference:** `docs/Phase7_Simulation_Engine.docx`

---

## 1. Executive Summary & Engine Architecture

Phase 7 implements the **Discrete-Event Simulation Engine** built on **SimPy**, **NumPy**, **SciPy**, and **Phase 6 NetworkX Graphs**. It models how a candidate architecture behaves under realistic, time-varying traffic loads—capturing queueing delays, resource saturation, cache hits/misses, network hop overhead, component failures, and auto-scaling.

### End-to-End Simulation Flow
```
[Phase 6 ArchitectureGraph] + [Phase 5 NormalizedRequirement] + [SimulationRunConfig]
                                         │
                                         ▼
                        [Scenario Profile Builder (scenarios.py)]
                         • steady, gradual_growth, traffic_spike, peak_hour, diurnal
                                         │
                                         ▼
                   [SimPy Discrete-Event Engine (architecture_simulator.py)]
                    ├── Seeded Arrivals & Service Times (workload.py: NumPy + SciPy)
                    ├── Graph-Derived Routing: Gateway → Service → Cache → Broker → DB
                    ├── Capacity-Constrained SimPy Resources & Queue Telemetry
                    ├── Probabilistic Failure Injection & Auto-Scaling (with warmup delay)
                    └── Multi-Replication Execution (Independent Seeds)
                                         │
                                         ▼
                    [SimulationResult (Dataset D + 95% CI + Bottleneck)]
                     • data_origin = "simulated" (Type E, stored in ml/data/simulation/)
```

---

## 2. Core Modules Implemented (Anshika)

| Module | File | Purpose |
|---|---|---|
| **Schemas** | [`schemas.py`](file:///c:/Users/hp/OneDrive/Desktop/Code/ADIP_Major_Project/ml/src/simulation/schemas.py) | Pydantic v2 models (`SimulationRunConfig`, `ComponentParamConfig`, `ReplicationOutput`, `MetricUncertainty`, `BottleneckSummary`, `SimulationResult`). |
| **Workload Generator** | [`workload.py`](file:///c:/Users/hp/OneDrive/Desktop/Code/ADIP_Major_Project/ml/src/simulation/workload.py) | Seeded NumPy/SciPy arrival & lognormal service-time sampling, Gamma hop jitter, and 95% Student-t confidence interval aggregation. |
| **Scenario Library** | [`scenarios.py`](file:///c:/Users/hp/OneDrive/Desktop/Code/ADIP_Major_Project/ml/src/simulation/scenarios.py) | Predefined traffic scenarios: `steady`, `gradual_growth`, `traffic_spike`, `peak_hour`, `diurnal`. |
| **SimPy Simulator** | [`architecture_simulator.py`](file:///c:/Users/hp/OneDrive/Desktop/Code/ADIP_Major_Project/ml/src/simulation/architecture_simulator.py) | Core discrete-event simulator covering all 10 Table 7 behaviors, bottleneck diagnostics, rate scaling, and Type E export. |
| **Package Init** | [`__init__.py`](file:///c:/Users/hp/OneDrive/Desktop/Code/ADIP_Major_Project/ml/src/simulation/__init__.py) | Clean exports for FastAPI and ML pipelines. |
| **Test Suite** | [`test_simulation_engine.py`](file:///c:/Users/hp/OneDrive/Desktop/Code/ADIP_Major_Project/ml/tests/simulation/test_simulation_engine.py) | Pytest suite validating reproducibility, uncertainty intervals, cache impact, failures, scaling, bottlenecks, and Type E export. |

---

## 3. Modeling Assumptions Register (For Ananya's Review)

1. **Arrival Process:**
   - Steady load uses a homogeneous **Poisson process** (exponential inter-arrival times, burstiness = `1.0`).
   - Spike, peak, and diurnal scenarios use **Gamma-modulated** inter-arrival times (`burstiness > 1.0`) to capture request clustering.
2. **Service Times:**
   - Modeled with a **Lognormal distribution** parameterized by `base_service_time_ms` and coefficient of variation (`service_time_cv = 0.35`), producing realistic right-skewed `p95`/`p99` tails.
   - Database write operations incur a `1.4x` service-time multiplier relative to reads.
3. **Cache Behavior:**
   - Cache checks occur on read operations when a cache component (`redis`, `memcached`) exists in the architecture graph.
   - Cache hits (`default = 0.80`) bypass the database; misses fall through to the database.
4. **Network Overhead:**
   - Each traversed component hop adds Gamma-jittered network delay (`1.5 ms` mean per hop).
5. **Capacity & Scaling:**
   - Component concurrency capacity = `replicas * cpu_limit * concurrency_per_cpu`.
   - When auto-scaling is enabled and utilization crosses `scale_up_threshold_util`, a new replica is added after `scale_out_delay_sec`.
6. **High-RPS Rate Scaling:**
   - When peak RPS exceeds `max_arrival_rate_cap` (default `2500.0`), arrival rate and component capacities are proportionally scaled by `scale_factor` so interactive API calls finish rapidly while preserving utilization ratios and latencies.
7. **Data Lineage (Type E Separation):**
   - Every output carries `data_origin = "simulated"` and `is_simulated = True` and is saved under `ml/data/simulation/`—never silently mixed with real controlled experiment data in `ml/data/experiments/`.

---

## 4. Integration Contract for Teammate Akriti (`POST /simulation/run`)

```python
from ml.src.simulation import (
    ArchitectureSimulator,
    SimulationRunConfig,
    SimulationResult,
    ScenarioType,
)

simulator = ArchitectureSimulator()

config = SimulationRunConfig(
    duration_sec=30.0,
    replications=5,
    random_seed=42,
    scenario_type=ScenarioType.TRAFFIC_SPIKE,
    spike_multiplier=2.5,
)

result: SimulationResult = simulator.run(
    architecture=architecture_graph_dict,
    requirements=validated_requirements,
    config=config,
)
```

### Returned `SimulationResult` Fields for Dashboard:
- `metrics`: Dataset D point estimates (`p50`, `p90`, `p95`, `p99`, `throughput`, `error_rate`, `cpu`, `memory`, `db_latency`, `cache_hit_rate`, `network_latency`).
- `uncertainty`: 95% confidence intervals (`mean`, `std`, `ci_lower`, `ci_upper`, `min_val`, `max_val`) for every metric.
- `bottleneck`: `primary_bottleneck_id`, `saturation_reason`, `max_utilization_pct`, `first_saturated_at_sec`, and per-component utilization breakdown.
- `is_simulated` & `data_origin`: Always `True` / `"simulated"` for clear UI labeling.
