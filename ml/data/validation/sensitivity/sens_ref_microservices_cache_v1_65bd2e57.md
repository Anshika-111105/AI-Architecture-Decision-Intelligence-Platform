# ADIP Phase 7 — Parameter Sensitivity Report (`sens_ref_microservices_cache_v1_65bd2e57`)

- **Architecture ID:** `ref_microservices_cache_v1`
- **Engine Version:** `1.0.0`
- **Method:** `one_at_a_time`
- **Replications:** `3` | **Base Seed:** `42` (`sequential_offset (common random numbers)`)
- **Generated At:** `2026-12-11T07:21:18.861031+00:00`

## Baseline Output Metrics

| Metric | Mean | Std | 95% CI |
| :--- | :---: | :---: | :---: |
| `p50` | 23.5223 | 0.1247 | [23.2125, 23.8322] |
| `p90` | 42.8483 | 0.5166 | [41.5649, 44.1317] |
| `p95` | 47.841 | 0.7544 | [45.967, 49.715] |
| `p99` | 56.6133 | 2.3549 | [50.7634, 62.4633] |
| `throughput` | 198.7333 | 5.594 | [184.837, 212.6297] |
| `error_rate` | 0.0017 | 0.0006 | [0.0002, 0.0032] |
| `cpu` | 3.62 | 0.0954 | [3.383, 3.857] |
| `memory` | 31.84 | 0.6764 | [30.1598, 33.5202] |
| `db_latency` | 18.3613 | 0.3806 | [17.4158, 19.3069] |
| `cache_hit_rate` | 0.7981 | 0.0235 | [0.7398, 0.8565] |
| `network_latency` | 4.692 | 0.0426 | [4.5863, 4.7977] |

## Parameter Ranking (by p95 / p99 / throughput)

### Target Metric: `p95`

| Rank | Parameter | Max |% Change| | Max |Sensitivity| |
| :---: | :--- | :---: | :---: |
| 1 | `db_service_time_ms` | 54.03% | 0.5403 |
| 2 | `cache_hit_rate` | 5.52% | 0.2179 |
| 3 | `rps` | 1.51% | 0.0303 |
| 4 | `app_replicas` | 0.00% | 0.0000 |

### Target Metric: `p99`

| Rank | Parameter | Max |% Change| | Max |Sensitivity| |
| :---: | :--- | :---: | :---: |
| 1 | `db_service_time_ms` | 60.98% | 0.6098 |
| 2 | `cache_hit_rate` | 5.72% | 0.1143 |
| 3 | `rps` | 2.14% | 0.0427 |
| 4 | `app_replicas` | 0.00% | 0.0000 |

### Target Metric: `throughput`

| Rank | Parameter | Max |% Change| | Max |Sensitivity| |
| :---: | :--- | :---: | :---: |
| 1 | `rps` | 99.43% | 0.9943 |
| 2 | `db_service_time_ms` | 1.68% | 0.0503 |
| 3 | `cache_hit_rate` | 1.81% | 0.0362 |
| 4 | `app_replicas` | 0.00% | 0.0000 |

### Target Metric: `error_rate`

| Rank | Parameter | Max |% Change| | Max |Sensitivity| |
| :---: | :--- | :---: | :---: |
| 1 | `cache_hit_rate` | 58.82% | 3.1373 |
| 2 | `rps` | 58.82% | 1.1765 |
| 3 | `db_service_time_ms` | 23.53% | 0.7059 |
| 4 | `app_replicas` | 0.00% | 0.0000 |

### Target Metric: `cpu`

| Rank | Parameter | Max |% Change| | Max |Sensitivity| |
| :---: | :--- | :---: | :---: |
| 1 | `rps` | 99.54% | 0.9954 |
| 2 | `cache_hit_rate` | 37.66% | 0.7562 |
| 3 | `app_replicas` | 34.62% | 0.6924 |
| 4 | `db_service_time_ms` | 60.77% | 0.6077 |

## Detailed Per-Parameter Sweeps

### `rps` (Request Arrival Rate (RPS), baseline=200.0 requests/sec)
- **Interpretation:** Under controlled OAT perturbation of Request Arrival Rate (RPS) (requests/sec), the largest relative response occurred on 'cpu' (max |% change|=99.54%, max |sensitivity|=1.00).

| Metric | Param Value | Baseline | Changed (Mean ± Std) | Abs Change | % Change | Sensitivity Coeff |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `p50` | 100.0 | 23.5223 | 23.6670 ± 0.5038 | +0.1447 | 0.62% | -0.0123 |
| `p50` | 200.0 | 23.5223 | 23.5223 ± 0.1247 | +0.0000 | 0.00% | undefined |
| `p50` | 400.0 | 23.5223 | 23.6850 ± 0.3595 | +0.1627 | 0.69% | 0.0069 |
| `p95` | 100.0 | 47.8410 | 47.1173 ± 0.8960 | -0.7237 | -1.51% | 0.0303 |
| `p95` | 200.0 | 47.8410 | 47.8410 ± 0.7544 | +0.0000 | 0.00% | undefined |
| `p95` | 400.0 | 47.8410 | 47.6370 ± 1.2179 | -0.2040 | -0.43% | -0.0043 |
| `p99` | 100.0 | 56.6133 | 55.4033 ± 2.1619 | -1.2100 | -2.14% | 0.0427 |
| `p99` | 200.0 | 56.6133 | 56.6133 ± 2.3549 | +0.0000 | 0.00% | undefined |
| `p99` | 400.0 | 56.6133 | 56.6350 ± 1.5891 | +0.0217 | 0.04% | 0.0004 |
| `throughput` | 100.0 | 198.7333 | 101.3333 ± 1.9009 | -97.4000 | -49.01% | 0.9802 |
| `throughput` | 200.0 | 198.7333 | 198.7333 ± 5.5940 | +0.0000 | 0.00% | undefined |
| `throughput` | 400.0 | 198.7333 | 396.3333 ± 5.4012 | +197.6000 | 99.43% | 0.9943 |
| `error_rate` | 100.0 | 0.0017 | 0.0007 ± 0.0012 | -0.0010 | -58.82% | 1.1765 |
| `error_rate` | 200.0 | 0.0017 | 0.0017 ± 0.0006 | +0.0000 | 0.00% | undefined |
| `error_rate` | 400.0 | 0.0017 | 0.0015 ± 0.0005 | -0.0002 | -11.76% | -0.1176 |
| `cpu` | 100.0 | 3.6200 | 1.8500 ± 0.0520 | -1.7700 | -48.90% | 0.9779 |
| `cpu` | 200.0 | 3.6200 | 3.6200 ± 0.0954 | +0.0000 | 0.00% | undefined |
| `cpu` | 400.0 | 3.6200 | 7.2233 ± 0.2801 | +3.6033 | 99.54% | 0.9954 |

### `db_service_time_ms` (Database Service Time, baseline=15.0 ms)
- **Interpretation:** Under controlled OAT perturbation of Database Service Time (ms), the largest relative response occurred on 'db_latency' (max |% change|=103.13%, max |sensitivity|=1.03).

| Metric | Param Value | Baseline | Changed (Mean ± Std) | Abs Change | % Change | Sensitivity Coeff |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `p50` | 10.0 | 23.5223 | 23.3533 ± 0.3430 | -0.1690 | -0.72% | 0.0216 |
| `p50` | 15.0 | 23.5223 | 23.5223 ± 0.1247 | +0.0000 | 0.00% | undefined |
| `p50` | 30.0 | 23.5223 | 23.9123 ± 0.6458 | +0.3900 | 1.66% | 0.0166 |
| `p95` | 10.0 | 47.8410 | 40.0090 ± 0.6589 | -7.8320 | -16.37% | 0.4911 |
| `p95` | 15.0 | 47.8410 | 47.8410 ± 0.7544 | +0.0000 | 0.00% | undefined |
| `p95` | 30.0 | 47.8410 | 73.6880 ± 1.6918 | +25.8470 | 54.03% | 0.5403 |
| `p99` | 10.0 | 56.6133 | 46.4530 ± 1.1100 | -10.1603 | -17.95% | 0.5384 |
| `p99` | 15.0 | 56.6133 | 56.6133 ± 2.3549 | +0.0000 | 0.00% | undefined |
| `p99` | 30.0 | 56.6133 | 91.1363 ± 4.9956 | +34.5230 | 60.98% | 0.6098 |
| `throughput` | 10.0 | 198.7333 | 202.0667 ± 1.2858 | +3.3334 | 1.68% | -0.0503 |
| `throughput` | 15.0 | 198.7333 | 198.7333 ± 5.5940 | +0.0000 | 0.00% | undefined |
| `throughput` | 30.0 | 198.7333 | 198.7333 ± 5.5582 | +0.0000 | 0.00% | 0.0000 |
| `error_rate` | 10.0 | 0.0017 | 0.0013 ± 0.0023 | -0.0004 | -23.53% | 0.7059 |
| `error_rate` | 15.0 | 0.0017 | 0.0017 ± 0.0006 | +0.0000 | 0.00% | undefined |
| `error_rate` | 30.0 | 0.0017 | 0.0013 ± 0.0005 | -0.0004 | -23.53% | -0.2353 |
| `cpu` | 10.0 | 3.6200 | 2.9933 ± 0.0493 | -0.6267 | -17.31% | 0.5194 |
| `cpu` | 15.0 | 3.6200 | 3.6200 ± 0.0954 | +0.0000 | 0.00% | undefined |
| `cpu` | 30.0 | 3.6200 | 5.8200 ± 0.3404 | +2.2000 | 60.77% | 0.6077 |

### `cache_hit_rate` (Cache Hit Rate, baseline=0.8 ratio [0, 1])
- **Interpretation:** Under controlled OAT perturbation of Cache Hit Rate (ratio [0, 1]), the largest relative response occurred on 'error_rate' (max |% change|=58.82%, max |sensitivity|=3.14).

| Metric | Param Value | Baseline | Changed (Mean ± Std) | Abs Change | % Change | Sensitivity Coeff |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `p50` | 0.4 | 23.5223 | 32.2033 ± 0.9481 | +8.6810 | 36.91% | -0.7381 |
| `p50` | 0.8 | 23.5223 | 23.5223 ± 0.1247 | +0.0000 | 0.00% | undefined |
| `p50` | 0.95 | 23.5223 | 22.1940 ± 0.2686 | -1.3283 | -5.65% | -0.3012 |
| `p95` | 0.4 | 47.8410 | 50.4813 ± 0.6689 | +2.6403 | 5.52% | -0.1104 |
| `p95` | 0.8 | 47.8410 | 47.8410 ± 0.7544 | +0.0000 | 0.00% | undefined |
| `p95` | 0.95 | 47.8410 | 45.8863 ± 1.1524 | -1.9547 | -4.09% | -0.2179 |
| `p99` | 0.4 | 56.6133 | 59.8493 ± 0.5712 | +3.2360 | 5.72% | -0.1143 |
| `p99` | 0.8 | 56.6133 | 56.6133 ± 2.3549 | +0.0000 | 0.00% | undefined |
| `p99` | 0.95 | 56.6133 | 56.0700 ± 1.1604 | -0.5433 | -0.96% | -0.0512 |
| `throughput` | 0.4 | 198.7333 | 195.1333 ± 10.6514 | -3.6000 | -1.81% | 0.0362 |
| `throughput` | 0.8 | 198.7333 | 198.7333 ± 5.5940 | +0.0000 | 0.00% | undefined |
| `throughput` | 0.95 | 198.7333 | 198.9333 ± 3.4429 | +0.2000 | 0.10% | 0.0054 |
| `error_rate` | 0.4 | 0.0017 | 0.0010 ± 0.0010 | -0.0007 | -41.18% | 0.8235 |
| `error_rate` | 0.8 | 0.0017 | 0.0017 ± 0.0006 | +0.0000 | 0.00% | undefined |
| `error_rate` | 0.95 | 0.0017 | 0.0007 ± 0.0006 | -0.0010 | -58.82% | -3.1373 |
| `cpu` | 0.4 | 3.6200 | 4.9833 ± 0.3983 | +1.3633 | 37.66% | -0.7532 |
| `cpu` | 0.8 | 3.6200 | 3.6200 ± 0.0954 | +0.0000 | 0.00% | undefined |
| `cpu` | 0.95 | 3.6200 | 3.1067 ± 0.1106 | -0.5133 | -14.18% | -0.7562 |

### `app_replicas` (Application Replicas, baseline=2.0 replicas)
- **Interpretation:** Under controlled OAT perturbation of Application Replicas (replicas), the largest relative response occurred on 'cpu' (max |% change|=34.62%, max |sensitivity|=0.69).

| Metric | Param Value | Baseline | Changed (Mean ± Std) | Abs Change | % Change | Sensitivity Coeff |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `p50` | 1.0 | 23.5223 | 23.5223 ± 0.1247 | +0.0000 | 0.00% | -0.0000 |
| `p50` | 2.0 | 23.5223 | 23.5223 ± 0.1247 | +0.0000 | 0.00% | undefined |
| `p50` | 4.0 | 23.5223 | 23.5223 ± 0.1247 | +0.0000 | 0.00% | 0.0000 |
| `p95` | 1.0 | 47.8410 | 47.8410 ± 0.7544 | +0.0000 | 0.00% | -0.0000 |
| `p95` | 2.0 | 47.8410 | 47.8410 ± 0.7544 | +0.0000 | 0.00% | undefined |
| `p95` | 4.0 | 47.8410 | 47.8410 ± 0.7544 | +0.0000 | 0.00% | 0.0000 |
| `p99` | 1.0 | 56.6133 | 56.6133 ± 2.3549 | +0.0000 | 0.00% | -0.0000 |
| `p99` | 2.0 | 56.6133 | 56.6133 ± 2.3549 | +0.0000 | 0.00% | undefined |
| `p99` | 4.0 | 56.6133 | 56.6133 ± 2.3549 | +0.0000 | 0.00% | 0.0000 |
| `throughput` | 1.0 | 198.7333 | 198.7333 ± 5.5940 | +0.0000 | 0.00% | -0.0000 |
| `throughput` | 2.0 | 198.7333 | 198.7333 ± 5.5940 | +0.0000 | 0.00% | undefined |
| `throughput` | 4.0 | 198.7333 | 198.7333 ± 5.5940 | +0.0000 | 0.00% | 0.0000 |
| `error_rate` | 1.0 | 0.0017 | 0.0017 ± 0.0006 | +0.0000 | 0.00% | -0.0000 |
| `error_rate` | 2.0 | 0.0017 | 0.0017 ± 0.0006 | +0.0000 | 0.00% | undefined |
| `error_rate` | 4.0 | 0.0017 | 0.0017 ± 0.0006 | +0.0000 | 0.00% | 0.0000 |
| `cpu` | 1.0 | 3.6200 | 4.8733 ± 0.1222 | +1.2533 | 34.62% | -0.6924 |
| `cpu` | 2.0 | 3.6200 | 3.6200 ± 0.0954 | +0.0000 | 0.00% | undefined |
| `cpu` | 4.0 | 3.6200 | 2.9967 ± 0.0751 | -0.6233 | -17.22% | -0.1722 |

## Calibration Recommendations & Limitations

- **Calibration:** Parameter 'rps' exhibits high local sensitivity (|elasticity| >= 1.0) on at least one KPI; prioritize calibrating this assumption with controlled experiments.
- **Calibration:** Parameter 'db_service_time_ms' exhibits high local sensitivity (|elasticity| >= 1.0) on at least one KPI; prioritize calibrating this assumption with controlled experiments.
- **Calibration:** Parameter 'cache_hit_rate' exhibits high local sensitivity (|elasticity| >= 1.0) on at least one KPI; prioritize calibrating this assumption with controlled experiments.
- **Limitation:** Local OAT method evaluates single-parameter perturbations around the chosen baseline.
- **Limitation:** Non-linear queuing knees (saturation) make normalized sensitivity strongly dependent on baseline utilization.
- **Limitation:** Sensitivity values are internal to the SimPy discrete-event model and require experimental validation.
