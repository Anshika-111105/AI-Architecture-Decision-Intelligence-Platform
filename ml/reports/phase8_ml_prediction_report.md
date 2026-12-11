# Phase 8 — ML Prediction Pipeline Evaluation Report & Target Definitions
**Author & Lead:** Anshika (AI/ML & Data Intelligence Lead)  
**Specification Reference:** `docs/phases/Phase8_ML_Prediction_Pipeline.docx`  
**Status:** Complete & Verified (All Tests Passing)

---

## 1. Pipeline Architecture & Leakage Safeguards

Phase 8 implements the end-to-end **ML Prediction Pipeline** across 6 stages (`Dataset → Preprocessing → Feature Engineering → Baseline → Model Training → Evaluation`) for **7 independent targets** using **4 candidate models + Naive Baseline**.

### Key Safeguards Enforced
1. **Grouped Splits (Section 5.6):** `ArchitectureDataSplitter` groups strictly by `architecture_id` (`Train=420 / 42 archs`, `Val=90 / 9 archs`, `Test=90 / 9 archs`), guaranteeing 0 architecture overlap across splits.
2. **Train-Only Preprocessing (Section 5.2):** `ColumnTransformer` (`OrdinalEncoder` with Phase 6 versioned vocabulary + `StandardScaler` + `SimpleImputer`) is fitted inside the scikit-learn `Pipeline` on training folds only. Unseen categories safely map to `-1`.
3. **Zero Target Leakage (Section 5.3 & 6.2):** `assert_no_target_leakage()` blocks any measured runtime metric (`p50`, `p90`, `p95`, `p99`, `throughput`, `monthly_cost`, `cpu`, `memory`, `error_rate`, `cache_hit_rate`) from appearing in `X`. Only pre-build limits (`cpu_limit`, `memory_limit`, `replica_count`) are used as inputs.
4. **Real vs. Simulated Separation (Section 5.6):** Every evaluation reports overall metrics alongside separate **Real Measurement (`data_origin="real"`)** and **Simulated Type E (`data_origin="simulated"`)** metrics.

---

## 2. Operational Target Definitions (Section 6.1)

| Target | Source / Formula | Unit / Range |
|---|---|---|
| `latency` | Dataset D `p99` | Milliseconds (ms) $\ge 1.0$ |
| `throughput` | Dataset D `throughput` | Requests / sec (RPS) $\ge 0.1$ |
| `cost` | Dataset E `monthly_cost` | Monthly USD $\ge 0.0$ |
| `cpu` | Dataset D `cpu` | Percentage $[0.0, 100.0]$ |
| `memory` | Dataset D `memory` | Percentage $[0.0, 100.0]$ |
| `scalability` | `(throughput / max(replica_count, 1)) * (1.0 - min(p99 / 5000.0, 0.90))` | Effective RPS per replica penalized by tail latency degradation ($\ge 0.0$) |
| `reliability` | `(1.0 - clip(error_rate, 0.0, 1.0)) * 100.0` | Observed request success percentage $[0.0, 100.0]$ |

---

## 3. Held-Out Test Benchmark Results (4 Models vs. Naive Baseline)

Executed on the 600-row benchmark dataset (420 Train / 90 Val / 90 Held-Out Test, `seed=42`):

| Target | Selected Champion | Test MAE | Test RMSE | Test R² | Test MAPE | Real R² | Sim R² | Naive Baseline RMSE |
|---|---|---|---|---|---|---|---|---|
| **latency** | `xgboost` | `78.31` | `173.81` | `0.8220` | `28.36%` | `0.7734` | `0.8277` | `416.42` |
| **throughput** | `gradient_boosting` | `108.77` | `161.93` | `0.9858` | `11.44%` | `0.9085` | `0.9930` | `1356.82` |
| **cost** | `linear_regression` | `39.96` | `54.75` | `0.9990` | `4.48%` | `0.9452` | `0.9986` | `1751.06` |
| **cpu** | `gradient_boosting` | `2.50` | `4.81` | `0.9803` | `7.43%` | `0.9034` | `0.9833` | `34.24` |
| **memory** | `gradient_boosting` | `5.11` | `8.82` | `0.9232` | `11.80%` | `0.7977` | `0.8240` | `31.84` |
| **scalability** | `xgboost` | `87.21` | `142.72` | `0.4695` | `32.66%` | `-0.0010` | `0.7635` | `196.20` |
| **reliability** | `random_forest` | `1.12` | `2.07` | `0.9497` | `1.27%` | `0.8818` | `0.9158` | `9.41` |

*Note:* Separating Real vs. Simulated metrics clearly surfaces that `scalability` generalizes well on simulated data (`0.7635`) but struggles on noisy real rows (`-0.0010`), making it a prime candidate for **Phase 9 Hyperparameter Optimization** (Ananya).

---

## 4. Delivered Files & Notebooks

| File | Role |
|---|---|
| [`ml/src/models/__init__.py`](file:///c:/Users/hp/OneDrive/Desktop/Code/ADIP_Major_Project/ml/src/models/__init__.py) | Package exports |
| [`ml/src/models/preprocessing.py`](file:///c:/Users/hp/OneDrive/Desktop/Code/ADIP_Major_Project/ml/src/models/preprocessing.py) | Dataset loader, Scalability/Reliability definitions, grouped split, train-only `ColumnTransformer`, leakage guard |
| [`ml/src/models/train.py`](file:///c:/Users/hp/OneDrive/Desktop/Code/ADIP_Major_Project/ml/src/models/train.py) | Trains Naive + 4 models × 7 targets with `GroupKFold` CV and MLflow tracking |
| [`ml/src/models/evaluate.py`](file:///c:/Users/hp/OneDrive/Desktop/Code/ADIP_Major_Project/ml/src/models/evaluate.py) | Held-out test evaluation (MAE, RMSE, R², MAPE) with Real vs. Simulated separation |
| [`ml/src/models/predict.py`](file:///c:/Users/hp/OneDrive/Desktop/Code/ADIP_Major_Project/ml/src/models/predict.py) | `ArchitecturePredictor` for fast end-to-end inference |
| [`ml/notebooks/03_feature_analysis.ipynb`](file:///c:/Users/hp/OneDrive/Desktop/Code/ADIP_Major_Project/ml/notebooks/03_feature_analysis.ipynb) | Notebook importing `preprocessing.py` to showcase data origin, targets, and leakage checks |
| [`ml/notebooks/04_model_experiments.ipynb`](file:///c:/Users/hp/OneDrive/Desktop/Code/ADIP_Major_Project/ml/notebooks/04_model_experiments.ipynb) | Notebook importing `train.py`, `evaluate.py`, `predict.py` to showcase 4×7 training, charts, and predictions |
| [`ml/tests/models/test_prediction_pipeline.py`](file:///c:/Users/hp/OneDrive/Desktop/Code/ADIP_Major_Project/ml/tests/models/test_prediction_pipeline.py) | Automated Pytest verification suite |
