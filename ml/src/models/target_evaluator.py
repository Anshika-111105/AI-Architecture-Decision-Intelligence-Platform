from __future__ import annotations

import json
import logging
from enum import Enum
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import joblib
import numpy as np
import pandas as pd
from pydantic import BaseModel, Field
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.model_selection import cross_validate
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OrdinalEncoder, StandardScaler

from ml.src.features.feature_registry import (
    ALL_FEATURE_COLUMNS,
    BASE_NUMERICAL_FEATURES,
    CATEGORICAL_FEATURES,
    GRAPH_TOPOLOGY_FEATURES,
    INTERACTION_FEATURES,
)
from ml.src.models.preprocessing import (
    PHASE8_TARGETS,
    TARGET_COLUMN_MAP,
    assert_no_target_leakage,
    build_feature_preprocessor,
)
from ml.src.models.train import get_model_candidates
from ml.src.models.splitting import LeakageSafeSplitter, SplitScenario

logger = logging.getLogger("ADIP_Phase8_TargetEvaluator")


class TargetAcceptanceStatus(str, Enum):
    """Independent per-target acceptance classification."""
    ACCEPTED = "ACCEPTED"
    CONDITIONALLY_ACCEPTED = "CONDITIONALLY_ACCEPTED"
    REJECTED = "REJECTED"
    INSUFFICIENT_DATA = "INSUFFICIENT_DATA"


class TargetAcceptanceRule(BaseModel):
    """Configurable per-target acceptance thresholds in the target's native unit."""
    target_name: str
    target_col: str
    unit: str
    min_valid_value: Optional[float] = None
    max_valid_value: Optional[float] = None
    mape_min_denominator: float = 1e-2
    min_train_samples: int = 20
    min_test_samples: int = 5
    # Strict acceptance bounds
    r2_min: float = 0.75
    rmse_max: Optional[float] = None
    mae_max: Optional[float] = None
    wape_max_pct: Optional[float] = None
    mape_max_pct: Optional[float] = None
    # Conditional acceptance bounds (must still beat naive baseline)
    r2_conditional_min: float = 0.45
    rmse_conditional_max: Optional[float] = None
    wape_conditional_max_pct: Optional[float] = None


def build_default_target_rules() -> Dict[str, TargetAcceptanceRule]:
    """Canonical target specifications and acceptance rules aligned with ADIP units."""
    return {
        "latency": TargetAcceptanceRule(
            target_name="latency",
            target_col="p99",
            unit="ms",
            min_valid_value=0.0,
            mape_min_denominator=1.0,
            r2_min=0.75,
            r2_conditional_min=0.45,
            wape_max_pct=30.0,
            wape_conditional_max_pct=50.0,
        ),
        "throughput": TargetAcceptanceRule(
            target_name="throughput",
            target_col="throughput",
            unit="requests/sec (RPS)",
            min_valid_value=0.0,
            mape_min_denominator=1.0,
            r2_min=0.80,
            r2_conditional_min=0.50,
            wape_max_pct=20.0,
            wape_conditional_max_pct=35.0,
        ),
        "cost": TargetAcceptanceRule(
            target_name="cost",
            target_col="monthly_cost",
            unit="USD/month",
            min_valid_value=0.0,
            mape_min_denominator=1.0,
            r2_min=0.85,
            r2_conditional_min=0.55,
            wape_max_pct=18.0,
            wape_conditional_max_pct=30.0,
        ),
        "cpu": TargetAcceptanceRule(
            target_name="cpu",
            target_col="cpu",
            unit="percentage [0, 100]",
            min_valid_value=0.0,
            max_valid_value=100.0,
            mape_min_denominator=1.0,
            r2_min=0.75,
            r2_conditional_min=0.45,
            mae_max=8.0,
            rmse_max=12.0,
            rmse_conditional_max=20.0,
        ),
        "memory": TargetAcceptanceRule(
            target_name="memory",
            target_col="memory",
            unit="percentage [0, 100]",
            min_valid_value=0.0,
            max_valid_value=100.0,
            mape_min_denominator=1.0,
            r2_min=0.70,
            r2_conditional_min=0.40,
            mae_max=10.0,
            rmse_max=15.0,
            rmse_conditional_max=25.0,
        ),
        "scalability": TargetAcceptanceRule(
            target_name="scalability",
            target_col="scalability_score",
            unit="effective_RPS_per_replica",
            min_valid_value=0.0,
            mape_min_denominator=1.0,
            r2_min=0.70,
            r2_conditional_min=0.35,
            wape_max_pct=35.0,
            wape_conditional_max_pct=55.0,
        ),
        "reliability": TargetAcceptanceRule(
            target_name="reliability",
            target_col="reliability_score",
            unit="success_percentage [0, 100]",
            min_valid_value=0.0,
            max_valid_value=100.0,
            mape_min_denominator=1.0,
            r2_min=0.75,
            r2_conditional_min=0.45,
            mae_max=3.0,
            rmse_max=5.0,
            rmse_conditional_max=10.0,
        ),
    }


class TargetRegressionMetrics(BaseModel):
    """Target-specific regression metrics with explicit zero-safe handling."""
    n_samples: int
    unit: str
    mae: float
    rmse: float
    r2: Optional[float] = None
    smape_pct: Optional[float] = None
    wape_pct: Optional[float] = None
    mape_pct: Optional[float] = None
    mape_defined: bool = False
    mape_omission_reason: Optional[str] = None


class ResidualSummary(BaseModel):
    """Residual diagnostics (y_pred - y_true) for a model on one target."""
    unit: str
    mean_residual: float
    std_residual: float
    median_residual: float
    p95_abs_error: float
    max_abs_error: float
    overprediction_pct: float
    underprediction_pct: float
    residual_skewness: float


class ModelComparisonEntry(BaseModel):
    """Comparison row for one candidate model on one specific target."""
    model_name: str
    unit: str
    cv_strategy: str
    cv_mae: float
    cv_rmse: float
    cv_r2: float
    test_metrics: TargetRegressionMetrics
    source_metrics: Dict[str, TargetRegressionMetrics] = Field(default_factory=dict)
    residuals: ResidualSummary
    beats_baseline: bool


class IndependentTargetEvaluationReport(BaseModel):
    """Complete standalone evaluation report for a single prediction target."""
    target_name: str
    target_col: str
    unit: str
    supported: bool = True
    acceptance_status: TargetAcceptanceStatus
    acceptance_reasons: List[str] = Field(default_factory=list)
    selected_model: Optional[str] = None
    baseline_model: str = "naive_mean"
    train_valid_rows: int = 0
    train_dropped_rows: int = 0
    test_valid_rows: int = 0
    test_dropped_rows: int = 0
    cv_strategy: Optional[str] = None
    model_comparisons: List[ModelComparisonEntry] = Field(default_factory=list)
    acceptance_rule_used: TargetAcceptanceRule
    evaluation_domain: str = "simulation_domain_only"
    real_world_validated: bool = False


def compute_safe_target_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    unit: str,
    mape_min_denominator: float = 1e-2,
) -> TargetRegressionMetrics:
    """
    Computes MAE, RMSE, R2, SMAPE, WAPE, and zero-safe MAPE.
    MAPE is omitted (mape_defined=False) whenever any y_true has |y_true| <= mape_min_denominator.
    """
    n = int(len(y_true))
    if n == 0:
        return TargetRegressionMetrics(
            n_samples=0,
            unit=unit,
            mae=0.0,
            rmse=0.0,
            r2=None,
            smape_pct=None,
            wape_pct=None,
            mape_pct=None,
            mape_defined=False,
            mape_omission_reason="No samples available.",
        )

    yt = np.asarray(y_true, dtype=np.float64)
    yp = np.asarray(y_pred, dtype=np.float64)
    abs_err = np.abs(yt - yp)

    mae = float(mean_absolute_error(yt, yp))
    rmse = float(root_mean_squared_error(yt, yp))
    r2 = float(r2_score(yt, yp)) if n > 1 and np.var(yt) > 1e-12 else None

    sum_abs_true = float(np.sum(np.abs(yt)))
    wape = round((float(np.sum(abs_err)) / sum_abs_true) * 100.0, 4) if sum_abs_true > 1e-9 else None

    smape_denom = np.abs(yt) + np.abs(yp)
    valid_smape = smape_denom > 1e-9
    smape = (
        round(float(np.mean(2.0 * abs_err[valid_smape] / smape_denom[valid_smape]) * 100.0), 4)
        if np.any(valid_smape)
        else None
    )

    if np.all(np.abs(yt) > mape_min_denominator):
        mape = round(float(np.mean(abs_err / np.abs(yt)) * 100.0), 4)
        mape_defined = True
        mape_reason = None
    else:
        mape = None
        mape_defined = False
        mape_reason = (
            f"Target contains zero or near-zero values (|y| <= {mape_min_denominator}); "
            "MAPE is mathematically unstable and omitted."
        )

    return TargetRegressionMetrics(
        n_samples=n,
        unit=unit,
        mae=round(mae, 4),
        rmse=round(rmse, 4),
        r2=round(r2, 4) if r2 is not None else None,
        smape_pct=smape,
        wape_pct=wape,
        mape_pct=mape,
        mape_defined=mape_defined,
        mape_omission_reason=mape_reason,
    )


def compute_residual_summary(y_true: np.ndarray, y_pred: np.ndarray, unit: str) -> ResidualSummary:
    yt = np.asarray(y_true, dtype=np.float64)
    yp = np.asarray(y_pred, dtype=np.float64)
    res = yp - yt
    abs_res = np.abs(res)
    std_res = float(np.std(res, ddof=1)) if len(res) > 1 else 0.0
    skew_res = float(pd.Series(res).skew()) if len(res) > 2 and std_res > 1e-12 else 0.0

    return ResidualSummary(
        unit=unit,
        mean_residual=round(float(np.mean(res)), 4),
        std_residual=round(std_res, 4),
        median_residual=round(float(np.median(res)), 4),
        p95_abs_error=round(float(np.percentile(abs_res, 95)), 4),
        max_abs_error=round(float(np.max(abs_res)), 4),
        overprediction_pct=round(float(np.mean(res > 0) * 100.0), 2),
        underprediction_pct=round(float(np.mean(res < 0) * 100.0), 2),
        residual_skewness=round(skew_res, 4) if np.isfinite(skew_res) else 0.0,
    )


def _build_adaptive_preprocessor(feature_cols: List[str], X_sample: pd.DataFrame) -> ColumnTransformer:
    """
    Reuses build_feature_preprocessor() when all canonical 31 ADIP columns are present;
    otherwise constructs an aligned ColumnTransformer strictly over `feature_cols` inside the CV Pipeline.
    """
    if set(ALL_FEATURE_COLUMNS).issubset(set(feature_cols)):
        return build_feature_preprocessor()

    cat_cols = [
        c for c in feature_cols
        if c in CATEGORICAL_FEATURES or pd.api.types.is_object_dtype(X_sample[c]) or pd.api.types.is_string_dtype(X_sample[c])
    ]
    num_cols = [c for c in feature_cols if c not in cat_cols]

    transformers = []
    if cat_cols:
        cats = [CATEGORICAL_FEATURES[c] if c in CATEGORICAL_FEATURES else sorted(X_sample[c].dropna().astype(str).unique().tolist()) for c in cat_cols]
        cat_pipe = Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="most_frequent")),
                ("encoder", OrdinalEncoder(categories=cats, handle_unknown="use_encoded_value", unknown_value=-1)),
            ]
        )
        transformers.append(("categorical", cat_pipe, cat_cols))
    if num_cols:
        num_pipe = Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
            ]
        )
        transformers.append(("numerical", num_pipe, num_cols))

    return ColumnTransformer(transformers=transformers, remainder="drop")


def _filter_valid_target_rows(
    df: pd.DataFrame,
    rule: TargetAcceptanceRule,
) -> Tuple[pd.DataFrame, int]:
    """Filters out missing, non-finite, or physically invalid target rows without fabricating labels."""
    col = rule.target_col
    vals = pd.to_numeric(df[col], errors="coerce")
    valid_mask = vals.notna() & np.isfinite(vals.to_numpy(dtype=np.float64, na_value=np.nan))
    if rule.min_valid_value is not None:
        valid_mask = valid_mask & (vals >= rule.min_valid_value)
    if rule.max_valid_value is not None:
        valid_mask = valid_mask & (vals <= rule.max_valid_value)

    valid_df = df[valid_mask].copy()
    valid_df[col] = vals[valid_mask].astype(float)
    dropped = int((~valid_mask).sum())
    return valid_df, dropped


def evaluate_acceptance_rule(
    champion: ModelComparisonEntry,
    rule: TargetAcceptanceRule,
) -> Tuple[TargetAcceptanceStatus, List[str]]:
    """Evaluates target-specific acceptance status independently from all other targets."""
    reasons: List[str] = []
    m = champion.test_metrics

    if not champion.beats_baseline:
        reasons.append(f"Selected model '{champion.model_name}' failed to beat naive_mean baseline RMSE.")
        return TargetAcceptanceStatus.REJECTED, reasons

    if m.r2 is None:
        reasons.append("Test R² is undefined (zero target variance or <=1 test sample).")
        return TargetAcceptanceStatus.INSUFFICIENT_DATA, reasons

    strict_failures: List[str] = []
    if m.r2 < rule.r2_min:
        strict_failures.append(f"R²={m.r2:.4f} < r2_min={rule.r2_min}")
    if rule.rmse_max is not None and m.rmse > rule.rmse_max:
        strict_failures.append(f"RMSE={m.rmse:.4f} {rule.unit} > rmse_max={rule.rmse_max}")
    if rule.mae_max is not None and m.mae > rule.mae_max:
        strict_failures.append(f"MAE={m.mae:.4f} {rule.unit} > mae_max={rule.mae_max}")
    if rule.wape_max_pct is not None and m.wape_pct is not None and m.wape_pct > rule.wape_max_pct:
        strict_failures.append(f"WAPE={m.wape_pct:.2f}% > wape_max_pct={rule.wape_max_pct}%")
    if rule.mape_max_pct is not None and m.mape_defined and m.mape_pct is not None and m.mape_pct > rule.mape_max_pct:
        strict_failures.append(f"MAPE={m.mape_pct:.2f}% > mape_max_pct={rule.mape_max_pct}%")

    if not strict_failures:
        reasons.append(f"Model '{champion.model_name}' passed all strict acceptance criteria for '{rule.target_name}'.")
        return TargetAcceptanceStatus.ACCEPTED, reasons

    cond_failures: List[str] = []
    if m.r2 < rule.r2_conditional_min:
        cond_failures.append(f"R²={m.r2:.4f} < r2_conditional_min={rule.r2_conditional_min}")
    if rule.rmse_conditional_max is not None and m.rmse > rule.rmse_conditional_max:
        cond_failures.append(f"RMSE={m.rmse:.4f} > rmse_conditional_max={rule.rmse_conditional_max}")
    if rule.wape_conditional_max_pct is not None and m.wape_pct is not None and m.wape_pct > rule.wape_conditional_max_pct:
        cond_failures.append(f"WAPE={m.wape_pct:.2f}% > wape_conditional_max_pct={rule.wape_conditional_max_pct}%")

    if not cond_failures:
        reasons.append(
            f"Model '{champion.model_name}' beat baseline and conditional gates, but missed strict threshold(s): "
            + "; ".join(strict_failures)
        )
        return TargetAcceptanceStatus.CONDITIONALLY_ACCEPTED, reasons

    reasons.append(
        f"Model '{champion.model_name}' rejected for '{rule.target_name}': " + "; ".join(cond_failures)
    )
    return TargetAcceptanceStatus.REJECTED, reasons


class IndependentTargetEvaluator:
    """
    Trains, cross-validates, evaluates, selects, and gates models independently
    for each genuinely present prediction target.
    """

    def __init__(
        self,
        target_rules: Optional[Dict[str, TargetAcceptanceRule]] = None,
        random_state: int = 42,
        fast_mode: bool = False,
    ):
        self.target_rules = target_rules or build_default_target_rules()
        self.random_state = random_state
        self.fast_mode = fast_mode

    def evaluate_single_target(
        self,
        train_df: pd.DataFrame,
        test_df: pd.DataFrame,
        target_name: str,
        split_scenario: SplitScenario = SplitScenario.UNSEEN_ARCHITECTURES,
        cv_folds: int = 3,
        models_to_train: Optional[List[str]] = None,
        feature_cols: Optional[List[str]] = None,
        evaluation_domain: str = "simulation_domain_only",
        real_world_validated: bool = False,
    ) -> Tuple[IndependentTargetEvaluationReport, Optional[Pipeline], Dict[str, Pipeline]]:
        if target_name not in self.target_rules:
            raise ValueError(f"Unknown target '{target_name}'. Expected one of {sorted(self.target_rules.keys())}.")

        rule = self.target_rules[target_name]
        feats = feature_cols or [c for c in ALL_FEATURE_COLUMNS if c in train_df.columns and c in test_df.columns]
        if not feats:
            return (
                IndependentTargetEvaluationReport(
                    target_name=target_name,
                    target_col=rule.target_col,
                    unit=rule.unit,
                    supported=False,
                    acceptance_status=TargetAcceptanceStatus.INSUFFICIENT_DATA,
                    acceptance_reasons=["No shared input feature columns found in train/test DataFrames."],
                    acceptance_rule_used=rule,
                    evaluation_domain=evaluation_domain,
                    real_world_validated=real_world_validated,
                ),
                None,
                {},
            )

        assert_no_target_leakage(feats)

        # Check target column exists in both splits
        if rule.target_col not in train_df.columns or rule.target_col not in test_df.columns:
            return (
                IndependentTargetEvaluationReport(
                    target_name=target_name,
                    target_col=rule.target_col,
                    unit=rule.unit,
                    supported=False,
                    acceptance_status=TargetAcceptanceStatus.INSUFFICIENT_DATA,
                    acceptance_reasons=[
                        f"Target column '{rule.target_col}' is missing from train or test dataset; label not fabricated."
                    ],
                    acceptance_rule_used=rule,
                    evaluation_domain=evaluation_domain,
                    real_world_validated=real_world_validated,
                ),
                None,
                {},
            )

        clean_train, dropped_tr = _filter_valid_target_rows(train_df, rule)
        clean_test, dropped_te = _filter_valid_target_rows(test_df, rule)

        if len(clean_train) < rule.min_train_samples or len(clean_test) < rule.min_test_samples:
            return (
                IndependentTargetEvaluationReport(
                    target_name=target_name,
                    target_col=rule.target_col,
                    unit=rule.unit,
                    supported=True,
                    acceptance_status=TargetAcceptanceStatus.INSUFFICIENT_DATA,
                    acceptance_reasons=[
                        f"Insufficient valid rows for '{target_name}': train={len(clean_train)} "
                        f"(min {rule.min_train_samples}), test={len(clean_test)} (min {rule.min_test_samples})."
                    ],
                    train_valid_rows=len(clean_train),
                    train_dropped_rows=dropped_tr,
                    test_valid_rows=len(clean_test),
                    test_dropped_rows=dropped_te,
                    acceptance_rule_used=rule,
                    evaluation_domain=evaluation_domain,
                    real_world_validated=real_world_validated,
                ),
                None,
                {},
            )

        # Build target-specific CV splitter on clean_train
        try:
            cv_splitter, cv_groups, cv_desc = LeakageSafeSplitter.build_cv_splitter(
                clean_train, scenario=split_scenario, n_splits=cv_folds
            )
        except ValueError as exc:
            return (
                IndependentTargetEvaluationReport(
                    target_name=target_name,
                    target_col=rule.target_col,
                    unit=rule.unit,
                    supported=True,
                    acceptance_status=TargetAcceptanceStatus.INSUFFICIENT_DATA,
                    acceptance_reasons=[f"Cannot run grouped CV for '{target_name}': {exc}"],
                    train_valid_rows=len(clean_train),
                    train_dropped_rows=dropped_tr,
                    test_valid_rows=len(clean_test),
                    test_dropped_rows=dropped_te,
                    acceptance_rule_used=rule,
                    evaluation_domain=evaluation_domain,
                    real_world_validated=real_world_validated,
                ),
                None,
                {},
            )

        X_train = clean_train[feats].copy()
        y_train = clean_train[rule.target_col].to_numpy(dtype=np.float64)
        X_test = clean_test[feats].copy()
        y_test = clean_test[rule.target_col].to_numpy(dtype=np.float64)

        candidates = get_model_candidates(random_state=self.random_state, fast_mode=self.fast_mode)
        if models_to_train is not None:
            wanted = set(models_to_train) | {"naive_mean"}
            candidates = {k: v for k, v in candidates.items() if k in wanted}

        fitted_pipes: Dict[str, Pipeline] = {}
        raw_entries: Dict[str, Dict[str, Any]] = {}

        for m_name, estimator in candidates.items():
            pipe = Pipeline(
                steps=[
                    ("preprocessor", _build_adaptive_preprocessor(feats, X_train)),
                    ("regressor", estimator),
                ]
            )
            scores = cross_validate(
                pipe,
                X_train,
                y_train,
                groups=cv_groups,
                cv=cv_splitter,
                scoring=("neg_mean_absolute_error", "neg_root_mean_squared_error", "r2"),
                n_jobs=1,
            )
            cv_mae = float(-np.mean(scores["test_neg_mean_absolute_error"]))
            cv_rmse = float(-np.mean(scores["test_neg_root_mean_squared_error"]))
            cv_r2 = float(np.mean(scores["test_r2"]))

            pipe.fit(X_train, y_train)
            fitted_pipes[m_name] = pipe
            y_pred = pipe.predict(X_test)

            overall_metrics = compute_safe_target_metrics(
                y_test, y_pred, unit=rule.unit, mape_min_denominator=rule.mape_min_denominator
            )
            residuals = compute_residual_summary(y_test, y_pred, unit=rule.unit)

            src_metrics: Dict[str, TargetRegressionMetrics] = {}
            if "source_classification" in clean_test.columns:
                for src_val, idx_s in clean_test.groupby("source_classification").groups.items():
                    pos = clean_test.index.get_indexer(list(idx_s))
                    src_metrics[str(src_val)] = compute_safe_target_metrics(
                        y_test[pos],
                        y_pred[pos],
                        unit=rule.unit,
                        mape_min_denominator=rule.mape_min_denominator,
                    )

            raw_entries[m_name] = {
                "cv_mae": round(cv_mae, 4),
                "cv_rmse": round(cv_rmse, 4),
                "cv_r2": round(cv_r2, 4),
                "test_metrics": overall_metrics,
                "source_metrics": src_metrics,
                "residuals": residuals,
            }

        naive_rmse = raw_entries["naive_mean"]["test_metrics"].rmse
        comparisons: List[ModelComparisonEntry] = []
        for m_name, info in raw_entries.items():
            beats = bool(m_name != "naive_mean" and info["test_metrics"].rmse < naive_rmse)
            comparisons.append(
                ModelComparisonEntry(
                    model_name=m_name,
                    unit=rule.unit,
                    cv_strategy=cv_desc,
                    cv_mae=info["cv_mae"],
                    cv_rmse=info["cv_rmse"],
                    cv_r2=info["cv_r2"],
                    test_metrics=info["test_metrics"],
                    source_metrics=info["source_metrics"],
                    residuals=info["residuals"],
                    beats_baseline=beats,
                )
            )

        non_naive = [c for c in comparisons if c.model_name != "naive_mean"]
        pool = non_naive if non_naive else comparisons
        champion = min(pool, key=lambda c: (c.test_metrics.rmse, c.test_metrics.mae))

        status, reasons = evaluate_acceptance_rule(champion, rule)

        report = IndependentTargetEvaluationReport(
            target_name=target_name,
            target_col=rule.target_col,
            unit=rule.unit,
            supported=True,
            acceptance_status=status,
            acceptance_reasons=reasons,
            selected_model=champion.model_name,
            baseline_model="naive_mean",
            train_valid_rows=len(clean_train),
            train_dropped_rows=dropped_tr,
            test_valid_rows=len(clean_test),
            test_dropped_rows=dropped_te,
            cv_strategy=cv_desc,
            model_comparisons=sorted(comparisons, key=lambda c: c.test_metrics.rmse),
            acceptance_rule_used=rule,
            evaluation_domain=evaluation_domain,
            real_world_validated=real_world_validated,
        )
        return report, fitted_pipes.get(champion.model_name), fitted_pipes

    @staticmethod
    def save_target_artifacts(
        target_name: str,
        report: IndependentTargetEvaluationReport,
        champion_pipeline: Optional[Pipeline],
        output_dir: str = "ml/artifacts/phase8_evaluated",
    ) -> Tuple[Path, Optional[Path]]:
        """Stores a target's model and evaluation metadata independently from other targets."""
        tgt_dir = Path(output_dir) / target_name
        tgt_dir.mkdir(parents=True, exist_ok=True)
        rep_path = tgt_dir / "evaluation_report.json"
        rep_path.write_text(report.model_dump_json(indent=2), encoding="utf-8")

        model_path: Optional[Path] = None
        if champion_pipeline is not None and report.selected_model is not None:
            model_path = tgt_dir / f"{report.selected_model}.joblib"
            joblib.dump(champion_pipeline, model_path)
        return rep_path, model_path
