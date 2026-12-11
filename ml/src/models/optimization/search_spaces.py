from __future__ import annotations

import itertools
from typing import Any, Dict, List

import numpy as np
from scipy.stats import loguniform, randint, uniform

from ml.src.models.optimization.schemas import NumericHyperparamSpec, TargetSearchSpace


def _common_regularization_specs(
    reg_alpha_high: float = 2.0,
    reg_lambda_high: float = 5.0,
    gamma_high: float = 1.0,
) -> Dict[str, NumericHyperparamSpec]:
    return {
        "gamma": NumericHyperparamSpec(
            name="gamma",
            param_type="float",
            low=0.0,
            high=gamma_high,
            grid_values=[0.0, round(gamma_high * 0.25, 3)],
            description="Minimum loss reduction required for further tree split",
        ),
        "reg_alpha": NumericHyperparamSpec(
            name="reg_alpha",
            param_type="float",
            low=1e-4,
            high=reg_alpha_high,
            log=True,
            grid_values=[0.01, 0.2],
            description="L1 regularization weight",
        ),
        "reg_lambda": NumericHyperparamSpec(
            name="reg_lambda",
            param_type="float",
            low=0.1,
            high=reg_lambda_high,
            log=True,
            grid_values=[1.0, 2.5],
            description="L2 regularization weight",
        ),
    }


def build_default_search_spaces() -> Dict[str, TargetSearchSpace]:
    """
    Target-specific XGBoost search spaces calibrated to each Phase 8 target's
    distribution and complexity (without hardcoding one single space for all targets).
    """
    return {
        "latency": TargetSearchSpace(
            target_name="latency",
            search_space_version="1.0.0",
            parameters={
                "learning_rate": NumericHyperparamSpec(
                    name="learning_rate", param_type="float", low=0.015, high=0.20, log=True,
                    grid_values=[0.04, 0.08, 0.14], description="Boosting step size",
                ),
                "max_depth": NumericHyperparamSpec(
                    name="max_depth", param_type="int", low=3, high=8,
                    grid_values=[4, 6], description="Maximum tree depth for tail interactions",
                ),
                "n_estimators": NumericHyperparamSpec(
                    name="n_estimators", param_type="int", low=60, high=260, step=20,
                    grid_values=[80, 160], description="Number of boosting trees",
                ),
                "subsample": NumericHyperparamSpec(
                    name="subsample", param_type="float", low=0.65, high=1.0,
                    grid_values=[0.8, 0.95], description="Row subsampling ratio",
                ),
                "colsample_bytree": NumericHyperparamSpec(
                    name="colsample_bytree", param_type="float", low=0.65, high=1.0,
                    grid_values=[0.8, 1.0], description="Feature subsampling ratio per tree",
                ),
                "min_child_weight": NumericHyperparamSpec(
                    name="min_child_weight", param_type="int", low=1, high=8,
                    grid_values=[1, 3], description="Minimum sum of instance weight in a child",
                ),
                **_common_regularization_specs(reg_alpha_high=3.0, reg_lambda_high=8.0, gamma_high=1.5),
            },
        ),
        "throughput": TargetSearchSpace(
            target_name="throughput",
            search_space_version="1.0.0",
            parameters={
                "learning_rate": NumericHyperparamSpec(
                    name="learning_rate", param_type="float", low=0.02, high=0.22, log=True,
                    grid_values=[0.05, 0.10, 0.16],
                ),
                "max_depth": NumericHyperparamSpec(
                    name="max_depth", param_type="int", low=3, high=8,
                    grid_values=[4, 6],
                ),
                "n_estimators": NumericHyperparamSpec(
                    name="n_estimators", param_type="int", low=60, high=240, step=20,
                    grid_values=[100, 180],
                ),
                "subsample": NumericHyperparamSpec(
                    name="subsample", param_type="float", low=0.70, high=1.0,
                    grid_values=[0.85, 1.0],
                ),
                "colsample_bytree": NumericHyperparamSpec(
                    name="colsample_bytree", param_type="float", low=0.70, high=1.0,
                    grid_values=[0.85, 1.0],
                ),
                "min_child_weight": NumericHyperparamSpec(
                    name="min_child_weight", param_type="int", low=1, high=6,
                    grid_values=[1, 3],
                ),
                **_common_regularization_specs(reg_alpha_high=2.0, reg_lambda_high=5.0, gamma_high=1.0),
            },
        ),
        "cost": TargetSearchSpace(
            target_name="cost",
            search_space_version="1.0.0",
            parameters={
                "learning_rate": NumericHyperparamSpec(
                    name="learning_rate", param_type="float", low=0.02, high=0.25, log=True,
                    grid_values=[0.05, 0.10, 0.18],
                ),
                "max_depth": NumericHyperparamSpec(
                    name="max_depth", param_type="int", low=2, high=6,
                    grid_values=[3, 5], description="Shallower trees suit additive cost structures",
                ),
                "n_estimators": NumericHyperparamSpec(
                    name="n_estimators", param_type="int", low=50, high=225, step=25,
                    grid_values=[75, 150],
                ),
                "subsample": NumericHyperparamSpec(
                    name="subsample", param_type="float", low=0.75, high=1.0,
                    grid_values=[0.85, 1.0],
                ),
                "colsample_bytree": NumericHyperparamSpec(
                    name="colsample_bytree", param_type="float", low=0.75, high=1.0,
                    grid_values=[0.85, 1.0],
                ),
                "min_child_weight": NumericHyperparamSpec(
                    name="min_child_weight", param_type="int", low=1, high=5,
                    grid_values=[1, 3],
                ),
                **_common_regularization_specs(reg_alpha_high=1.5, reg_lambda_high=4.0, gamma_high=0.5),
            },
        ),
        "cpu": TargetSearchSpace(
            target_name="cpu",
            search_space_version="1.0.0",
            parameters={
                "learning_rate": NumericHyperparamSpec(
                    name="learning_rate", param_type="float", low=0.02, high=0.22, log=True,
                    grid_values=[0.04, 0.08, 0.15],
                ),
                "max_depth": NumericHyperparamSpec(
                    name="max_depth", param_type="int", low=3, high=7,
                    grid_values=[4, 6],
                ),
                "n_estimators": NumericHyperparamSpec(
                    name="n_estimators", param_type="int", low=60, high=220, step=20,
                    grid_values=[80, 160],
                ),
                "subsample": NumericHyperparamSpec(
                    name="subsample", param_type="float", low=0.70, high=1.0,
                    grid_values=[0.8, 0.95],
                ),
                "colsample_bytree": NumericHyperparamSpec(
                    name="colsample_bytree", param_type="float", low=0.70, high=1.0,
                    grid_values=[0.8, 1.0],
                ),
                "min_child_weight": NumericHyperparamSpec(
                    name="min_child_weight", param_type="int", low=1, high=6,
                    grid_values=[1, 4],
                ),
                **_common_regularization_specs(reg_alpha_high=2.0, reg_lambda_high=5.0, gamma_high=0.8),
            },
        ),
        "memory": TargetSearchSpace(
            target_name="memory",
            search_space_version="1.0.0",
            parameters={
                "learning_rate": NumericHyperparamSpec(
                    name="learning_rate", param_type="float", low=0.02, high=0.22, log=True,
                    grid_values=[0.04, 0.08, 0.15],
                ),
                "max_depth": NumericHyperparamSpec(
                    name="max_depth", param_type="int", low=3, high=7,
                    grid_values=[3, 5],
                ),
                "n_estimators": NumericHyperparamSpec(
                    name="n_estimators", param_type="int", low=60, high=220, step=20,
                    grid_values=[80, 160],
                ),
                "subsample": NumericHyperparamSpec(
                    name="subsample", param_type="float", low=0.70, high=1.0,
                    grid_values=[0.8, 1.0],
                ),
                "colsample_bytree": NumericHyperparamSpec(
                    name="colsample_bytree", param_type="float", low=0.70, high=1.0,
                    grid_values=[0.8, 1.0],
                ),
                "min_child_weight": NumericHyperparamSpec(
                    name="min_child_weight", param_type="int", low=1, high=6,
                    grid_values=[1, 4],
                ),
                **_common_regularization_specs(reg_alpha_high=2.0, reg_lambda_high=5.0, gamma_high=0.8),
            },
        ),
        "scalability": TargetSearchSpace(
            target_name="scalability",
            search_space_version="1.0.0",
            parameters={
                "learning_rate": NumericHyperparamSpec(
                    name="learning_rate", param_type="float", low=0.01, high=0.18, log=True,
                    grid_values=[0.03, 0.07, 0.12],
                ),
                "max_depth": NumericHyperparamSpec(
                    name="max_depth", param_type="int", low=3, high=7,
                    grid_values=[3, 5], description="Stronger regularization for noisy scalability headroom",
                ),
                "n_estimators": NumericHyperparamSpec(
                    name="n_estimators", param_type="int", low=60, high=240, step=20,
                    grid_values=[80, 160],
                ),
                "subsample": NumericHyperparamSpec(
                    name="subsample", param_type="float", low=0.60, high=0.95,
                    grid_values=[0.75, 0.90],
                ),
                "colsample_bytree": NumericHyperparamSpec(
                    name="colsample_bytree", param_type="float", low=0.60, high=0.95,
                    grid_values=[0.75, 0.90],
                ),
                "min_child_weight": NumericHyperparamSpec(
                    name="min_child_weight", param_type="int", low=2, high=10,
                    grid_values=[2, 5],
                ),
                **_common_regularization_specs(reg_alpha_high=5.0, reg_lambda_high=10.0, gamma_high=2.0),
            },
        ),
        "reliability": TargetSearchSpace(
            target_name="reliability",
            search_space_version="1.0.0",
            parameters={
                "learning_rate": NumericHyperparamSpec(
                    name="learning_rate", param_type="float", low=0.015, high=0.20, log=True,
                    grid_values=[0.04, 0.08, 0.14],
                ),
                "max_depth": NumericHyperparamSpec(
                    name="max_depth", param_type="int", low=2, high=6,
                    grid_values=[3, 5],
                ),
                "n_estimators": NumericHyperparamSpec(
                    name="n_estimators", param_type="int", low=60, high=220, step=20,
                    grid_values=[80, 160],
                ),
                "subsample": NumericHyperparamSpec(
                    name="subsample", param_type="float", low=0.70, high=1.0,
                    grid_values=[0.8, 1.0],
                ),
                "colsample_bytree": NumericHyperparamSpec(
                    name="colsample_bytree", param_type="float", low=0.70, high=1.0,
                    grid_values=[0.8, 1.0],
                ),
                "min_child_weight": NumericHyperparamSpec(
                    name="min_child_weight", param_type="int", low=1, high=8,
                    grid_values=[1, 4],
                ),
                **_common_regularization_specs(reg_alpha_high=2.0, reg_lambda_high=6.0, gamma_high=1.0),
            },
        ),
    }


def validate_xgboost_params(params: Dict[str, Any]) -> Dict[str, Any]:
    """
    Validates concrete XGBoost hyperparameters against XGBoost 3.x API rules.
    Raises ValueError on invalid types, booleans, non-finite values, or out-of-domain parameters.
    """
    cleaned = dict(params)
    if "learning_rate" in cleaned:
        raw = cleaned["learning_rate"]
        if isinstance(raw, bool) or not isinstance(raw, (int, float, np.number)):
            raise ValueError(f"Invalid learning_rate={raw!r}: expected float in (0.0, 1.0].")
        lr = float(raw)
        if not np.isfinite(lr) or lr <= 0.0 or lr > 1.0:
            raise ValueError(f"Invalid learning_rate={lr}: expected finite float in (0.0, 1.0].")
        cleaned["learning_rate"] = lr

    for int_key in ("max_depth", "n_estimators", "min_child_weight"):
        if int_key in cleaned:
            raw = cleaned[int_key]
            if isinstance(raw, bool) or not isinstance(raw, (int, float, np.number)):
                raise ValueError(f"Invalid {int_key}={raw!r}: expected integer >= 1.")
            fval = float(raw)
            if not np.isfinite(fval) or abs(fval - round(fval)) > 1e-9:
                raise ValueError(f"Parameter '{int_key}' must be an integer; got {raw!r}.")
            iv = int(round(fval))
            if iv < 1:
                raise ValueError(f"Invalid {int_key}={iv}: expected integer >= 1.")
            cleaned[int_key] = iv

    for frac_key in ("subsample", "colsample_bytree"):
        if frac_key in cleaned:
            raw = cleaned[frac_key]
            if isinstance(raw, bool) or not isinstance(raw, (int, float, np.number)):
                raise ValueError(f"Invalid {frac_key}={raw!r}: expected float in (0.0, 1.0].")
            fv = float(raw)
            if not np.isfinite(fv) or fv <= 0.0 or fv > 1.0:
                raise ValueError(f"Invalid {frac_key}={fv}: expected finite float in (0.0, 1.0].")
            cleaned[frac_key] = fv

    for nn_key in ("gamma", "reg_alpha", "reg_lambda"):
        if nn_key in cleaned:
            raw = cleaned[nn_key]
            if isinstance(raw, bool) or not isinstance(raw, (int, float, np.number)):
                raise ValueError(f"Invalid {nn_key}={raw!r}: expected float >= 0.0.")
            nv = float(raw)
            if not np.isfinite(nv) or nv < 0.0:
                raise ValueError(f"Invalid {nn_key}={nv}: expected finite float >= 0.0.")
            cleaned[nn_key] = nv

    if "booster" in cleaned:
        valid_boosters = {"gbtree", "gblinear", "dart"}
        if cleaned["booster"] not in valid_boosters:
            raise ValueError(
                f"Invalid booster={cleaned['booster']!r}: expected one of {sorted(valid_boosters)}."
            )

    if "tree_method" in cleaned:
        valid_tm = {"auto", "exact", "approx", "hist"}
        if cleaned["tree_method"] not in valid_tm:
            raise ValueError(
                f"Invalid tree_method={cleaned['tree_method']!r}: expected one of {sorted(valid_tm)}."
            )

    if cleaned.get("booster") == "gblinear" and any(k in cleaned for k in ("max_depth", "colsample_bytree")):
        raise ValueError(
            "Invalid XGBoost combination: booster='gblinear' does not accept tree-only parameters 'max_depth' or 'colsample_bytree'."
        )

    allowed_keys = {
        "learning_rate",
        "max_depth",
        "n_estimators",
        "subsample",
        "colsample_bytree",
        "min_child_weight",
        "gamma",
        "reg_alpha",
        "reg_lambda",
        "booster",
        "tree_method",
    }
    unknown = set(cleaned.keys()) - allowed_keys
    if unknown:
        raise ValueError(f"Unsupported XGBoost search parameter(s): {sorted(unknown)}")

    return cleaned


def validate_search_space(search_space: TargetSearchSpace) -> TargetSearchSpace:
    """
    Validates a TargetSearchSpace boundaries, integer step divisibility, and XGBoost domain
    constraints upfront before starting any optimizer trials.
    """
    if not search_space.parameters:
        raise ValueError(f"Search space for '{search_space.target_name}' cannot be empty.")

    for p_name, spec in search_space.parameters.items():
        if p_name != spec.name:
            raise ValueError(f"Search space key '{p_name}' does not match spec.name '{spec.name}'.")
        if spec.param_type == "int":
            if abs(spec.low - round(spec.low)) > 1e-9 or abs(spec.high - round(spec.high)) > 1e-9:
                raise ValueError(
                    f"Integer search parameter '{p_name}' requires integer bounds; got [{spec.low}, {spec.high}]."
                )
            if spec.step is not None:
                if abs(spec.step - round(spec.step)) > 1e-9 or int(round(spec.step)) < 1:
                    raise ValueError(f"Integer search parameter '{p_name}' requires positive integer step; got {spec.step}.")
                span = int(round(spec.high)) - int(round(spec.low))
                step_i = int(round(spec.step))
                if span % step_i != 0:
                    raise ValueError(
                        f"Integer search parameter '{p_name}' range [{spec.low}, {spec.high}] is not divisible by step={step_i}."
                    )
        validate_xgboost_params({p_name: int(round(spec.low)) if spec.param_type == "int" else float(spec.low)})
        validate_xgboost_params({p_name: int(round(spec.high)) if spec.param_type == "int" else float(spec.high)})
        for gv in spec.grid_values:
            validate_xgboost_params({p_name: int(round(gv)) if spec.param_type == "int" else float(gv)})
    return search_space


def validate_custom_param_grid(
    custom_param_grid: Dict[str, List[Any]],
    max_candidates: int = 36,
    prefixed_for_pipeline: bool = True,
) -> Dict[str, List[Any]]:
    """
    Upfront validator for user-supplied GridSearchCV parameter grids before fitting begins.
    Normalizes optional 'regressor__' prefixes, validates every parameter value and combination,
    and enforces non-empty distributions within `max_candidates`.
    """
    if not custom_param_grid:
        raise ValueError("Custom GridSearchCV parameter grid cannot be empty.")

    prefix = "regressor__" if prefixed_for_pipeline else ""
    cleaned_raw: Dict[str, List[Any]] = {}
    n_combos = 1
    for raw_key, vals in custom_param_grid.items():
        clean_key = raw_key.replace("regressor__", "", 1) if raw_key.startswith("regressor__") else raw_key
        if not isinstance(vals, (list, tuple)) or len(vals) == 0:
            raise ValueError(f"Custom GridSearchCV parameter '{clean_key}' must be a non-empty list of values.")
        validated_vals: List[Any] = []
        for v in vals:
            checked = validate_xgboost_params({clean_key: v})
            validated_vals.append(checked[clean_key])
        if clean_key in cleaned_raw:
            raise ValueError(f"Duplicate custom GridSearchCV parameter '{clean_key}'.")
        cleaned_raw[clean_key] = validated_vals
        n_combos *= len(validated_vals)

    if n_combos > max_candidates:
        raise ValueError(
            f"Custom GridSearchCV grid size ({n_combos}) exceeds max_grid_candidates={max_candidates}."
        )

    for combo in itertools.product(*cleaned_raw.values()):
        validate_xgboost_params(dict(zip(cleaned_raw.keys(), combo)))

    return {f"{prefix}{k}": v for k, v in cleaned_raw.items()}


def suggest_optuna_params(trial: Any, search_space: TargetSearchSpace) -> Dict[str, Any]:
    """Samples a valid hyperparameter configuration from an Optuna Trial."""
    params: Dict[str, Any] = {}
    for p_name, spec in search_space.parameters.items():
        if spec.param_type == "int":
            step = int(spec.step) if spec.step is not None else 1
            params[p_name] = trial.suggest_int(p_name, int(spec.low), int(spec.high), step=step)
        else:
            params[p_name] = trial.suggest_float(p_name, float(spec.low), float(spec.high), log=spec.log)
    return validate_xgboost_params(params)


def build_grid_search_param_grid(
    search_space: TargetSearchSpace,
    max_candidates: int = 36,
    prefixed_for_pipeline: bool = True,
) -> Dict[str, List[Any]]:
    """
    Converts a TargetSearchSpace into a discrete GridSearchCV parameter grid
    respecting `max_candidates` (pruning optional regularization axes first if needed).
    """
    prefix = "regressor__" if prefixed_for_pipeline else ""
    grid: Dict[str, List[Any]] = {}
    for p_name, spec in search_space.parameters.items():
        if spec.grid_values:
            vals = [int(round(v)) if spec.param_type == "int" else float(v) for v in spec.grid_values]
        elif spec.param_type == "int":
            mid = int(round((spec.low + spec.high) / 2.0))
            vals = sorted({int(spec.low), mid, int(spec.high)})
        else:
            vals = [round(float(spec.low), 4), round(float((spec.low + spec.high) / 2.0), 4)]
        grid[p_name] = vals

    def _count(g: Dict[str, List[Any]]) -> int:
        total = 1
        for v in g.values():
            total *= len(v)
        return total

    # Trim optional regularization dimensions to a single default if grid exceeds cap
    for opt_key in ("gamma", "reg_alpha", "reg_lambda", "colsample_bytree", "subsample", "min_child_weight"):
        if _count(grid) <= max_candidates:
            break
        if opt_key in grid and len(grid[opt_key]) > 1:
            grid[opt_key] = [grid[opt_key][0]]

    # Trim remaining multi-valued axes down to at most 2 values if still above cap
    for k in list(grid.keys()):
        if _count(grid) <= max_candidates:
            break
        if len(grid[k]) > 2:
            grid[k] = [grid[k][0], grid[k][-1]]

    if _count(grid) > max_candidates:
        raise ValueError(
            f"GridSearchCV candidate count ({_count(grid)}) exceeds max_grid_candidates={max_candidates}."
        )

    for combo in itertools.product(*grid.values()):
        validate_xgboost_params(dict(zip(grid.keys(), combo)))

    return {f"{prefix}{k}": v for k, v in grid.items()}


def build_random_search_distributions(
    search_space: TargetSearchSpace,
    prefixed_for_pipeline: bool = True,
) -> Dict[str, Any]:
    """
    Converts a validated TargetSearchSpace into SciPy distributions / discrete stepped
    grids for RandomizedSearchCV.
    """
    validate_search_space(search_space)
    prefix = "regressor__" if prefixed_for_pipeline else ""
    dists: Dict[str, Any] = {}
    for p_name, spec in search_space.parameters.items():
        if spec.param_type == "int":
            if spec.step is not None and int(round(spec.step)) > 1:
                step_i = int(round(spec.step))
                dists[f"{prefix}{p_name}"] = list(range(int(round(spec.low)), int(round(spec.high)) + 1, step_i))
            else:
                dists[f"{prefix}{p_name}"] = randint(int(spec.low), int(spec.high) + 1)
        elif spec.log:
            dists[f"{prefix}{p_name}"] = loguniform(float(spec.low), float(spec.high))
        else:
            dists[f"{prefix}{p_name}"] = uniform(loc=float(spec.low), scale=float(spec.high - spec.low))
    return dists
