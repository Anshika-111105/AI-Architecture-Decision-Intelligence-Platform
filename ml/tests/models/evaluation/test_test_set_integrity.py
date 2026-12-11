import json

import pytest

from ml.src.models.evaluation import (
    Phase10EvaluationConfig,
    Phase10EvaluationRunner,
    TestSetIntegrityStatus as IntegrityStatus,
)
from ml.src.models.evaluation.cross_validation import run_identical_fold_cv
from ml.src.models.optimization.experiment_tracker import ExperimentTracker
from ml.src.models.preprocessing import compute_derived_targets
from ml.src.models.provenance import EvaluationScenario
from ml.src.models.splitting import SplitScenario
from ml.tests.models.optimization.test_optimizers_and_search_spaces import make_opt_dataset


def _with_broad_rps(df):
    out = df.copy()
    # Give each architecture diverse workload traffic (matching realistic multi-load testing)
    rng = __import__("numpy").random.default_rng(123)
    rps = rng.uniform(100.0, 900.0, size=len(out))
    out["rps"] = rps
    out["concurrency"] = rps * 0.4
    out["throughput"] = (rps * 0.95).round(2)
    out["p99"] = (12.0 + 0.09 * rps + (15.0 * (out["cache"] == "none"))).round(3)
    return out


def test_test_data_never_enters_cv_and_compromised_holdout_is_flagged(monkeypatch, tmp_path):
    df = _with_broad_rps(make_opt_dataset(n_archs=12, reps_per_arch=4, seed=42))
    df = compute_derived_targets(df)
    fp = ExperimentTracker.compute_dataset_fingerprint(df)

    # Create a mock Phase 9 summary referencing the exact same dataset fingerprint & test metrics
    opt_root = tmp_path / "opt_artifacts"
    opt_root.mkdir(parents=True)
    (opt_root / "overall_summary.json").write_text(
        json.dumps(
            {
                "summary_id": "p9_mock",
                "dataset_fingerprint": fp,
                "target_experiments": {
                    "latency": {
                        "experiment_id": "exp_lat_mock",
                        "comparison": {"optimized_test_metrics": {"rmse": 20.0}},
                    }
                },
            }
        ),
        encoding="utf-8",
    )

    from ml.src.models.evaluation import evaluation_runner as er_mod

    seen_cv_rows = []
    orig_cv = run_identical_fold_cv

    def spy_cv(*args, **kwargs):
        dev_df = kwargs.get("dev_df")
        seen_cv_rows.append(len(dev_df))
        return orig_cv(*args, **kwargs)

    monkeypatch.setattr(er_mod, "run_identical_fold_cv", spy_cv)

    cfg = Phase10EvaluationConfig(
        cv_folds=3,
        random_seed=42,
        fast_mode=True,
        optimization_artifact_root=str(opt_root),
        evaluation_artifact_root=str(tmp_path / "eval_out"),
        candidate_models=["linear_regression", "xgboost"],
    )
    rep = Phase10EvaluationRunner(config=cfg).run(
        df,
        evaluation_scenario=EvaluationScenario.SIMULATION_ONLY,
        split_scenario=SplitScenario.UNSEEN_ARCHITECTURES,
        targets=["latency"],
        persist_artifacts=True,
        report_dir=str(tmp_path / "reports"),
    )

    # Compromised test set explicitly detected & NOT presented as unbiased final test
    assert rep.test_integrity_audit.status == IntegrityStatus.COMPROMISED_REPEATED_EXAMINATION
    assert rep.test_integrity_audit.independent_final_test_status == "PENDING_FRESH_UNSEEN_DATA"
    assert "PENDING_FRESH_UNSEEN_DATA" in rep.selection_decisions["latency"].final_test_status
    assert rep.selection_decisions["latency"].final_test_metrics is None

    # CV saw ONLY train_df rows, strictly fewer than total df (train + val + test)
    assert seen_cv_rows[0] == rep.split_validation.record_counts["train"]
    assert seen_cv_rows[0] < len(df)


def test_fresh_untouched_holdout_evaluated_single_use_only_after_selection(tmp_path):
    dev_df = _with_broad_rps(make_opt_dataset(n_archs=12, reps_per_arch=4, seed=42))
    fresh_holdout = _with_broad_rps(make_opt_dataset(n_archs=4, reps_per_arch=3, seed=99))
    # Disjoint fresh architectures never seen in dev_df
    fresh_holdout["architecture_id"] = fresh_holdout["architecture_id"].apply(lambda x: f"fresh_{x}")
    fresh_holdout["architecture_config_hash"] = fresh_holdout["architecture_config_hash"].apply(lambda x: f"fresh_{x}")
    fresh_holdout["workload_id"] = fresh_holdout["workload_id"].apply(lambda x: f"fresh_{x}")

    cfg = Phase10EvaluationConfig(
        cv_folds=3,
        random_seed=42,
        fast_mode=True,
        practical_thresholds_team_approved=True,
        require_real_data_for_full_approval=False,
        optimization_artifact_root=str(tmp_path / "empty_opt"),
        evaluation_artifact_root=str(tmp_path / "eval_fresh"),
        candidate_models=["linear_regression", "random_forest", "gradient_boosting", "xgboost"],
    )
    rep = Phase10EvaluationRunner(config=cfg).run(
        dev_df,
        targets=["latency"],
        fresh_holdout_df=fresh_holdout,
        persist_artifacts=True,
        report_dir=str(tmp_path / "reports_fresh"),
    )
    assert rep.test_integrity_audit.status == IntegrityStatus.FRESH_UNTOUCHED_SINGLE_USE
    dec = rep.selection_decisions["latency"]
    assert dec.selected_model is not None
    assert dec.final_test_status == "EVALUATED_SINGLE_USE"
    assert dec.final_test_metrics is not None
    assert dec.final_test_metrics.n_samples == len(fresh_holdout)
