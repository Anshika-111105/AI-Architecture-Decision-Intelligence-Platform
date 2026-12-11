import numpy as np
import pytest

from ml.src.models.evaluation.cross_validation import run_identical_fold_cv
from ml.src.models.splitting import SplitScenario
from ml.src.models.target_evaluator import build_default_target_rules
from ml.tests.models.optimization.test_optimizers_and_search_spaces import make_opt_dataset


def test_identical_folds_group_isolation_and_temporal_split():
    df = make_opt_dataset(n_archs=12, reps_per_arch=4, seed=42)
    t_rule = build_default_target_rules()["latency"]
    feats = ["architecture_pattern", "database", "cache", "service_count", "replica_count", "cpu_limit", "rps"]

    sums1, missing1, desc1, fids1 = run_identical_fold_cv(
        dev_df=df,
        target_rule=t_rule,
        feature_cols=feats,
        candidate_names=["linear_regression", "random_forest", "gradient_boosting", "xgboost"],
        split_scenario=SplitScenario.UNSEEN_ARCHITECTURES,
        cv_folds=3,
        random_state=42,
        fast_mode=True,
    )
    sums2, _, _, _ = run_identical_fold_cv(
        dev_df=df,
        target_rule=t_rule,
        feature_cols=feats,
        candidate_names=["linear_regression", "random_forest", "gradient_boosting", "xgboost"],
        split_scenario=SplitScenario.UNSEEN_ARCHITECTURES,
        cv_folds=3,
        random_state=42,
        fast_mode=True,
    )
    assert missing1 == []
    assert "GroupKFold" in desc1
    assert fids1 == [0, 1, 2]

    ref_folds = [(f.train_samples, f.val_samples, f.train_groups, f.val_groups) for f in sums1["linear_regression"].fold_records]
    for m_name, cand in sums1.items():
        assert cand.n_folds_completed == 3
        assert cand.n_folds_failed == 0
        assert [(f.train_samples, f.val_samples, f.train_groups, f.val_groups) for f in cand.fold_records] == ref_folds
        assert cand.rmse_stats.mean == sums2[m_name].rmse_stats.mean
        assert cand.mae_stats.std is not None and cand.rmse_stats.median is not None

    # Temporal TimeSeriesSplit (training sizes must grow monotonically)
    sums_tmp, _, desc_tmp, _ = run_identical_fold_cv(
        dev_df=df,
        target_rule=t_rule,
        feature_cols=feats,
        candidate_names=["linear_regression", "xgboost"],
        split_scenario=SplitScenario.FUTURE_OBSERVATIONS,
        cv_folds=3,
        random_state=42,
        fast_mode=True,
    )
    assert "TimeSeriesSplit" in desc_tmp
    tr_sizes = [f.train_samples for f in sums_tmp["linear_regression"].fold_records]
    assert tr_sizes == sorted(tr_sizes) and tr_sizes[0] < tr_sizes[-1]


def test_failed_fold_is_recorded_without_silent_discard(monkeypatch):
    df = make_opt_dataset(n_archs=12, reps_per_arch=4, seed=42)
    t_rule = build_default_target_rules()["latency"]
    feats = ["architecture_pattern", "database", "cache", "service_count", "rps"]

    from sklearn.linear_model import LinearRegression

    call_count = {"n": 0}
    orig_fit = LinearRegression.fit

    def flaky_lr_fit(self, X, y, *args, **kwargs):
        call_count["n"] += 1
        if call_count["n"] == 2:
            raise RuntimeError("Injected fold 1 LR failure")
        return orig_fit(self, X, y, *args, **kwargs)

    monkeypatch.setattr(LinearRegression, "fit", flaky_lr_fit)

    sums, _, _, _ = run_identical_fold_cv(
        dev_df=df,
        target_rule=t_rule,
        feature_cols=feats,
        candidate_names=["linear_regression", "gradient_boosting"],
        split_scenario=SplitScenario.UNSEEN_ARCHITECTURES,
        cv_folds=3,
        random_state=42,
        fast_mode=True,
    )
    lr = sums["linear_regression"]
    gb = sums["gradient_boosting"]
    assert lr.incomplete_cv is True
    assert lr.n_folds_completed == 2
    assert lr.n_folds_failed == 1
    assert any(f.status == "FAILED" and "Injected" in (f.error_message or "") for f in lr.fold_records)
    assert gb.incomplete_cv is False
    assert gb.n_folds_completed == 3
