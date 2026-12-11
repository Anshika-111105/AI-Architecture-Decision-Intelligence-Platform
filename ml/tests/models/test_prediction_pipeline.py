import pytest
import numpy as np
import pandas as pd

from ml.src.features.feature_registry import ALL_FEATURE_COLUMNS
from ml.src.models import (
    PHASE8_TARGETS,
    TARGET_COLUMN_MAP,
    assert_no_target_leakage,
    build_feature_preprocessor,
    generate_benchmark_dataset,
    prepare_grouped_splits,
    train_all_targets,
    evaluate_all_targets,
    save_trained_models,
    ArchitecturePredictor,
)
from ml.src.requirements.schemas import NormalizedRequirement


@pytest.fixture(scope="module")
def phase8_splits():
    df = generate_benchmark_dataset(n_rows=300, seed=42)
    train_df, val_df, test_df = prepare_grouped_splits(df, random_state=42)
    return train_df, val_df, test_df


class TestPreprocessingAndLeakage:
    """Verifies dataset integrity, target definitions, and zero target leakage."""

    def test_derived_targets_present_and_bounded(self, phase8_splits):
        train_df, _, _ = phase8_splits
        assert "scalability_score" in train_df.columns
        assert "reliability_score" in train_df.columns
        assert (train_df["scalability_score"] >= 0.0).all()
        assert ((train_df["reliability_score"] >= 0.0) & (train_df["reliability_score"] <= 100.0)).all()
        assert set(train_df["data_origin"].unique()) == {"real", "simulated"}

    def test_grouped_split_zero_architecture_overlap(self, phase8_splits):
        train_df, val_df, test_df = phase8_splits
        tr_archs = set(train_df["architecture_id"].unique())
        va_archs = set(val_df["architecture_id"].unique())
        te_archs = set(test_df["architecture_id"].unique())

        assert len(tr_archs & va_archs) == 0
        assert len(tr_archs & te_archs) == 0
        assert len(va_archs & te_archs) == 0

    def test_target_leakage_guard_blocks_measured_outcomes(self):
        assert_no_target_leakage(ALL_FEATURE_COLUMNS)
        with pytest.raises(ValueError, match="Target leakage detected"):
            assert_no_target_leakage(ALL_FEATURE_COLUMNS + ["cpu"])
        with pytest.raises(ValueError, match="Target leakage detected"):
            assert_no_target_leakage(ALL_FEATURE_COLUMNS + ["p99"])

    def test_preprocessor_handles_unseen_category(self, phase8_splits):
        train_df, _, test_df = phase8_splits
        prep = build_feature_preprocessor()
        prep.fit(train_df[ALL_FEATURE_COLUMNS])

        novel = test_df[ALL_FEATURE_COLUMNS].iloc[[0]].copy()
        novel["database"] = "brand_new_quantum_db"
        transformed = prep.transform(novel)
        assert transformed.shape == (1, len(ALL_FEATURE_COLUMNS))
        assert not np.isnan(transformed).any()


class TestTrainingEvaluationAndPrediction:
    """Verifies 4 models x 7 targets training, real-vs-simulated eval, and inference."""

    def test_end_to_end_train_eval_save_predict(self, tmp_path, phase8_splits):
        train_df, _, test_df = phase8_splits

        mlflow_uri = f"file:///{tmp_path.as_posix()}/mlruns"
        models_by_target, cv_df = train_all_targets(
            train_df=train_df,
            targets=PHASE8_TARGETS,
            cv_folds=3,
            random_state=42,
            fast_mode=True,
            log_mlflow=True,
            mlflow_tracking_uri=mlflow_uri,
        )

        # 5 entries per target (naive_mean + 4 required models) x 7 targets = 35 rows
        assert len(cv_df) == 5 * len(PHASE8_TARGETS)
        assert set(models_by_target.keys()) == set(PHASE8_TARGETS)

        eval_df, champions = evaluate_all_targets(models_by_target, test_df)
        assert len(eval_df) == 5 * len(PHASE8_TARGETS)
        assert set(champions.keys()) == set(PHASE8_TARGETS)

        # Real vs Simulated metrics populated separately
        assert eval_df["real_rmse"].notna().all()
        assert eval_df["sim_rmse"].notna().all()
        assert eval_df["test_mape"].notna().all()

        # Champion beats naive baseline on latency & cost
        for tgt in ["latency", "cost", "cpu"]:
            sub = eval_df[eval_df["target"] == tgt]
            naive_rmse = float(sub[sub["model"] == "naive_mean"]["test_rmse"].iloc[0])
            champ_rmse = float(sub[sub["model"] == champions[tgt]]["test_rmse"].iloc[0])
            assert champ_rmse < naive_rmse

        # Save & reload predictor
        save_trained_models(models_by_target, champions, artifact_dir=str(tmp_path / "models"))
        predictor = ArchitecturePredictor.from_artifacts(str(tmp_path / "models"))

        arch = {
            "architecture_id": "arch_pred_01",
            "architecture_pattern": "microservices",
            "components": [
                {"id": "gw", "type": "api_gateway"},
                {"id": "app", "type": "service", "replicas": 3, "cpu_limit": 2.0, "memory_limit": 4.0},
                {"id": "rd", "type": "cache", "technology": "redis"},
                {"id": "db", "type": "database", "technology": "postgres"},
            ],
            "dependencies": [
                {"from": "gw", "to": "app"},
                {"from": "app", "to": "rd"},
                {"from": "app", "to": "db"},
            ],
        }
        req = NormalizedRequirement(domain="ecommerce", users=500_000, rps=800.0, peak_rps=1600.0, read_write_ratio=0.85)
        out = predictor.predict_architecture(arch, req)

        preds = out["predictions"]
        assert set(preds.keys()) == set(PHASE8_TARGETS)
        assert preds["latency"] >= 1.0
        assert preds["throughput"] >= 0.1
        assert preds["cost"] >= 0.0
        assert 0.0 <= preds["cpu"] <= 100.0
        assert 0.0 <= preds["memory"] <= 100.0
        assert 0.0 <= preds["reliability"] <= 100.0
        assert preds["scalability"] >= 0.0
