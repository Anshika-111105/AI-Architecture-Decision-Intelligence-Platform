import json
import pytest
import mlflow
import mlflow.sklearn
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import Pipeline

from ml.src.features.feature_registry import ALL_FEATURE_COLUMNS
from ml.src.models import (
    FEATURE_SCHEMA_VERSION,
    generate_benchmark_dataset,
    prepare_grouped_splits,
    train_target_models,
    save_trained_models,
    get_feature_pipeline_spec,
    validate_model_artifact,
)


@pytest.fixture(scope="module")
def sample_splits():
    df = generate_benchmark_dataset(n_rows=300, seed=42)
    return prepare_grouped_splits(df, random_state=42)


def test_feature_pipeline_spec_versioned():
    spec = get_feature_pipeline_spec()
    assert spec["feature_schema_version"] == FEATURE_SCHEMA_VERSION
    assert spec["feature_count"] == len(ALL_FEATURE_COLUMNS)
    assert spec["all_feature_columns"] == ALL_FEATURE_COLUMNS
    assert "database" in spec["categorical_features"]
    assert "scalability_score" in spec["target_definitions"]


def test_mlflow_logs_unified_pipeline_and_feature_schema(tmp_path, sample_splits):
    train_df, _, test_df = sample_splits
    tracking_uri = f"sqlite:///{tmp_path.as_posix()}/mlflow.db"

    pipes, cv_df = train_target_models(
        train_df=train_df,
        target_name="latency",
        models_to_train=["xgboost"],
        cv_folds=2,
        random_state=42,
        fast_mode=True,
        log_mlflow=True,
        mlflow_tracking_uri=tracking_uri,
    )

    run_id = cv_df.iloc[0]["mlflow_run_id"]
    assert run_id is not None

    mlflow.set_tracking_uri(tracking_uri)
    client = mlflow.tracking.MlflowClient()
    run = client.get_run(run_id)

    # Verify params & metrics logged
    assert run.data.params["target"] == "latency"
    assert run.data.params["feature_schema_version"] == FEATURE_SCHEMA_VERSION
    assert run.data.params["dataset_version"] != "unversioned"
    assert "cv_rmse" in run.data.metrics

    # Verify feature_schema.json artifact logged & unified model reloads from MLflow
    artifacts = {a.path for a in client.list_artifacts(run_id)}
    assert "feature_schema.json" in artifacts

    # Reload model directly from MLflow and predict on raw unscaled DataFrame
    loaded_pipe = mlflow.sklearn.load_model(f"runs:/{run_id}/model")
    preds = loaded_pipe.predict(test_df[ALL_FEATURE_COLUMNS].iloc[:3])
    assert len(preds) == 3

    # Verify saved manifest includes schema & dataset version
    manifest_path = save_trained_models(
        {"latency": pipes},
        {"latency": "xgboost"},
        artifact_dir=str(tmp_path / "artifacts"),
        dataset_version=run.data.params["dataset_version"],
    )
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert manifest["feature_schema_version"] == FEATURE_SCHEMA_VERSION
    assert manifest["dataset_version"] == run.data.params["dataset_version"]


def test_validate_model_artifact_gate(sample_splits):
    train_df, _, test_df = sample_splits
    pipes, _ = train_target_models(
        train_df=train_df,
        target_name="cost",
        models_to_train=["xgboost"],
        cv_folds=2,
        fast_mode=True,
        log_mlflow=False,
    )

    report = validate_model_artifact(pipes["xgboost"], "cost", test_df)
    assert report["passed"] is True
    assert report["errors"] == []

    # Reject bare regressor without preprocessor
    bare_pipe = Pipeline([("regressor", LinearRegression())])
    bad_report = validate_model_artifact(bare_pipe, "cost", test_df)
    assert bad_report["passed"] is False
    assert any("preprocessor" in e for e in bad_report["errors"])
