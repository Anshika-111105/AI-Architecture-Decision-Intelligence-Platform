from __future__ import annotations

import json
import logging
import os
import tempfile
from pathlib import Path
from typing import Dict, Tuple

import joblib
from sklearn.pipeline import Pipeline

from ml.src.models.optimization.schemas import (
    ExperimentRecord,
    Phase9OptimizationSummary,
)

logger = logging.getLogger("ADIP_Phase9_Artifacts")


def _atomic_write_text(target_path: Path, content: str) -> None:
    target_path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=".tmp_", suffix=target_path.suffix, dir=str(target_path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(content)
        os.replace(tmp_name, target_path)
    except Exception:
        if os.path.exists(tmp_name):
            os.remove(tmp_name)
        raise


def _atomic_save_joblib(target_path: Path, obj: object) -> None:
    target_path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=".tmp_", suffix=".joblib", dir=str(target_path.parent))
    os.close(fd)
    try:
        joblib.dump(obj, tmp_name)
        os.replace(tmp_name, target_path)
    except Exception:
        if os.path.exists(tmp_name):
            os.remove(tmp_name)
        raise


class OptimizationArtifactManager:
    """
    Manages versioned, atomic Phase 9 optimization artifacts under `ml/artifacts/optimization/`:
      <root>/<target>/
        baseline/
        optimized/
        experiments/
        comparison.json
        report.md
    Never overwrites existing baseline artifacts or previously accepted optimized models.
    """

    def __init__(self, artifact_root: str = "ml/artifacts/optimization"):
        self.root = Path(artifact_root)

    def save_target_experiment(
        self,
        record: ExperimentRecord,
        baseline_pipe: Pipeline | None,
        optimized_pipe: Pipeline | None,
    ) -> Dict[str, str]:
        tgt_dir = self.root / record.target_name
        base_dir = tgt_dir / "baseline"
        opt_dir = tgt_dir / "optimized"
        exp_dir = tgt_dir / "experiments"

        paths: Dict[str, str] = {}

        # Preserve original baseline artifact if not already snapshotted
        if baseline_pipe is not None:
            base_model_path = base_dir / f"{record.baseline_model_id}.joblib"
            if not base_model_path.exists():
                _atomic_save_joblib(base_model_path, baseline_pipe)
                # Verify readable
                _ = joblib.load(base_model_path)
            paths["baseline_model"] = str(base_model_path)

        # Save versioned optimized model (never overwrites prior experiment artifacts)
        if optimized_pipe is not None:
            opt_model_path = opt_dir / f"{record.experiment_id}_model.joblib"
            if opt_model_path.exists():
                raise FileExistsError(f"Refusing to overwrite existing optimized artifact: {opt_model_path}")
            _atomic_save_joblib(opt_model_path, optimized_pipe)
            loaded_opt = joblib.load(opt_model_path)
            if not hasattr(loaded_opt, "predict"):
                raise ValueError(f"Saved model artifact {opt_model_path} failed validation check.")
            paths["optimized_model"] = str(opt_model_path)

        # Update record artifact_paths before writing JSON
        record_to_save = record.model_copy(update={"artifact_paths": {**record.artifact_paths, **paths}})

        exp_path = exp_dir / f"{record.experiment_id}.json"
        _atomic_write_text(exp_path, record_to_save.model_dump_json(indent=2))
        _ = ExperimentRecord.model_validate_json(exp_path.read_text(encoding="utf-8"))
        paths["experiment_record"] = str(exp_path)

        if record_to_save.comparison is not None:
            comp_path = tgt_dir / "comparison.json"
            _atomic_write_text(comp_path, record_to_save.comparison.model_dump_json(indent=2))
            paths["comparison_json"] = str(comp_path)

        md_path = tgt_dir / "report.md"
        _atomic_write_text(md_path, self.render_target_markdown(record_to_save))
        paths["report_md"] = str(md_path)

        return paths

    def save_overall_summary(self, summary: Phase9OptimizationSummary) -> Tuple[Path, Path]:
        self.root.mkdir(parents=True, exist_ok=True)
        json_p = self.root / "overall_summary.json"
        md_p = self.root / "overall_report.md"
        _atomic_write_text(json_p, summary.model_dump_json(indent=2))
        _atomic_write_text(md_p, self.render_overall_markdown(summary))
        return json_p, md_p

    @staticmethod
    def render_target_markdown(rec: ExperimentRecord) -> str:
        p = rec.source_provenance
        comp = rec.comparison
        lines = [
            f"# Phase 9 Optimization Report — Target: `{rec.target_name}`",
            "",
            f"- **Experiment ID:** `{rec.experiment_id}`",
            f"- **Target:** `{rec.target_name}`" + (f" (`{comp.target_col}`, Unit: `{comp.unit}`)" if comp else ""),
            f"- **Dataset Version:** `{rec.dataset_version}` | **Fingerprint:** `{rec.dataset_fingerprint[:16]}...`",
            f"- **Split Scenario:** `{rec.split_scenario.value}` | **Evaluation Scenario:** `{rec.evaluation_scenario.value}`",
            f"- **Optimization Strategy:** `{rec.optimization_strategy.value}` | **Run Status:** `{rec.run_status.value}`",
            f"- **Acceptance Status:** `{rec.acceptance_status.value}` | **Promoted to Production:** `{rec.promoted_to_production}`",
            f"- **Baseline Model:** `{rec.baseline_model_id}` (`mode={rec.baseline_mode}`) | **Candidate Model:** `{rec.candidate_model_id}`",
            f"- **Seed:** `{rec.random_seed}` | **Search Space Version:** `{rec.search_space_version}`",
            "",
            "## Source Provenance & Disclosures",
            "",
            f"- **Domain Claim Scope:** `{p.domain_claim_scope}`",
            f"- **Real-World Validation Possible:** `{p.real_world_validation_possible}`",
            f"- **Train Sources:** `{p.train_source_composition}` | **Val:** `{p.val_source_composition}` | **Test:** `{p.test_source_composition}`",
            "",
        ]
        for d in p.disclosures:
            lines.append(f"> **Disclosure:** {d}")

        lines.extend(
            [
                "",
                "## Hyperparameter Search & Budget",
                "",
                f"- **Budget:** `{rec.budget.model_dump()}`",
                f"- **Trials:** attempted={rec.total_trials_attempted}, successful={rec.successful_trials}, pruned={rec.pruned_trials}, failed={rec.failed_trials}",
                f"- **Best Hyperparameters:** `{json.dumps(rec.best_params)}`",
                f"- **CV Scores:** `{json.dumps(rec.cv_scores)}`",
                "",
            ]
        )

        if comp is not None:
            b = comp.baseline_test_metrics
            o = comp.optimized_test_metrics
            lines.extend(
                [
                    "## Baseline vs. Optimized Comparison (Untouched Test Set)",
                    "",
                    f"- **Unit:** `{comp.unit}` | **Primary Metric:** `{comp.primary_metric}`",
                    "",
                    "| Metric | Baseline | Optimized | Change / Improvement |",
                    "| :--- | :---: | :---: | :---: |",
                    f"| MAE ({comp.unit}) | {b.mae:.4f} | {o.mae:.4f} | {comp.mae_improvement_pct if comp.mae_improvement_pct is not None else 'N/A'}% |",
                    f"| RMSE ({comp.unit}) | {b.rmse:.4f} | {o.rmse:.4f} | {comp.rmse_improvement_pct if comp.rmse_improvement_pct is not None else 'N/A'}% |",
                    f"| R² | {b.r2 if b.r2 is not None else 'N/A'} | {o.r2 if o.r2 is not None else 'N/A'} | abs={comp.r2_absolute_change}, rel={comp.r2_relative_change_pct}% |",
                    f"| WAPE % | {b.wape_pct if b.wape_pct is not None else 'N/A'} | {o.wape_pct if o.wape_pct is not None else 'N/A'} | {comp.wape_improvement_pct if comp.wape_improvement_pct is not None else 'N/A'}% |",
                    f"| SMAPE % | {b.smape_pct if b.smape_pct is not None else 'N/A'} | {o.smape_pct if o.smape_pct is not None else 'N/A'} | {comp.smape_improvement_pct if comp.smape_improvement_pct is not None else 'N/A'}% |",
                    f"| MAPE % | {b.mape_pct if b.mape_defined else 'omitted'} | {o.mape_pct if o.mape_defined else 'omitted'} | {f'{comp.mape_improvement_pct}%' if comp.mape_improvement_pct is not None else 'omitted'} |",
                    "",
                    "## Validation, Overfitting & Compute Diagnostics",
                    "",
                    f"- **Validation Primary Improvement:** `{comp.val_primary_improvement_pct}%`",
                    f"- **CV vs Test R² Gap:** `{comp.cv_vs_test_r2_gap}`",
                    f"- **Val vs Test Primary Drift (`{comp.primary_metric}`):** signed=`{comp.val_vs_test_primary_drift_pct}%`, symmetric=`{comp.val_vs_test_symmetric_drift_pct}%`, degradation=`{comp.test_error_degradation_pct}%`, favorable_improvement=`{comp.test_error_improvement_pct}%`, warning=`{comp.validation_test_variance_warning}`",
                    f"- **Legacy Val vs Test RMSE Drift:** `{comp.val_vs_test_rmse_drift_pct}%`",
                    f"- **Search Time:** `{comp.search_time_sec}s` | **Optimized Train Time:** `{comp.optimized_training_time_sec}s`",
                    f"- **Inference Latency:** baseline={comp.baseline_inference_ms_per_sample} ms/sample vs optimized={comp.optimized_inference_ms_per_sample} ms/sample",
                    f"- **Artifact Size:** baseline={comp.baseline_model_size_bytes} B vs optimized={comp.optimized_model_size_bytes} B",
                    "",
                ]
            )

        lines.extend(["## Acceptance Decision & Reasons", ""])
        for r in rec.acceptance_reasons:
            lines.append(f"- {r}")

        lines.extend(["", "## Reproducibility & Limitations", ""])
        for note in rec.reproducibility_notes:
            lines.append(f"- {note}")
        lines.append("")
        return "\n".join(lines)

    @staticmethod
    def render_overall_markdown(summary: Phase9OptimizationSummary) -> str:
        p = summary.provenance_summary
        lines = [
            f"# ADIP Phase 9 — Multi-Target Hyperparameter Optimization Summary (`{summary.summary_id}`)",
            "",
            f"- **Strategy:** `{summary.optimization_strategy.value}`",
            f"- **Evaluation Scenario:** `{summary.evaluation_scenario.value}` | **Split Scenario:** `{summary.split_scenario.value}`",
            f"- **Dataset Version:** `{summary.dataset_version}` | **Fingerprint:** `{summary.dataset_fingerprint[:16]}...`",
            f"- **Claim Scope:** `{p.domain_claim_scope}` | **Real-World Validation Possible:** `{p.real_world_validation_possible}`",
            f"- **Pipeline Status:** `{summary.pipeline_status}`",
            "",
        ]
        for d in p.disclosures:
            lines.append(f"> **Disclosure:** {d}")

        lines.extend(
            [
                "",
                "## Per-Target Independent Results (No Cross-Target Error Aggregation)",
                "",
                "| Target | Unit | Baseline RMSE | Optimized RMSE | RMSE Impr % | Baseline MAE | Optimized MAE | MAE Impr % | Optimized R² | Status |",
                "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
            ]
        )
        for tgt, rec in summary.target_experiments.items():
            c = rec.comparison
            if c is None:
                lines.append(f"| `{tgt}` | — | — | — | — | — | — | — | — | `{rec.acceptance_status.value}` |")
            else:
                bm, om = c.baseline_test_metrics, c.optimized_test_metrics
                r2_s = f"{om.r2:.4f}" if om.r2 is not None else "N/A"
                rmse_i = f"{c.rmse_improvement_pct:.2f}%" if c.rmse_improvement_pct is not None else "N/A"
                mae_i = f"{c.mae_improvement_pct:.2f}%" if c.mae_improvement_pct is not None else "N/A"
                lines.append(
                    f"| `{tgt}` | `{c.unit}` | {bm.rmse:.4f} | {om.rmse:.4f} | {rmse_i} | "
                    f"{bm.mae:.4f} | {om.mae:.4f} | {mae_i} | {r2_s} | `{rec.acceptance_status.value}` |"
                )

        lines.extend(["", "## Summary Counts", ""])
        lines.append(f"- **Accepted:** `{summary.accepted_targets}`")
        lines.append(f"- **Conditionally Accepted:** `{summary.conditionally_accepted_targets}`")
        lines.append(f"- **Rejected:** `{summary.rejected_targets}`")
        lines.append(f"- **Insufficient Data:** `{summary.insufficient_data_targets}`")
        lines.append(f"- **Failed:** `{summary.failed_targets}`")
        if summary.limitations:
            lines.extend(["", "## Limitations", ""])
            for lim in summary.limitations:
                lines.append(f"- {lim}")
        lines.append("")
        return "\n".join(lines)
