from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path
from typing import Dict

from ml.src.models.evaluation.schemas import (
    Phase10EvaluationReport,
    ReproducibilityRecord,
)


def _atomic_write(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=".tmp_", suffix=path.suffix, dir=str(path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(content)
        os.replace(tmp_name, path)
    except Exception:
        if os.path.exists(tmp_name):
            os.remove(tmp_name)
        raise


def save_phase10_artifacts(
    report: Phase10EvaluationReport,
    artifact_root: str = "ml/artifacts/evaluation",
    report_dir: Optional_Path_Str = None,
) -> Dict[str, str]:
    """
    Persists per-target JSON artifacts under `ml/artifacts/evaluation/<target>/`
    and writes the 4 required Markdown deliverables under `ml/reports/`.
    """
    root = Path(artifact_root)
    saved: Dict[str, str] = {}

    overall_json = root / "phase10_evaluation_report.json"
    _atomic_write(overall_json, report.model_dump_json(indent=2))
    saved["overall_report_json"] = str(overall_json)

    for tgt, matrix in report.comparison_matrices.items():
        tdir = root / tgt
        cv_path = tdir / "cross_validation" / "cv_results.json"
        _atomic_write(
            cv_path,
            json.dumps({m: c.model_dump(mode="json") for m, c in matrix.candidates.items()}, indent=2),
        )

        comp_path = tdir / "comparison" / "comparison_matrix.json"
        _atomic_write(comp_path, matrix.model_dump_json(indent=2))

        dec = report.selection_decisions.get(tgt)
        if dec is not None:
            sel_path = tdir / "selection" / "selection_decision.json"
            _atomic_write(sel_path, dec.model_dump_json(indent=2))

            fin_path = tdir / "final_evaluation" / "final_test_evaluation.json"
            _atomic_write(
                fin_path,
                json.dumps(
                    {
                        "target_name": tgt,
                        "selected_model": dec.selected_model,
                        "final_test_status": dec.final_test_status,
                        "test_integrity_status": report.test_integrity_audit.status.value,
                        "final_test_metrics": dec.final_test_metrics.model_dump(mode="json") if dec.final_test_metrics else None,
                        "final_test_residuals": dec.final_test_residuals.model_dump(mode="json") if dec.final_test_residuals else None,
                        "final_source_test_metrics": {
                            k: v.model_dump(mode="json") for k, v in dec.final_source_test_metrics.items()
                        },
                    },
                    indent=2,
                ),
            )

        if report.reproducibility is not None:
            meta_path = tdir / "metadata" / "reproducibility.json"
            _atomic_write(meta_path, report.reproducibility.model_dump_json(indent=2))

    rep_root = Path(report_dir) if report_dir else Path("ml/reports")
    comp_md = rep_root / "phase10_model_comparison_report.md"
    sel_md = rep_root / "phase10_model_selection_report.md"
    acc_md = rep_root / "phase10_acceptance_criteria.md"
    repro_md = rep_root / "phase10_reproducibility_report.md"

    _atomic_write(comp_md, render_model_comparison_markdown(report))
    _atomic_write(sel_md, render_model_selection_markdown(report))
    _atomic_write(acc_md, render_acceptance_criteria_markdown(report))
    _atomic_write(repro_md, render_reproducibility_markdown(report))

    saved["model_comparison_md"] = str(comp_md)
    saved["model_selection_md"] = str(sel_md)
    saved["acceptance_criteria_md"] = str(acc_md)
    saved["reproducibility_md"] = str(repro_md)
    return saved


Optional_Path_Str = str | None


def render_model_comparison_markdown(report: Phase10EvaluationReport) -> str:
    lines = [
        f"# ADIP Phase 10 — Target-Wise Model Comparison Report (`{report.report_id}`)",
        "",
        f"- **Evaluation Scenario:** `{report.evaluation_scenario.value}` | **Split Scenario:** `{report.split_scenario.value}`",
        f"- **Test Set Integrity Status:** `{report.test_integrity_audit.status.value}`",
        f"- **Claim Scope:** `{report.provenance_summary.domain_claim_scope}` | **Real-World Validation Possible:** `{report.provenance_summary.real_world_validation_possible}`",
        "",
    ]
    for tgt, matrix in report.comparison_matrices.items():
        lines.extend(
            [
                f"## Target: `{tgt}` (`{matrix.target_col}`, Unit: `{matrix.unit}`, Primary: `{matrix.primary_metric}`)",
                "",
                f"- **CV Strategy:** `{matrix.cv_strategy}` (`n_folds={matrix.n_folds}`)",
                f"- **Comparison Incomplete:** `{matrix.comparison_incomplete}`",
                "",
                "| Model | Mean MAE | MAE Std | Mean RMSE | RMSE Std | Mean R² | R² Std | Fit Time (s) | Pred (ms/sample) |",
                "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
            ]
        )
        for m_name, c in matrix.candidates.items():
            mae_m = f"{c.mae_stats.mean:.4f}" if c.mae_stats.mean is not None else "N/A"
            mae_s = f"{c.mae_stats.std:.4f}" if c.mae_stats.std is not None else "N/A"
            rmse_m = f"{c.rmse_stats.mean:.4f}" if c.rmse_stats.mean is not None else "N/A"
            rmse_s = f"{c.rmse_stats.std:.4f}" if c.rmse_stats.std is not None else "N/A"
            r2_m = f"{c.r2_stats.mean:.4f}" if c.r2_stats.mean is not None else "N/A"
            r2_s = f"{c.r2_stats.std:.4f}" if c.r2_stats.std is not None else "N/A"
            lines.append(
                f"| `{m_name}` | {mae_m} | {mae_s} | {rmse_m} | {rmse_s} | {r2_m} | {r2_s} | {c.mean_fit_time_sec:.4f} | {c.mean_predict_ms_per_sample:.4f} |"
            )

        if matrix.missing_candidates:
            lines.append(f"\n- **Missing Candidates (Not Fabricated):** `{matrix.missing_candidates}`")
        if matrix.paired_comparisons:
            lines.extend(["", "### Paired Identical-Fold Comparisons", ""])
            for pc in matrix.paired_comparisons:
                lines.append(
                    f"- **`{pc.candidate_model}` vs `{pc.reference_model}` ({pc.classification.value}):** "
                    f"{pc.summary} | exploratory p={pc.p_value_exploratory} | _{pc.statistical_caveat}_"
                )
        lines.append("")

    return "\n".join(lines)


def render_model_selection_markdown(report: Phase10EvaluationReport) -> str:
    lines = [
        f"# ADIP Phase 10 — Final Model Selection Report (`{report.report_id}`)",
        "",
        f"- **Test Integrity:** `{report.test_integrity_audit.status.value}` (`{report.test_integrity_audit.independent_final_test_status}`)",
        f"- **Pipeline Status:** `{report.pipeline_status}`",
        "",
        "| Target | Selected Model | Next Best | Primary Metric | CV Mean +/- Std | Acceptance Status | Selection Status | Final Test Status |",
        "| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: |",
    ]
    for tgt, dec in report.selection_decisions.items():
        cv_str = (
            f"{dec.primary_cv_mean:.4f} +/- {dec.primary_cv_std:.4f}"
            if dec.primary_cv_mean is not None and dec.primary_cv_std is not None
            else "N/A"
        )
        lines.append(
            f"| `{tgt}` | `{dec.selected_model or 'NO_ACCEPTABLE_MODEL'}` | `{dec.next_best_model or '—'}` | "
            f"`{dec.primary_metric}` ({dec.unit}) | {cv_str} | `{dec.acceptance_status.value}` | "
            f"`{dec.selection_status.value}` | `{dec.final_test_status}` |"
        )

    lines.append("")
    for tgt, dec in report.selection_decisions.items():
        lines.extend(
            [
                f"## Target `{tgt}` Selection Rationale",
                "",
                f"- **Justification:** {dec.selection_justification}",
                f"- **Inference Latency:** `{dec.inference_ms_per_sample} ms/sample` | **Simplicity Rank:** `{dec.simplicity_rank}`",
                f"- **Explainability Readiness:** `{dec.explainability_compatibility}`",
                f"- **Known Limitations:** {'; '.join(dec.known_limitations)}",
                "",
            ]
        )
    return "\n".join(lines)


def render_acceptance_criteria_markdown(report: Phase10EvaluationReport) -> str:
    lines = [
        "# ADIP Phase 10 — Frozen Pre-Test Target Acceptance Criteria",
        "",
        "These target-specific thresholds are locked prior to examining final held-out test metrics.",
        "",
        "| Target | Column | Unit | Primary | Min R² (Strict / Cond) | Val R² Floor | Max CV R² Std | Practical MAE / RMSE | Team Approval |",
        "| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for tgt, rule in report.acceptance_rules.items():
        prac = (
            f"{rule.max_mae_practical} / {rule.max_rmse_practical}"
            if rule.practical_thresholds_team_approved
            else "PENDING_TEAM_APPROVAL"
        )
        lines.append(
            f"| `{tgt}` | `{rule.target_col}` | `{rule.unit}` | `{rule.primary_metric}` | "
            f"{rule.min_r2_cv} / {rule.min_r2_conditional} | {rule.min_val_r2_floor} | "
            f"{rule.max_cv_r2_std} | {prac} | `{rule.practical_thresholds_team_approved}` |"
        )
    lines.append("")
    return "\n".join(lines)


def render_reproducibility_markdown(report: Phase10EvaluationReport) -> str:
    rec: ReproducibilityRecord | None = report.reproducibility
    lines = [
        f"# ADIP Phase 10 — Evaluation Reproducibility & Provenance Report (`{report.report_id}`)",
        "",
    ]
    if rec is None:
        lines.append("Reproducibility metadata unavailable.")
        return "\n".join(lines)
    lines.extend(
        [
            f"- **Evaluation Run ID:** `{rec.evaluation_run_id}`",
            f"- **Executed At (UTC):** `{rec.executed_at}`",
            f"- **Dataset Version:** `{rec.dataset_version}` | **Fingerprint:** `{rec.dataset_fingerprint}`",
            f"- **Feature Schema:** `{rec.feature_schema_version}` | **Encoder:** `{rec.encoder_version}`",
            f"- **Acceptance Policy:** `{rec.acceptance_policy_version}` | **Selection Policy:** `{rec.selection_policy_version}`",
            f"- **Random Seed:** `{rec.random_seed}` | **Folds:** `{rec.fold_identifiers}`",
            f"- **Grouping Config:** `{rec.grouping_config}`",
            f"- **MLflow Integration:** `{rec.mlflow_status}`",
            f"- **Software Versions:** `{rec.software_versions}`",
            "",
            "## Test Set Integrity Audit",
            "",
            f"- **Status:** `{report.test_integrity_audit.status.value}`",
            f"- **Independent Final Test Status:** `{report.test_integrity_audit.independent_final_test_status}`",
        ]
    )
    for fnd in report.test_integrity_audit.findings:
        lines.append(f"- {fnd}")
    lines.extend(["", "## Reproducibility Notes", ""])
    for n in rec.reproducibility_notes:
        lines.append(f"- {n}")
    lines.append("")
    return "\n".join(lines)
