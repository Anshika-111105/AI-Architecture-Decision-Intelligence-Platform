from __future__ import annotations

import logging
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import pandas as pd
from pydantic import BaseModel, Field
from sklearn.pipeline import Pipeline

from ml.src.models.preprocessing import PHASE8_TARGETS, compute_derived_targets
from ml.src.models.provenance import (
    DiskDataAvailabilityReport,
    EvaluationScenario,
    ProvenanceSummary,
    inspect_disk_data_availability,
    prepare_source_aware_splits,
)
from ml.src.models.splitting import LeakageSafeSplitter, SplitScenario, SplitValidationReport
from ml.src.models.target_evaluator import (
    IndependentTargetEvaluationReport,
    IndependentTargetEvaluator,
    TargetAcceptanceRule,
    TargetAcceptanceStatus,
)

logger = logging.getLogger("ADIP_Phase8_Pipeline")


class Phase8EvaluationReport(BaseModel):
    """
    Complete Phase 8 Evaluation Report combining:
      - Disk/source provenance audit & real-world validation disclosure
      - Split validation report (counts, overlaps, leakage status)
      - Independent per-target evaluation reports (no cross-target error aggregation)
    """
    report_id: str
    generated_at: str = Field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    evaluation_scenario: EvaluationScenario
    split_scenario: SplitScenario
    disk_availability: Optional[DiskDataAvailabilityReport] = None
    provenance_summary: ProvenanceSummary
    split_validation: Optional[SplitValidationReport] = None
    target_reports: Dict[str, IndependentTargetEvaluationReport] = Field(default_factory=dict)
    unsupported_targets: List[str] = Field(default_factory=list)
    accepted_targets: List[str] = Field(default_factory=list)
    conditionally_accepted_targets: List[str] = Field(default_factory=list)
    rejected_targets: List[str] = Field(default_factory=list)
    insufficient_data_targets: List[str] = Field(default_factory=list)
    pipeline_status: str  # "COMPLETED" | "INSUFFICIENT_REAL_DATA" | "INFEASIBLE"


class Phase8EvaluationPipeline:
    """
    End-to-end Phase 8 evaluation orchestrator enforcing:
      1. Group-based / temporal leakage-safe splitting
      2. Strict simulation vs real controlled-experiment provenance separation
      3. Independent per-target training, CV, residual diagnostics, and acceptance gating
    """

    def __init__(
        self,
        splitter: Optional[LeakageSafeSplitter] = None,
        target_rules: Optional[Dict[str, TargetAcceptanceRule]] = None,
        random_state: int = 42,
        fast_mode: bool = False,
    ):
        self.random_state = random_state
        self.splitter = splitter or LeakageSafeSplitter(random_seed=random_state)
        self.evaluator = IndependentTargetEvaluator(
            target_rules=target_rules,
            random_state=random_state,
            fast_mode=fast_mode,
        )

    def run(
        self,
        df: pd.DataFrame,
        evaluation_scenario: EvaluationScenario = EvaluationScenario.SIMULATION_ONLY,
        split_scenario: SplitScenario = SplitScenario.UNSEEN_ARCHITECTURES,
        targets: Optional[Sequence[str]] = None,
        models_to_train: Optional[List[str]] = None,
        feature_cols: Optional[List[str]] = None,
        cv_folds: int = 3,
        min_real_holdout_samples: int = 3,
        inspect_disk: bool = True,
        artifact_dir: Optional[str] = None,
    ) -> Tuple[Phase8EvaluationReport, Dict[str, Pipeline]]:
        """
        Executes the full leakage-safe Phase 8 evaluation pipeline.
        Never fabricates real experiments or missing target labels.
        """
        disk_report = inspect_disk_data_availability() if inspect_disk else None

        # Compute derived targets only if their prerequisite observed columns exist
        work_df = df.copy()
        if {"throughput", "p99"}.issubset(work_df.columns) and "scalability_score" not in work_df.columns:
            work_df = compute_derived_targets(work_df)
        elif "error_rate" in work_df.columns and "reliability_score" not in work_df.columns:
            work_df = compute_derived_targets(work_df)

        train_df, val_df, test_df, split_rep, prov_summary = prepare_source_aware_splits(
            df=work_df,
            evaluation_scenario=evaluation_scenario,
            split_scenario=split_scenario,
            splitter=self.splitter,
            min_real_holdout_samples=min_real_holdout_samples,
        )

        target_list = list(targets) if targets is not None else list(PHASE8_TARGETS)

        if not prov_summary.feasible or train_df is None or test_df is None:
            status = (
                "INSUFFICIENT_REAL_DATA"
                if evaluation_scenario == EvaluationScenario.REAL_EXPERIMENT_HOLDOUT
                else "INFEASIBLE"
            )
            rep = Phase8EvaluationReport(
                report_id=f"p8eval_{uuid.uuid4().hex[:8]}",
                evaluation_scenario=evaluation_scenario,
                split_scenario=split_scenario,
                disk_availability=disk_report,
                provenance_summary=prov_summary,
                split_validation=split_rep,
                target_reports={},
                unsupported_targets=[],
                insufficient_data_targets=target_list,
                pipeline_status=status,
            )
            return rep, {}

        target_reports: Dict[str, IndependentTargetEvaluationReport] = {}
        champion_pipelines: Dict[str, Pipeline] = {}
        unsupported: List[str] = []
        accepted: List[str] = []
        cond_accepted: List[str] = []
        rejected: List[str] = []
        insuff: List[str] = []

        for tgt in target_list:
            if tgt not in self.evaluator.target_rules:
                unsupported.append(tgt)
                continue

            tgt_report, champ_pipe, _ = self.evaluator.evaluate_single_target(
                train_df=train_df,
                test_df=test_df,
                target_name=tgt,
                split_scenario=split_scenario,
                cv_folds=cv_folds,
                models_to_train=models_to_train,
                feature_cols=feature_cols,
                evaluation_domain=prov_summary.domain_claim_scope,
                real_world_validated=prov_summary.real_world_validation_possible,
            )
            target_reports[tgt] = tgt_report
            if champ_pipe is not None:
                champion_pipelines[tgt] = champ_pipe

            if not tgt_report.supported:
                unsupported.append(tgt)
            if tgt_report.acceptance_status == TargetAcceptanceStatus.ACCEPTED:
                accepted.append(tgt)
            elif tgt_report.acceptance_status == TargetAcceptanceStatus.CONDITIONALLY_ACCEPTED:
                cond_accepted.append(tgt)
            elif tgt_report.acceptance_status == TargetAcceptanceStatus.REJECTED:
                rejected.append(tgt)
            else:
                insuff.append(tgt)

            if artifact_dir:
                self.evaluator.save_target_artifacts(
                    target_name=tgt,
                    report=tgt_report,
                    champion_pipeline=champ_pipe,
                    output_dir=artifact_dir,
                )

        report = Phase8EvaluationReport(
            report_id=f"p8eval_{uuid.uuid4().hex[:8]}",
            evaluation_scenario=evaluation_scenario,
            split_scenario=split_scenario,
            disk_availability=disk_report,
            provenance_summary=prov_summary,
            split_validation=split_rep,
            target_reports=target_reports,
            unsupported_targets=unsupported,
            accepted_targets=accepted,
            conditionally_accepted_targets=cond_accepted,
            rejected_targets=rejected,
            insufficient_data_targets=insuff,
            pipeline_status="COMPLETED",
        )
        return report, champion_pipelines

    @staticmethod
    def render_markdown(report: Phase8EvaluationReport) -> str:
        p = report.provenance_summary
        lines = [
            f"# ADIP Phase 8 — Independent Target & Provenance Evaluation Report (`{report.report_id}`)",
            "",
            f"- **Pipeline Status:** `{report.pipeline_status}`",
            f"- **Evaluation Scenario:** `{report.evaluation_scenario.value}`",
            f"- **Split Scenario:** `{report.split_scenario.value}`",
            f"- **Claim Scope:** `{p.domain_claim_scope}`",
            f"- **Real-World Validation Possible:** `{p.real_world_validation_possible}`",
            f"- **Real Experiment Records:** `{p.real_experiment_record_count}` | **Simulation Records:** `{p.simulation_record_count}`",
            f"- **Generated At:** `{report.generated_at}`",
            "",
            "## Source Composition & Disclosures",
            "",
            f"- **Train Sources:** `{p.train_source_composition}`",
            f"- **Validation Sources:** `{p.val_source_composition}`",
            f"- **Test Sources:** `{p.test_source_composition}`",
            "",
        ]
        for d in p.disclosures:
            lines.append(f"> **Disclosure:** {d}")
        lines.append("")

        if report.split_validation is not None:
            sv = report.split_validation
            lines.extend(
                [
                    "## Split Validation Audit",
                    "",
                    f"- **Leakage Status:** `{sv.leakage_status}`",
                    f"- **Grouping Strategy:** `{sv.grouping_strategy}` (`{sv.group_key_column}`, seed={sv.random_seed})",
                    f"- **Record Counts:** `{sv.record_counts}`",
                    f"- **Group Counts:** `{sv.group_counts}`",
                    f"- **Overlaps (train_val / train_test / val_test):** "
                    f"arch=`{sv.architecture_overlap.model_dump()}`, "
                    f"cfg_hash=`{sv.config_hash_overlap.model_dump()}`, "
                    f"workload=`{sv.workload_overlap.model_dump()}`, "
                    f"sim_run=`{sv.simulation_run_overlap.model_dump()}`, "
                    f"exp=`{sv.experiment_overlap.model_dump()}`, "
                    f"temporal_overlap=`{sv.temporal_overlap}`",
                    "",
                ]
            )

        lines.extend(["## Independent Per-Target Model Comparisons", ""])
        for tgt_name, tr in report.target_reports.items():
            lines.extend(
                [
                    f"### Target: `{tgt_name}` (`{tr.target_col}`, Unit: `{tr.unit}`)",
                    f"- **Acceptance Status:** `{tr.acceptance_status.value}` | **Selected Model:** `{tr.selected_model}`",
                    f"- **Rows:** train={tr.train_valid_rows} (dropped={tr.train_dropped_rows}), test={tr.test_valid_rows} (dropped={tr.test_dropped_rows})",
                    f"- **CV Strategy:** `{tr.cv_strategy}`",
                    f"- **Reasons:** {'; '.join(tr.acceptance_reasons)}",
                    "",
                ]
            )
            if tr.model_comparisons:
                lines.extend(
                    [
                        "| Model | CV RMSE | CV R² | Test MAE | Test RMSE | Test R² | Test WAPE % | Test SMAPE % | Test MAPE % | Beats Baseline |",
                        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
                    ]
                )
                for mc in tr.model_comparisons:
                    tm = mc.test_metrics
                    r2_s = f"{tm.r2:.4f}" if tm.r2 is not None else "N/A"
                    wape_s = f"{tm.wape_pct:.2f}%" if tm.wape_pct is not None else "N/A"
                    smape_s = f"{tm.smape_pct:.2f}%" if tm.smape_pct is not None else "N/A"
                    mape_s = f"{tm.mape_pct:.2f}%" if tm.mape_defined and tm.mape_pct is not None else "omitted"
                    lines.append(
                        f"| `{mc.model_name}` | {mc.cv_rmse:.4f} | {mc.cv_r2:.4f} | "
                        f"{tm.mae:.4f} | {tm.rmse:.4f} | {r2_s} | {wape_s} | {smape_s} | {mape_s} | `{mc.beats_baseline}` |"
                    )
                lines.append("")

        return "\n".join(lines)

    @classmethod
    def save_report(
        cls,
        report: Phase8EvaluationReport,
        output_dir: str = "ml/reports/phase8_evaluation",
    ) -> Tuple[Path, Path]:
        out = Path(output_dir)
        out.mkdir(parents=True, exist_ok=True)
        json_p = out / f"{report.report_id}.json"
        md_p = out / f"{report.report_id}.md"
        json_p.write_text(report.model_dump_json(indent=2), encoding="utf-8")
        md_p.write_text(cls.render_markdown(report), encoding="utf-8")
        return json_p, md_p
