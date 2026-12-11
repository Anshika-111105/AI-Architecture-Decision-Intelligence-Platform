from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

from pydantic import BaseModel

from ml.src.simulation.validation.assumptions import AssumptionsRegistry
from ml.src.simulation.validation.deviation import SimulationDeviationAnalyzer
from ml.src.simulation.validation.reproducibility import ReproducibilityManager
from ml.src.simulation.validation.schemas import (
    AssumptionsRegister,
    DeviationComparisonReport,
    ReproducibilityMetadata,
    SensitivityAnalysisReport,
    SimulationQualityReport,
)
from ml.src.simulation.validation.sensitivity import OATSensitivityAnalyzer

logger = logging.getLogger("ADIP_SimulationValidationReports")


class ValidationReportStore:
    """
    Central persistence helper for Phase 7 validation artifacts under:
      - <base_dir>/assumptions/
      - <base_dir>/sensitivity/
      - <base_dir>/deviation/
      - <base_dir>/reproducibility/
      - <base_dir>/quality/
    """

    def __init__(self, base_dir: str = "ml/data/validation"):
        self.base_dir = Path(base_dir)

    def _subdir(self, name: str) -> Path:
        p = self.base_dir / name
        p.mkdir(parents=True, exist_ok=True)
        return p

    def save_assumptions(self, register: AssumptionsRegister, filename: str = "assumptions_register.json") -> Tuple[Path, Path]:
        reg = AssumptionsRegistry(register)
        return reg.save(output_dir=str(self._subdir("assumptions")), filename=filename)

    def save_reproducibility(self, metadata: ReproducibilityMetadata) -> Path:
        return ReproducibilityManager.save_metadata(metadata, output_dir=str(self._subdir("reproducibility")))

    def save_sensitivity(self, report: SensitivityAnalysisReport) -> Tuple[Path, Path]:
        return OATSensitivityAnalyzer.save_report(report, output_dir=str(self._subdir("sensitivity")))

    def save_deviation(self, report: DeviationComparisonReport) -> Tuple[Path, Path]:
        return SimulationDeviationAnalyzer.save_report(report, output_dir=str(self._subdir("deviation")))

    def save_quality(self, report: SimulationQualityReport) -> Path:
        out = self._subdir("quality")
        path = out / f"{report.report_id}.json"
        path.write_text(report.model_dump_json(indent=2), encoding="utf-8")
        logger.info("Saved simulation quality report to %s", path)
        return path

    @staticmethod
    def save_model_json(model: BaseModel, path: Path) -> Path:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(model.model_dump_json(indent=2), encoding="utf-8")
        return path


def summarize_validation_bundle(
    quality: Optional[SimulationQualityReport] = None,
    reproducibility: Optional[ReproducibilityMetadata] = None,
    sensitivity: Optional[SensitivityAnalysisReport] = None,
    deviation: Optional[DeviationComparisonReport] = None,
) -> Dict[str, Any]:
    """
    Produces a clearly tagged validation-metadata dictionary for API responses
    without altering or mixing into primary simulation performance metrics.
    """
    return {
        "is_validation_metadata": True,
        "quality_passed": quality.passed if quality else None,
        "quality_report_id": quality.report_id if quality else None,
        "reproducibility": {
            "config_hash": reproducibility.config_hash,
            "base_seed": reproducibility.base_seed,
            "seed_strategy": reproducibility.seed_strategy.value,
            "engine_version": reproducibility.engine_version,
            "execution_timestamp": reproducibility.execution_timestamp,
        }
        if reproducibility
        else None,
        "sensitivity_report_id": sensitivity.report_id if sensitivity else None,
        "deviation_validity": deviation.comparison_validity.value if deviation else None,
        "deviation_report_id": deviation.report_id if deviation else None,
    }
