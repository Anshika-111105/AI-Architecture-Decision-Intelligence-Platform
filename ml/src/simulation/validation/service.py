from __future__ import annotations

import asyncio
import logging
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

from pydantic import BaseModel, Field

from ml.src.architecture.schemas import ArchitectureGraph
from ml.src.requirements.schemas import NormalizedRequirement
from ml.src.simulation.architecture_simulator import ArchitectureSimulator
from ml.src.simulation.schemas import SimulationResult, SimulationRunConfig
from ml.src.simulation.validation.assumptions import AssumptionsRegistry
from ml.src.simulation.validation.data_quality import SimulationDataQualityValidator
from ml.src.simulation.validation.deviation import SimulationDeviationAnalyzer
from ml.src.simulation.validation.reports import ValidationReportStore, summarize_validation_bundle
from ml.src.simulation.validation.reproducibility import ReproducibilityManager
from ml.src.simulation.validation.schemas import (
    AssumptionsRegister,
    DeviationComparisonReport,
    DeviationToleranceConfig,
    ReproducibilityComparisonReport,
    ReproducibilityMetadata,
    SeedStrategy,
    SensitivityAnalysisReport,
    SimulationQualityReport,
)
from ml.src.simulation.validation.sensitivity import OATSensitivityAnalyzer

logger = logging.getLogger("ADIP_SimulationValidationService")


class ValidatedSimulationResponse(BaseModel):
    """
    API-friendly integration contract pairing Anshika's primary SimulationResult
    with clearly separated validation metadata (quality + reproducibility lineage).
    """
    simulation_result: SimulationResult
    is_validation_metadata: bool = True
    quality_report: SimulationQualityReport
    reproducibility: ReproducibilityMetadata
    validation_summary: Dict[str, Any] = Field(default_factory=dict)


class SimulationValidationService:
    """
    High-level facade integrating:
      - Assumptions Register
      - Reproducibility & Seed Management
      - OAT Parameter Sensitivity Analysis
      - Simulation-to-Real Deviation Analysis
      - Phase 4 Simulation Data-Quality & Leakage Checks

    Designed to be imported by Anshika's simulation pipeline and Akriti's FastAPI
    routes (including non-blocking async execution via asyncio.to_thread).
    """

    def __init__(
        self,
        simulator: Optional[ArchitectureSimulator] = None,
        assumptions_registry: Optional[AssumptionsRegistry] = None,
        tolerance_config: Optional[DeviationToleranceConfig] = None,
        validation_output_dir: str = "ml/data/validation",
        max_sensitivity_runs: int = 60,
    ):
        self.simulator = simulator or ArchitectureSimulator()
        self.assumptions = assumptions_registry or AssumptionsRegistry()
        self.reproducibility = ReproducibilityManager(simulator=self.simulator)
        self.sensitivity = OATSensitivityAnalyzer(
            simulator=self.simulator,
            max_total_runs=max_sensitivity_runs,
        )
        self.deviation = SimulationDeviationAnalyzer(tolerance_config=tolerance_config)
        self.quality = SimulationDataQualityValidator()
        self.store = ValidationReportStore(base_dir=validation_output_dir)

    def get_assumptions_register(self) -> AssumptionsRegister:
        """Returns the current structured simulation assumptions register."""
        return self.assumptions.register

    def validate_result(
        self,
        result: SimulationResult,
        storage_path: Optional[str] = None,
        persist: bool = False,
    ) -> SimulationQualityReport:
        """Runs Phase 4-compliant quality checks on an existing SimulationResult."""
        report = self.quality.validate_simulation_result(result, storage_path=storage_path)
        if persist:
            self.store.save_quality(report)
        return report

    def run_validated_simulation(
        self,
        architecture: Union[ArchitectureGraph, Dict[str, Any]],
        requirements: Optional[Union[NormalizedRequirement, Dict[str, Any]]] = None,
        config: Optional[SimulationRunConfig] = None,
        seed_strategy: SeedStrategy = SeedStrategy.SEQUENTIAL_OFFSET,
        persist: bool = False,
        simulation_output_dir: str = "ml/data/simulation",
    ) -> ValidatedSimulationResponse:
        """
        Executes a reproducible simulation run, attaches reproducibility metadata,
        and validates the output against Phase 4 quality rules.
        """
        result, repro_meta = self.reproducibility.run_with_metadata(
            architecture=architecture,
            requirements=requirements,
            config=config,
            seed_strategy=seed_strategy,
        )
        quality_report = self.quality.validate_simulation_result(result)

        if persist:
            self.simulator.save_simulation_output(result, output_dir=simulation_output_dir)
            self.store.save_reproducibility(repro_meta)
            self.store.save_quality(quality_report)

        summary = summarize_validation_bundle(quality=quality_report, reproducibility=repro_meta)
        return ValidatedSimulationResponse(
            simulation_result=result,
            quality_report=quality_report,
            reproducibility=repro_meta,
            validation_summary=summary,
        )

    async def run_validated_simulation_async(
        self,
        architecture: Union[ArchitectureGraph, Dict[str, Any]],
        requirements: Optional[Union[NormalizedRequirement, Dict[str, Any]]] = None,
        config: Optional[SimulationRunConfig] = None,
        seed_strategy: SeedStrategy = SeedStrategy.SEQUENTIAL_OFFSET,
        persist: bool = False,
        simulation_output_dir: str = "ml/data/simulation",
    ) -> ValidatedSimulationResponse:
        """Non-blocking wrapper suitable for FastAPI async routes or BackgroundTasks."""
        return await asyncio.to_thread(
            self.run_validated_simulation,
            architecture,
            requirements,
            config,
            seed_strategy,
            persist,
            simulation_output_dir,
        )

    def run_sensitivity_analysis(
        self,
        architecture: Union[ArchitectureGraph, Dict[str, Any]],
        requirements: Optional[Union[NormalizedRequirement, Dict[str, Any]]],
        parameter_grid: Dict[str, Sequence[float]],
        config: Optional[SimulationRunConfig] = None,
        metrics: Optional[Sequence[str]] = None,
        persist: bool = False,
    ) -> SensitivityAnalysisReport:
        """Runs controlled One-at-a-Time sensitivity analysis."""
        report = self.sensitivity.analyze(
            architecture=architecture,
            requirements=requirements,
            parameter_grid=parameter_grid,
            config=config,
            metrics=metrics,
        )
        if persist:
            self.store.save_sensitivity(report)
        return report

    async def run_sensitivity_analysis_async(
        self,
        architecture: Union[ArchitectureGraph, Dict[str, Any]],
        requirements: Optional[Union[NormalizedRequirement, Dict[str, Any]]],
        parameter_grid: Dict[str, Sequence[float]],
        config: Optional[SimulationRunConfig] = None,
        metrics: Optional[Sequence[str]] = None,
        persist: bool = False,
    ) -> SensitivityAnalysisReport:
        """Non-blocking async wrapper so long-running sensitivity sweeps do not block API workers."""
        return await asyncio.to_thread(
            self.run_sensitivity_analysis,
            architecture,
            requirements,
            parameter_grid,
            config,
            metrics,
            persist,
        )

    def compare_with_experiment(
        self,
        simulation_record: Union[SimulationResult, Dict[str, Any]],
        experiment_record: Dict[str, Any],
        architecture_metadata: Optional[Dict[str, Any]] = None,
        workload_metadata: Optional[Dict[str, Any]] = None,
        persist: bool = False,
    ) -> DeviationComparisonReport:
        """Evaluates simulation-to-real deviation without modifying simulator parameters."""
        report = self.deviation.compare_observation(
            simulation_record=simulation_record,
            experiment_record=experiment_record,
            architecture_metadata=architecture_metadata,
            workload_metadata=workload_metadata,
        )
        if persist:
            self.store.save_deviation(report)
        return report

    def verify_reproducibility(
        self,
        architecture: Union[ArchitectureGraph, Dict[str, Any]],
        requirements: Optional[Union[NormalizedRequirement, Dict[str, Any]]] = None,
        config: Optional[SimulationRunConfig] = None,
        tolerance: float = 1e-9,
    ) -> ReproducibilityComparisonReport:
        """Verifies identical inputs and seed produce identical outputs."""
        return self.reproducibility.verify_determinism(
            architecture=architecture,
            requirements=requirements,
            config=config,
            tolerance=tolerance,
        )
