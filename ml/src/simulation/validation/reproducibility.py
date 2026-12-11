from __future__ import annotations

import hashlib
import importlib.metadata
import json
import logging
import platform
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np

from ml.src.architecture.graph_extractor import ArchitectureGraphExtractor
from ml.src.architecture.schemas import ArchitectureGraph
from ml.src.requirements.schemas import NormalizedRequirement
from ml.src.simulation.architecture_simulator import ArchitectureSimulator
from ml.src.simulation.schemas import SimulationResult, SimulationRunConfig
from ml.src.simulation.validation.schemas import (
    ReproducibilityComparisonReport,
    ReproducibilityMetadata,
    SeedStrategy,
)

logger = logging.getLogger("ADIP_SimulationReproducibility")

CONFIG_VERSION = "1.0.0"


def collect_dependency_versions() -> Dict[str, str]:
    """Collects versions of Python and key simulation/scientific libraries."""
    versions: Dict[str, str] = {"python": platform.python_version()}
    for pkg in ("simpy", "numpy", "scipy", "pandas", "pydantic", "networkx"):
        try:
            versions[pkg] = importlib.metadata.version(pkg)
        except importlib.metadata.PackageNotFoundError:
            versions[pkg] = "not_installed"
    return versions


class SeedManager:
    """
    Deterministic random-seed validator and replication seed generator.
    Avoids global RNG mutation by instantiating isolated NumPy Generator objects.
    """

    @staticmethod
    def validate_seed(seed: Any) -> int:
        if seed is None:
            raise ValueError("Missing random seed: an explicit non-negative integer seed is required.")
        if isinstance(seed, bool) or not isinstance(seed, (int, np.integer)):
            raise ValueError(f"Invalid random seed type '{type(seed).__name__}': expected non-negative int.")
        int_seed = int(seed)
        if int_seed < 0:
            raise ValueError(f"Invalid random seed '{int_seed}': seed must be >= 0.")
        if int_seed >= 2**32:
            raise ValueError(f"Invalid random seed '{int_seed}': seed must be < 2**32 for cross-library safety.")
        return int_seed

    @classmethod
    def derive_replication_seeds(
        cls,
        base_seed: int,
        replications: int,
        strategy: SeedStrategy = SeedStrategy.SEQUENTIAL_OFFSET,
    ) -> List[int]:
        validated = cls.validate_seed(base_seed)
        if isinstance(replications, bool) or not isinstance(replications, (int, np.integer)) or int(replications) < 1:
            raise ValueError(f"Invalid replication count '{replications}': must be integer >= 1.")
        n_reps = int(replications)

        if strategy == SeedStrategy.SEQUENTIAL_OFFSET:
            # Matches ArchitectureSimulator.run(): rep_seed = cfg.random_seed + i
            return [validated + i for i in range(n_reps)]

        if strategy == SeedStrategy.SEED_SEQUENCE:
            ss = np.random.SeedSequence(validated)
            children = ss.spawn(n_reps)
            return [int(child.generate_state(1, dtype=np.uint32)[0]) for child in children]

        raise ValueError(f"Unsupported seed strategy: {strategy}")

    @classmethod
    def create_rng(cls, seed: int) -> np.random.Generator:
        """Creates an isolated NumPy PCG64 Generator without touching global RNG state."""
        validated = cls.validate_seed(seed)
        return np.random.default_rng(validated)


def _normalize_architecture_payload(
    architecture: Union[ArchitectureGraph, Dict[str, Any]],
) -> Tuple[ArchitectureGraph, Dict[str, Any]]:
    _, arch_model = ArchitectureGraphExtractor.to_networkx(architecture)
    return arch_model, arch_model.model_dump(mode="json")


def _normalize_requirements_payload(
    requirements: Optional[Union[NormalizedRequirement, Dict[str, Any]]],
) -> Dict[str, Any]:
    if requirements is None:
        return {}
    if isinstance(requirements, NormalizedRequirement):
        return requirements.model_dump(mode="json")
    if isinstance(requirements, dict):
        return dict(requirements)
    raise TypeError(f"Unsupported requirements type: {type(requirements)}")


def compute_config_hash(
    architecture_dict: Dict[str, Any],
    workload_dict: Dict[str, Any],
    sim_config_dict: Dict[str, Any],
) -> str:
    """Computes a deterministic SHA-256 digest of architecture, workload, and simulation settings."""
    payload = {
        "architecture": architecture_dict,
        "workload": workload_dict,
        "simulation_config": sim_config_dict,
    }
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


class ReproducibilityManager:
    """
    Captures reproducibility lineage, verifies deterministic execution,
    and reproduces historical simulation runs from saved metadata.
    """

    def __init__(self, simulator: Optional[ArchitectureSimulator] = None):
        self.simulator = simulator or ArchitectureSimulator()

    def build_metadata(
        self,
        result: SimulationResult,
        architecture: Union[ArchitectureGraph, Dict[str, Any]],
        requirements: Optional[Union[NormalizedRequirement, Dict[str, Any]]],
        config: SimulationRunConfig,
        seed_strategy: SeedStrategy = SeedStrategy.SEQUENTIAL_OFFSET,
    ) -> ReproducibilityMetadata:
        arch_model, arch_dict = _normalize_architecture_payload(architecture)
        req_dict = _normalize_requirements_payload(requirements)
        cfg_dict = config.model_dump(mode="json")

        base_seed = SeedManager.validate_seed(config.random_seed)
        rep_seeds = [r.seed for r in result.replication_runs] or SeedManager.derive_replication_seeds(
            base_seed, config.replications, strategy=seed_strategy
        )
        cfg_hash = compute_config_hash(arch_dict, req_dict, cfg_dict)

        return ReproducibilityMetadata(
            run_id=result.run_id,
            architecture_id=arch_model.architecture_id,
            architecture_config=arch_dict,
            workload_config=req_dict,
            simulation_config=cfg_dict,
            duration_sec=config.duration_sec,
            replications=config.replications,
            base_seed=base_seed,
            replication_seeds=rep_seeds,
            seed_strategy=seed_strategy,
            engine_version=result.engine_version,
            config_version=CONFIG_VERSION,
            config_hash=cfg_hash,
            dependency_versions=collect_dependency_versions(),
        )

    def run_with_metadata(
        self,
        architecture: Union[ArchitectureGraph, Dict[str, Any]],
        requirements: Optional[Union[NormalizedRequirement, Dict[str, Any]]] = None,
        config: Optional[SimulationRunConfig] = None,
        seed_strategy: SeedStrategy = SeedStrategy.SEQUENTIAL_OFFSET,
    ) -> Tuple[SimulationResult, ReproducibilityMetadata]:
        if seed_strategy != SeedStrategy.SEQUENTIAL_OFFSET:
            raise ValueError(
                f"ArchitectureSimulator v{self.simulator.ENGINE_VERSION} executes replications with "
                "SeedStrategy.SEQUENTIAL_OFFSET (base_seed + i); cannot record a mismatched seed_strategy."
            )
        cfg = config or SimulationRunConfig()
        SeedManager.validate_seed(cfg.random_seed)
        result = self.simulator.run(architecture=architecture, requirements=requirements, config=cfg)
        metadata = self.build_metadata(
            result=result,
            architecture=architecture,
            requirements=requirements,
            config=cfg,
            seed_strategy=seed_strategy,
        )
        return result, metadata

    def reproduce_from_metadata(
        self,
        metadata: ReproducibilityMetadata,
    ) -> Tuple[SimulationResult, ReproducibilityMetadata]:
        """Re-executes a simulation strictly from its stored ReproducibilityMetadata."""
        SeedManager.validate_seed(metadata.base_seed)
        arch_model = ArchitectureGraph.model_validate(metadata.architecture_config)
        cfg = SimulationRunConfig.model_validate(metadata.simulation_config)
        req = dict(metadata.workload_config) if metadata.workload_config else None
        return self.run_with_metadata(
            architecture=arch_model,
            requirements=req,
            config=cfg,
            seed_strategy=metadata.seed_strategy,
        )

    @staticmethod
    def compare_results(
        result_a: SimulationResult,
        result_b: SimulationResult,
        meta_a: Optional[ReproducibilityMetadata] = None,
        meta_b: Optional[ReproducibilityMetadata] = None,
        tolerance: float = 1e-9,
    ) -> ReproducibilityComparisonReport:
        """
        Compares two SimulationResult objects across aggregate metrics,
        per-replication outputs, and primary bottleneck identity.
        """
        metric_diffs: Dict[str, float] = {}
        all_keys = sorted(set(result_a.metrics.keys()) | set(result_b.metrics.keys()))
        max_diff = 0.0
        for key in all_keys:
            va = float(result_a.metrics.get(key, 0.0))
            vb = float(result_b.metrics.get(key, 0.0))
            diff = abs(va - vb)
            metric_diffs[key] = round(diff, 10)
            if diff > max_diff:
                max_diff = diff

        rep_diffs: List[Dict[str, float]] = []
        rep_fields = (
            "p50", "p90", "p95", "p99", "throughput", "error_rate",
            "cpu", "memory", "db_latency", "cache_hit_rate", "network_latency",
        )
        for ra, rb in zip(result_a.replication_runs, result_b.replication_runs):
            rdiff: Dict[str, float] = {}
            for rf in rep_fields:
                d = abs(float(getattr(ra, rf)) - float(getattr(rb, rf)))
                rdiff[rf] = round(d, 10)
                if d > max_diff:
                    max_diff = d
            rep_diffs.append(rdiff)

        same_seed = result_a.seed == result_b.seed and (
            [r.seed for r in result_a.replication_runs] == [r.seed for r in result_b.replication_runs]
        )
        same_hash = (
            meta_a.config_hash == meta_b.config_hash
            if (meta_a is not None and meta_b is not None)
            else (result_a.architecture_id == result_b.architecture_id and result_a.scenario == result_b.scenario)
        )
        bottleneck_match = (
            result_a.bottleneck.primary_bottleneck_id == result_b.bottleneck.primary_bottleneck_id
        )

        notes: List[str] = []
        rep_count_match = len(result_a.replication_runs) == len(result_b.replication_runs)
        if not rep_count_match:
            notes.append(
                f"Replication counts differ: {len(result_a.replication_runs)} vs {len(result_b.replication_runs)}."
            )

        passed = True
        if same_seed and same_hash:
            passed = (max_diff <= tolerance) and bottleneck_match and rep_count_match
            if passed:
                notes.append("Identical inputs and seed produced identical outputs within tolerance.")
            else:
                notes.append(f"Determinism failure: max_abs_diff={max_diff} (tol={tolerance}), bottleneck_match={bottleneck_match}.")
        else:
            notes.append(
                f"Comparison between different seeds/configs (same_seed={same_seed}, same_config_hash={same_hash}); "
                f"max_abs_diff={max_diff}."
            )

        return ReproducibilityComparisonReport(
            passed=passed,
            run_id_a=result_a.run_id,
            run_id_b=result_b.run_id,
            seed_a=result_a.seed,
            seed_b=result_b.seed,
            same_seed=same_seed,
            same_config_hash=same_hash,
            tolerance=tolerance,
            metric_differences=metric_diffs,
            max_abs_diff=round(max_diff, 10),
            replication_diffs=rep_diffs,
            bottleneck_match=bottleneck_match,
            notes=notes,
        )

    def verify_determinism(
        self,
        architecture: Union[ArchitectureGraph, Dict[str, Any]],
        requirements: Optional[Union[NormalizedRequirement, Dict[str, Any]]] = None,
        config: Optional[SimulationRunConfig] = None,
        tolerance: float = 1e-9,
    ) -> ReproducibilityComparisonReport:
        """Runs the identical configuration twice with the same seed and asserts determinism."""
        cfg = config or SimulationRunConfig()
        res1, meta1 = self.run_with_metadata(architecture, requirements, cfg)
        res2, meta2 = self.run_with_metadata(architecture, requirements, cfg)
        return self.compare_results(res1, res2, meta1, meta2, tolerance=tolerance)

    def verify_different_seed_execution(
        self,
        architecture: Union[ArchitectureGraph, Dict[str, Any]],
        requirements: Optional[Union[NormalizedRequirement, Dict[str, Any]]] = None,
        config: Optional[SimulationRunConfig] = None,
        alt_seed: int = 999,
        tolerance: float = 1e-9,
    ) -> ReproducibilityComparisonReport:
        """Runs the same configuration with two distinct seeds to verify seed propagation."""
        cfg_a = config or SimulationRunConfig()
        SeedManager.validate_seed(alt_seed)
        cfg_b = cfg_a.model_copy(update={"random_seed": alt_seed})

        res_a, meta_a = self.run_with_metadata(architecture, requirements, cfg_a)
        res_b, meta_b = self.run_with_metadata(architecture, requirements, cfg_b)
        report = self.compare_results(res_a, res_b, meta_a, meta_b, tolerance=tolerance)

        if meta_a.replication_seeds == meta_b.replication_seeds and cfg_a.random_seed != cfg_b.random_seed:
            report.passed = False
            report.notes.append("Seed propagation failed: replication seeds did not change.")
        return report

    @staticmethod
    def save_metadata(
        metadata: ReproducibilityMetadata,
        output_dir: str = "ml/data/validation/reproducibility",
    ) -> Path:
        out = Path(output_dir)
        out.mkdir(parents=True, exist_ok=True)
        path = out / f"{metadata.run_id}_reproducibility.json"
        path.write_text(metadata.model_dump_json(indent=2), encoding="utf-8")
        logger.info("Saved reproducibility metadata to %s", path)
        return path

    @staticmethod
    def load_metadata(path: str | Path) -> ReproducibilityMetadata:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        return ReproducibilityMetadata.model_validate(data)
