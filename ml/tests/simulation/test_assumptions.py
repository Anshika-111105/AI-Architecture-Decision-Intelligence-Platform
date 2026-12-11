import json
import pytest
from pydantic import ValidationError

from ml.src.simulation.validation import (
    AssumptionSourceType,
    AssumptionsRegister,
    AssumptionsRegistry,
    EvidenceStatus,
    SimulationAssumption,
    ValidationStatus,
    build_default_assumptions_register,
)


def test_default_assumptions_register_covers_all_modeled_subsystems():
    reg = build_default_assumptions_register()
    registry = AssumptionsRegistry(reg)
    valid, issues = registry.validate_register()
    assert valid is True, f"Unexpected validation issues: {issues}"

    components = {a.component_name for a in reg.assumptions}
    for required in ("request_arrivals", "processing", "database", "cache", "network", "scaling", "service"):
        assert required in components

    # No assumption in the default register should falsely claim experimental validation without evidence
    for a in reg.assumptions:
        assert a.validation_status != ValidationStatus.VALIDATED
        assert a.confidence_or_evidence_status != EvidenceStatus.EXPERIMENTALLY_VALIDATED


def test_missing_required_assumption_metadata_is_rejected():
    with pytest.raises(ValidationError):
        SimulationAssumption(
            assumption_id="incomplete_1",
            component_name="cache",
            parameter_name="cache_hit_rate",
            description="too",  # violates min_length=5
            assumed_value_or_distribution="0.8",
            unit="ratio",
            source_of_assumption="test",
            source_type=AssumptionSourceType.CONFIGURED,
            confidence_or_evidence_status=EvidenceStatus.HEURISTIC,
            limitations="none",
            validation_status=ValidationStatus.UNVALIDATED,
        )


def test_invalid_parameter_ranges_rejected():
    with pytest.raises(ValidationError):
        SimulationAssumption(
            assumption_id="bad_range_1",
            component_name="cache",
            parameter_name="cache_hit_rate",
            description="Cache hit probability outside physical bounds",
            assumed_value_or_distribution="1.5",
            unit="ratio [0,1]",
            source_of_assumption="test",
            source_type=AssumptionSourceType.CONFIGURED,
            confidence_or_evidence_status=EvidenceStatus.HEURISTIC,
            limitations="test",
            validation_status=ValidationStatus.UNVALIDATED,
            numeric_value=1.5,
            min_valid_value=0.0,
            max_valid_value=1.0,
        )

    with pytest.raises(ValidationError):
        SimulationAssumption(
            assumption_id="bad_bounds_order",
            component_name="cache",
            parameter_name="cache_hit_rate",
            description="Min bound exceeds max bound",
            assumed_value_or_distribution="0.5",
            unit="ratio [0,1]",
            source_of_assumption="test",
            source_type=AssumptionSourceType.CONFIGURED,
            confidence_or_evidence_status=EvidenceStatus.HEURISTIC,
            limitations="test",
            validation_status=ValidationStatus.UNVALIDATED,
            min_valid_value=2.0,
            max_valid_value=1.0,
        )


def test_ungrounded_experimental_validation_claim_rejected():
    # Cannot mark 'assumed' as experimentally validated
    with pytest.raises(ValidationError):
        SimulationAssumption(
            assumption_id="false_claim_1",
            component_name="database",
            parameter_name="write_multiplier",
            description="Database write multiplier assumed without testbed data",
            assumed_value_or_distribution="1.4",
            unit="multiplier",
            source_of_assumption="heuristic",
            source_type=AssumptionSourceType.ASSUMED,
            confidence_or_evidence_status=EvidenceStatus.EXPERIMENTALLY_VALIDATED,
            limitations="none",
            validation_status=ValidationStatus.VALIDATED,
            supporting_evidence_refs=["exp_001"],
        )

    # Cannot mark 'measured' as validated without supporting_evidence_refs
    with pytest.raises(ValidationError):
        SimulationAssumption(
            assumption_id="false_claim_2",
            component_name="database",
            parameter_name="base_service_time_ms",
            description="Measured DB latency missing evidence references",
            assumed_value_or_distribution="12.0",
            unit="ms",
            source_of_assumption="locust_run",
            source_type=AssumptionSourceType.MEASURED,
            confidence_or_evidence_status=EvidenceStatus.EXPERIMENTALLY_VALIDATED,
            limitations="none",
            validation_status=ValidationStatus.VALIDATED,
            supporting_evidence_refs=[],
        )


def test_register_query_serialization_and_roundtrip(tmp_path):
    registry = AssumptionsRegistry()
    db_items = registry.list_assumptions(component_name="database")
    assert len(db_items) >= 3
    bench_items = registry.list_assumptions(source_type=AssumptionSourceType.BENCHMARK_DERIVED)
    assert len(bench_items) >= 1

    json_path, md_path = registry.save(output_dir=str(tmp_path), filename="assumptions_register.json")
    assert json_path.exists()
    assert md_path.exists()

    raw = json.loads(json_path.read_text(encoding="utf-8"))
    assert "assumptions" in raw
    assert "engine_limitations" in raw

    loaded = AssumptionsRegistry.load(json_path)
    assert isinstance(loaded.register, AssumptionsRegister)
    assert len(loaded.register.assumptions) == len(registry.register.assumptions)
    assert loaded.get_assumption("db_write_penalty_multiplier") is not None
