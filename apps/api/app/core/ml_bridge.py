from __future__ import annotations

import json
import sys
from functools import lru_cache
from pathlib import Path
from typing import Any

import joblib


def _find_repo_root() -> Path:
    here = Path(__file__).resolve()
    for parent in here.parents:
        if (parent / "ml").is_dir():
            return parent
    return here.parent


REPO_ROOT = _find_repo_root()
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from ml.src.architecture import ArchitectureGraphExtractor  # noqa: E402
from ml.src.models.predict import ArchitecturePredictor  # noqa: E402
from ml.src.requirements import RequirementExtractor  # noqa: E402
from ml.src.simulation import ArchitectureSimulator  # noqa: E402

_DOMAIN_TO_ML = {"e-commerce": "ecommerce"}
_COMM_TO_PROTOCOL = {
    "HTTP": "rest",
    "HTTPS": "rest",
    "REST": "rest",
    "GRPC": "grpc",
    "GRAPHQL": "graphql",
    "SQL": "sql",
    "REDIS": "redis",
    "KAFKA": "kafka",
    "AMQP": "amqp",
}


def to_ml_requirements_dict(req_data: dict[str, Any] | None) -> dict[str, Any] | None:
    """Normalizes a saved Requirement.data dict to match Phase 5 NormalizedRequirement."""
    if not req_data:
        return None
    out = dict(req_data)
    if out.get("domain") in _DOMAIN_TO_ML:
        out["domain"] = _DOMAIN_TO_ML[out["domain"]]
    return out


def to_ml_architecture_dict(
    config: dict[str, Any],
    nodes: list[dict[str, Any]],
    edges: list[dict[str, Any]],
    project_id: str | None = None,
) -> dict[str, Any]:
    """Converts API Architecture config + nodes/edges into an ArchitectureGraph dict."""
    service_count = max(1, int(config.get("service_count") or 1))
    total_replicas = max(1, int(config.get("replica_count") or 1))
    total_cpu = float(config.get("cpu_limit") or max(1.0, float(total_replicas)))
    total_mem = float(config.get("memory_limit") or max(2.0, total_cpu * 2.0))

    app_nodes = [n for n in nodes if n.get("type") in ("service", "monolith", "worker")]
    per_app_replicas = max(1, total_replicas // max(1, len(app_nodes))) if app_nodes else 1
    cpu_per_node = round(total_cpu / max(1, len(nodes)), 3)
    mem_per_node = round(total_mem / max(1, len(nodes)), 3)

    components: list[dict[str, Any]] = []
    for n in nodes:
        kind = n.get("type", "service")
        tech = n.get("tech")
        if not tech:
            if kind == "database":
                tech = config.get("database")
            elif kind == "cache":
                tech = config.get("cache")
            elif kind == "message_broker":
                tech = config.get("messaging")
        components.append(
            {
                "id": n["id"],
                "name": n.get("name") or n["id"],
                "type": kind,
                "technology": None if tech in (None, "none") else tech,
                "replicas": per_app_replicas if kind in ("service", "monolith", "worker") else 1,
                "cpu_limit": cpu_per_node,
                "memory_limit": mem_per_node,
            }
        )

    dependencies = [
        {
            "source": e["source"],
            "target": e["target"],
            "protocol": _COMM_TO_PROTOCOL.get(str(e.get("communication", "HTTP")).upper(), "rest"),
            "sync": e.get("communication", "HTTP").upper() not in ("KAFKA", "AMQP", "SQS", "ASYNC"),
        }
        for e in edges
    ]

    return {
        "architecture_id": config.get("architecture_id", "arch"),
        "project_id": project_id,
        "architecture_pattern": config.get("architecture_pattern", "microservices"),
        "architecture_style": config.get("architecture_style") or "hexagonal",
        "api_style": config.get("api_style", "rest"),
        "deployment": config.get("deployment", "kubernetes"),
        "cloud": config.get("cloud") or "aws",
        "database": config.get("database", "postgres"),
        "cache": config.get("cache", "none"),
        "messaging": config.get("messaging", "none"),
        "service_count": service_count,
        "replica_count": total_replicas,
        "cpu_limit": total_cpu,
        "memory_limit": total_mem,
        "components": components,
        "dependencies": dependencies,
    }


def validate_architecture_graph(
    config: dict[str, Any],
    nodes: list[dict[str, Any]],
    edges: list[dict[str, Any]],
    project_id: str | None = None,
) -> dict[str, Any]:
    """Runs Phase 6 NetworkX structural validation on an API architecture payload."""
    ml_arch = to_ml_architecture_dict(config, nodes, edges, project_id=project_id)
    graph, _ = ArchitectureGraphExtractor.to_networkx(ml_arch)
    return ArchitectureGraphExtractor.validate_graph_structure(graph)


@lru_cache(maxsize=1)
def get_requirement_extractor() -> RequirementExtractor:
    return RequirementExtractor()


@lru_cache(maxsize=1)
def get_simulator() -> ArchitectureSimulator:
    return ArchitectureSimulator()


@lru_cache(maxsize=1)
def get_predictor() -> ArchitecturePredictor:
    """Loads Phase 8 champion models from `ml/artifacts/phase8_models` (or notebook fallback)."""
    candidates = [
        REPO_ROOT / "ml" / "artifacts" / "phase8_models",
        REPO_ROOT / "ml" / "notebooks" / "ml" / "artifacts" / "phase8_models",
    ]
    for artifact_dir in candidates:
        manifest_path = artifact_dir / "manifest.json"
        if not manifest_path.exists():
            continue
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        champions = manifest.get("champions", {})
        models_map = manifest.get("models", {})
        loaded = {}
        for tgt, m_name in champions.items():
            raw_path = Path(models_map[tgt][m_name])
            resolved = raw_path if raw_path.is_absolute() and raw_path.exists() else artifact_dir / tgt / raw_path.name
            if not resolved.exists():
                raise FileNotFoundError(f"Model artifact not found for {tgt}/{m_name}: {resolved}")
            loaded[tgt] = joblib.load(resolved)
        return ArchitecturePredictor(champion_models=loaded, champion_names=champions)
    raise FileNotFoundError("Phase 8 model manifest.json not found in ml/artifacts/phase8_models")


def load_ml_inputs(db: Any, user: Any, project_id: str, architecture_id: str) -> tuple[dict[str, Any], dict[str, Any] | None]:
    """Fetches Architecture + latest Requirement for a project and converts both to ML dicts."""
    from fastapi import HTTPException
    from sqlalchemy import select

    from app.api.deps import project_for
    from app.db.models import Architecture, Requirement

    project_for(db, user, project_id)
    arch = db.get(Architecture, architecture_id)
    if arch is None or arch.project_id != project_id:
        raise HTTPException(404, "Architecture not found")

    req_row = db.scalars(
        select(Requirement).where(Requirement.project_id == project_id).order_by(Requirement.created_at.desc()).limit(1)
    ).first()

    nodes = [{"id": n.node_key, "type": n.kind, "name": n.name, "tech": n.tech} for n in arch.nodes]
    edges = [{"source": e.source, "target": e.target, "communication": e.communication} for e in arch.edges]
    ml_arch = to_ml_architecture_dict(arch.config, nodes, edges, project_id=project_id)
    ml_reqs = to_ml_requirements_dict(req_row.data if req_row else None)
    return ml_arch, ml_reqs
