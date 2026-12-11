"""Bridge to the requirement extractor in ml/src/requirements (written by the ML owner)."""
import sys
from functools import lru_cache
from pathlib import Path

from app.core.config import get_settings

# apps/api/app/services/analyzer.py -> repo root is 4 levels above this file's folder.
_REPO_ROOT = Path(__file__).resolve().parents[4]


class AnalyzerUnavailable(RuntimeError):
    pass


@lru_cache
def _extractor():
    # The ML package is imported as `ml.src...`, so the folder that contains `ml/` must be importable.
    if (_REPO_ROOT / "ml").is_dir() and str(_REPO_ROOT) not in sys.path:
        sys.path.append(str(_REPO_ROOT))
    try:
        from ml.src.requirements.extractor import RequirementExtractor
    except ImportError as e:
        raise AnalyzerUnavailable("The requirement analyzer is not installed on this server") from e
    ex = RequirementExtractor()
    s = get_settings()
    # The extractor falls back to the OPENAI_API_KEY environment variable by itself. Overwrite that:
    # user text only goes to an external LLM if the operator explicitly enabled it.
    ex.api_key = s.openai_api_key.get_secret_value() if (s.enable_llm_extraction and s.openai_api_key) else None
    return ex


def analyze_text(text: str) -> dict:
    result = _extractor().extract_from_text(text)
    return result.model_dump(mode="json", exclude={"raw_input"})


def analyze_form(form_data: dict, project_id: str | None = None) -> dict:
    result = _extractor().extract_from_form(form_data, project_id=project_id)
    return result.model_dump(mode="json", exclude={"raw_input"})
