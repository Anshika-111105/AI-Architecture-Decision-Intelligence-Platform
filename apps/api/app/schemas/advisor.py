from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

DataOrigin = Literal["observed", "benchmark", "experimental", "simulated", "synthetic"]


class AdvisorIn(BaseModel):
    model_config = ConfigDict(extra="forbid")
    question: str = Field(min_length=3, max_length=2000)
    project_id: str | None = Field(default=None, min_length=1, max_length=36)

    @field_validator("question")
    @classmethod
    def _strip_and_check(cls, v: str) -> str:
        cleaned = v.strip()
        if len(cleaned) < 3:
            raise ValueError("Question must contain at least 3 non-whitespace characters")
        return cleaned


class CitationOut(BaseModel):
    id: str
    title: str
    source_type: str
    source: str
    excerpt: str
    score: float = Field(ge=0.0, le=1.0)


class AnswerSegmentOut(BaseModel):
    text: str
    citation_ids: list[str] = Field(default_factory=list)


class AdvisorOut(BaseModel):
    question: str
    grounded: bool
    segments: list[AnswerSegmentOut]
    citations: list[CitationOut]
    data_origin: DataOrigin
    model_version: str | None = None
