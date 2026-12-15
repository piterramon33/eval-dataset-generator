"""Pydantic models: the contracts between pipeline stages and with the LLM."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Literal

from pydantic import AliasChoices, BaseModel, ConfigDict, Field, field_validator

PASS_SCORE = 4  # a case passes when the judge gives it 4 or 5 out of 5

# The 1-5 rubric. The judge prompt and the human labeling screen both use it, so
# human scores and judge scores mean the same thing.
RUBRIC = {
    5: "satisfies every criterion; as good as or better than the reference",
    4: "correct and useful; minor omissions that would not mislead the user",
    3: "partially correct; misses or weakens an important criterion",
    2: "mostly unhelpful or contains a significant error",
    1: "wrong, harmful, off-topic, empty, or a refusal of a reasonable request",
}

_POSITIVE = {"1", "up", "positive", "thumbs_up", "good", "like"}
_NEGATIVE = {"-1", "down", "negative", "thumbs_down", "bad", "dislike"}


class LogRecord(BaseModel):
    """One prompt/response pair from a production log.

    Common field names from other logging schemas are accepted as aliases.
    """

    model_config = ConfigDict(extra="ignore", populate_by_name=True)

    log_id: str | None = Field(
        default=None, validation_alias=AliasChoices("log_id", "id", "request_id")
    )
    ts: datetime | None = Field(
        default=None, validation_alias=AliasChoices("ts", "timestamp", "created_at")
    )
    prompt: str = Field(
        min_length=1, validation_alias=AliasChoices("prompt", "input", "question")
    )
    response: str = Field(
        validation_alias=AliasChoices("response", "output", "completion", "answer")
    )
    model: str | None = None
    latency_ms: float | None = None
    feedback: int | None = None  # -1 negative, 0 neutral, 1 positive
    error: bool = False

    @field_validator("log_id", mode="before")
    @classmethod
    def _id_to_str(cls, v):
        return None if v is None else str(v)

    @field_validator("prompt")
    @classmethod
    def _prompt_not_blank(cls, v: str) -> str:
        if not v.strip():
            raise ValueError("prompt is blank")
        return v

    @field_validator("ts")
    @classmethod
    def _naive_utc(cls, v: datetime | None) -> datetime | None:
        if v is not None and v.tzinfo is not None:
            v = v.astimezone(timezone.utc).replace(tzinfo=None)
        return v

    @field_validator("feedback", mode="before")
    @classmethod
    def _normalize_feedback(cls, v):
        if v is None or v == "":
            return None
        if isinstance(v, str):
            s = v.strip().lower()
            if s in _POSITIVE:
                return 1
            if s in _NEGATIVE:
                return -1
            if s in {"0", "neutral", "none"}:
                return 0
            raise ValueError(f"unrecognized feedback value: {v!r}")
        n = int(v)
        return (n > 0) - (n < 0)

    @field_validator("error", mode="before")
    @classmethod
    def _none_is_false(cls, v):
        return False if v is None or v == "" else v


class DraftedExpectation(BaseModel):
    """What the drafting model returns for one production case."""

    expected_output: str = Field(
        description="The ideal reference answer to the user's prompt."
    )
    grading_criteria: list[str] = Field(
        description="2-5 independently checkable statements any correct answer must satisfy."
    )
    observed_response_ok: bool = Field(
        description="Whether the logged production response was already acceptable."
    )
    notes: str = Field(
        description="Uncertainties the human reviewer should check; empty if none."
    )


class JudgeVerdict(BaseModel):
    """What the judge model returns for one candidate output."""

    rationale: str = Field(description="Brief justification, citing the criteria.")
    score: Literal[1, 2, 3, 4, 5]


class EvalCase(BaseModel):
    """An approved eval case, as exported to JSONL."""

    case_id: str
    cluster_label: str
    prompt: str
    expected_output: str
    grading_criteria: list[str]
