"""
app/schemas/models.py

Core schemas for the Internet Time Machine.
Key rule: published_at != event_date != valid_from/valid_to != retrieved_at.
Unknown dates stay None - never guessed.
"""
from __future__ import annotations

import re
import uuid
from datetime import date, datetime, timezone
from enum import Enum
from typing import Optional

from pydantic import BaseModel, Field, field_validator, model_validator


class DatePrecision(str, Enum):
    YEAR = "year"
    MONTH = "month"
    DAY = "day"


class SourceType(str, Enum):
    PAPER = "paper"
    OFFICIAL_BLOG = "official_blog"
    RELEASE_NOTES = "release_notes"
    NEWS = "news"
    ARCHIVE = "archive"
    OTHER = "other"


class EvidenceKind(str, Enum):
    """How close the source is to the time it describes."""
    CONTEMPORANEOUS = "contemporaneous"  # written around the time of the event
    ARCHIVED = "archived"                # historical snapshot (e.g. Wayback)
    RETROSPECTIVE = "retrospective"      # written later, looking back
    UNKNOWN = "unknown"


def _new_id() -> str:
    return uuid.uuid4().hex


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


class SourceRecord(BaseModel):
    id: str = Field(default_factory=_new_id)
    url: str
    title: str
    publisher: Optional[str] = None
    published_at: Optional[date] = None       # when the SOURCE was published
    retrieved_at: datetime = Field(default_factory=_utcnow)  # when WE fetched it
    source_type: SourceType = SourceType.OTHER
    content: str = Field(repr=False)          # cleaned full text (needed for span checks)


class EventClaim(BaseModel):
    id: str = Field(default_factory=_new_id)
    source_id: str                            # links back to SourceRecord.id
    topic: str                                # e.g. "Retrieval-Augmented Generation"
    statement: str = Field(min_length=10)     # one atomic event/claim

    # --- time fields (all optional: unknown must stay unknown) ---
    event_date: Optional[date] = None         # when the event happened
    event_date_precision: Optional[DatePrecision] = None
    valid_from: Optional[date] = None         # period a claim/state was true
    valid_to: Optional[date] = None

    evidence_kind: EvidenceKind = EvidenceKind.UNKNOWN
    evidence_span: str = Field(min_length=10)  # exact quote from the source
    evidence_verified: bool = False            # set by verify_evidence_span()

    @model_validator(mode="after")
    def _check_dates(self) -> "EventClaim":
        if self.event_date and not self.event_date_precision:
            raise ValueError("event_date requires event_date_precision")
        if self.event_date_precision and not self.event_date:
            raise ValueError("event_date_precision set but event_date is missing")
        if self.valid_from and self.valid_to and self.valid_from > self.valid_to:
            raise ValueError("valid_from must be <= valid_to")
        return self

    @field_validator("statement", "evidence_span")
    @classmethod
    def _strip(cls, v: str) -> str:
        return v.strip()


class ExtractionResult(BaseModel):
    """What you ask the LLM to return for ONE source (use with_structured_output)."""
    events: list[EventClaim] = Field(default_factory=list)


class ExtractionValidation(BaseModel):
    """Validated claims plus date concerns that need human review."""
    events: list[EventClaim] = Field(default_factory=list)
    date_issues: dict[str, list[str]] = Field(default_factory=dict)


# ---------- validation helpers (plain Python, no LLM) ----------

def _normalize(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip().lower()


def verify_evidence_span(claim: EventClaim, source: SourceRecord) -> bool:
    """True only if the quoted span really appears in the source text.
    This is your main defence against hallucinated milestones."""
    return _normalize(claim.evidence_span) in _normalize(source.content)


def check_date_plausibility(claim: EventClaim, source: SourceRecord) -> list[str]:
    """Return a list of issues (empty list = plausible)."""
    issues: list[str] = []
    today = date.today()
    if claim.event_date and claim.event_date > today:
        issues.append("event_date is in the future")
    if (
        claim.event_date
        and source.published_at
        and claim.event_date > source.published_at
        and claim.evidence_kind != EvidenceKind.UNKNOWN
        and "predict" not in claim.statement.lower()
        and "expect" not in claim.statement.lower()
    ):
        issues.append("event_date is after the source's published_at (not a prediction?)")
    if claim.event_date and claim.event_date.year < 2000:
        issues.append("event_date before 2000 is unusual for AI/software topics")
    return issues


def validate_extraction(result: ExtractionResult, source: SourceRecord) -> ExtractionValidation:
    """Mark unsupported quotes and collect date concerns for every extracted claim.

    Unsupported claims remain in the result with evidence_verified=False so callers
    can inspect or filter them explicitly. Date plausibility findings are warnings.
    """
    validated_events: list[EventClaim] = []
    date_issues: dict[str, list[str]] = {}
    for claim in result.events:
        if claim.source_id != source.id:
            raise ValueError(f"claim {claim.id} references a different source")
        verified = verify_evidence_span(claim, source)
        validated = claim.model_copy(update={"evidence_verified": verified})
        validated_events.append(validated)
        issues = check_date_plausibility(claim, source)
        if issues:
            date_issues[claim.id] = issues
    return ExtractionValidation(events=validated_events, date_issues=date_issues)
