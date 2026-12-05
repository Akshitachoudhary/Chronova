"""tests/test_schemas.py  (run: uv run pytest)"""
from datetime import date

import pytest
from pydantic import ValidationError

from app.schemas.models import (
    DatePrecision,
    EvidenceKind,
    EventClaim,
    ExtractionResult,
    SourceRecord,
    check_date_plausibility,
    validate_extraction,
    verify_evidence_span,
)

SOURCE_TEXT = "In May 2020 researchers at Facebook AI introduced Retrieval-Augmented Generation."


def make_source() -> SourceRecord:
    return SourceRecord(
        url="https://arxiv.org/abs/2005.11401",
        title="RAG paper",
        published_at=date(2020, 5, 22),
        content=SOURCE_TEXT,
    )


def make_claim(**overrides) -> EventClaim:
    data = dict(
        source_id="s1",
        topic="RAG",
        statement="RAG was introduced by Facebook AI researchers.",
        event_date=date(2020, 5, 1),
        event_date_precision=DatePrecision.MONTH,
        evidence_span="researchers at Facebook AI introduced Retrieval-Augmented Generation",
    )
    data.update(overrides)
    return EventClaim(**data)


def test_valid_claim_and_span_verified():
    claim, source = make_claim(), make_source()
    assert verify_evidence_span(claim, source)
    assert check_date_plausibility(claim, source) == []


def test_hallucinated_span_is_rejected():
    claim = make_claim(evidence_span="this sentence never appears in the source")
    assert not verify_evidence_span(claim, make_source())


def test_event_date_requires_precision():
    with pytest.raises(ValidationError):
        make_claim(event_date_precision=None)


def test_unknown_date_is_allowed():
    claim = make_claim(event_date=None, event_date_precision=None)
    assert claim.event_date is None


def test_invalid_interval():
    with pytest.raises(ValidationError):
        make_claim(valid_from=date(2022, 6, 1), valid_to=date(2021, 1, 1))


def test_extraction_validation_sets_evidence_flag_and_reports_date_issues():
    source = make_source()
    verified = make_claim(source_id=source.id)
    unsupported = make_claim(
        source_id=source.id,
        evidence_span="a quote that is absent from the source text",
        event_date=date(2020, 5, 23),
        event_date_precision=DatePrecision.DAY,
        evidence_kind=EvidenceKind.CONTEMPORANEOUS,
    )

    result = validate_extraction(ExtractionResult(events=[verified, unsupported]), source)

    assert result.events[0].evidence_verified is True
    assert result.events[1].evidence_verified is False
    assert "not a prediction?" in result.date_issues[unsupported.id][0]


def test_extraction_validation_rejects_claim_linked_to_another_source():
    with pytest.raises(ValueError, match="different source"):
        validate_extraction(ExtractionResult(events=[make_claim()]), make_source())
