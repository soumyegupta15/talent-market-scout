"""Pydantic shapes for every structured model call, and for the brief we export.

The model fills these in through with_structured_output. We never json.loads
a free-text reply, because a missed comma would silently corrupt a client brief.
"""

from typing import Literal

from pydantic import BaseModel, Field


class RequestAssessment(BaseModel):
    role: str = ""
    location: str = ""
    seniority: str = ""
    workplace: str = ""
    currency: str = ""
    # True only when a search would mix unrelated jobs or a huge region.
    is_ambiguous: bool
    questions: list[str] = Field(default_factory=list)
    reason: str = ""


class ClarificationResult(BaseModel):
    role: str = ""
    location: str = ""
    seniority: str = ""
    workplace: str = ""
    currency: str = ""
    # True when the human reply still does not name a discipline or a place.
    still_vague: bool
    assumption: str = ""


class SearchPlan(BaseModel):
    what: str
    where: str = ""
    country: str = ""
    max_days_old: int = 14
    distance_km: int = 25
    title_variants: list[str] = Field(default_factory=list)


class PostingSkills(BaseModel):
    posting_id: str
    skills: list[str] = Field(default_factory=list)


class BatchSkills(BaseModel):
    """Skills the snippet actually names. One entry per posting in the batch."""

    postings: list[PostingSkills] = Field(default_factory=list)


class Insight(BaseModel):
    finding: str
    confidence: Literal["High", "Medium", "Low"]
    supporting_posting_count: int
    supporting_posting_ids: list[str]


class Recommendations(BaseModel):
    job_title: str
    # None when too few ads disclose pay. We do not invent a band.
    salary_band: str | None = None
    top_skills: list[str] = Field(default_factory=list)


class HiringOutlook(BaseModel):
    label: Literal["Favourable", "Competitive", "Hard to fill"]
    reason: str


class RunNotes(BaseModel):
    questions_and_answers: list[str]
    postings_analysed: int
    broadening_steps: list[str]
    assumptions: list[str]
    failures: list[str]


class Brief(BaseModel):
    summary: str
    insights: list[Insight]
    recommendations: Recommendations
    hiring_outlook: HiringOutlook
    run_notes: RunNotes
    # Always present: snippets are truncated, and postings are demand not supply.
    data_limits: str
    attribution: str
