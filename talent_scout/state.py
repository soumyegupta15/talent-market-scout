"""Graph state. Each field has a comment because this is the object's memory."""

import operator
from typing import Annotated

from langgraph.graph.message import add_messages
from typing_extensions import TypedDict

from talent_scout.analysis import dedupe_postings


def add_postings(left: list[dict] | None, right: list[dict] | None) -> list[dict]:
    """Merge pages and later broaden-passes, dropping duplicate ads."""
    return dedupe_postings(list(left or []) + list(right or []))


class ScoutState(TypedDict, total=False):
    # The sentence the user typed. Kept so later nodes can quote it in notes.
    request_text: str
    # Role we will actually search, after clarification or an assumption.
    role: str
    # Place name we will send to Adzuna as `where`.
    location: str
    # Optional. Empty string means the user did not specify a level.
    seniority: str
    # remote, on-site, hybrid, or empty. Adzuna has no reliable remote filter.
    workplace: str
    # ISO currency for the brief. May come from the user or the long-term store.
    currency: str
    # Set by assess_request. The router uses it to pause or to search.
    is_ambiguous: bool
    # 1-3 questions shown at the interrupt. Empty when the request is clear.
    questions: list[str]
    # The human reply. Empty until Command(resume=...) returns it.
    answer: str
    # Assumptions we refused to re-ask about, plus method notes added later.
    assumptions: Annotated[list[str], operator.add]
    # Arguments for the next Adzuna call. Updated in place when we broaden.
    search_plan: dict
    # When true, approve_plan pauses before the first fetch. Default off.
    approve_plan: bool
    # Stops the approve node from pausing again on a later visit.
    plan_approved: bool
    # Chat for the fetch agent only: plan text, tool call, short tool summary.
    # add_messages appends, and replaces a message when the id matches.
    messages: Annotated[list, add_messages]
    # Full ads. The tool message the model sees is only a summary.
    postings: Annotated[list[dict], add_postings]
    # How many raw ads to collect before title filtering. Can be above 200.
    fetch_target: int
    # Relevant-title count that counts as "enough".
    enough_threshold: int
    # How many widen steps we have already taken. Capped at max_broaden.
    broaden_count: int
    # Cap copied onto state so a test can lower it without editing the env.
    max_broaden: int
    # Human-readable log of each widen step, in order.
    broadening_steps: Annotated[list[str], operator.add]
    # Page errors, bad model output, unsupported country. The run still finishes.
    failures: Annotated[list[str], operator.add]
    # Set when the place is not an Adzuna country. The brief explains it.
    country_error: str
    # Latest relevant-title count, written by check_enough for the brief.
    relevant_count: int
    # One dict per skill batch. Append reducer so parallel Send branches merge.
    skill_batches: Annotated[list[dict], operator.add]
    # The exported brief as a plain dict (the checkpointer can store it).
    brief: dict
    # Where write_brief saves brief.json and brief.md.
    output_dir: str


class BatchInput(TypedDict):
    """Payload for one skill-extraction worker. Not the full graph state."""

    batch_index: int
    batch_postings: list[dict]
