"""Adzuna as a tool the model can call.

The model chooses what / where / country / age / distance. The tool returns a
Command: full ads go onto graph state, and the chat message is only a count
plus a few titles. Putting every snippet in the message would waste the small
Gemini quota and is not what the next node needs from the model.
"""

from typing import Annotated

from langchain_core.messages import ToolMessage
from langchain_core.tools import InjectedToolCallId, tool
from langgraph.prebuilt import InjectedState
from langgraph.types import Command

from talent_scout.adzuna import search_pages


def summarise(postings: list[dict], errors: list[str]) -> str:
    titles = [p.get("title") or "(no title)" for p in postings[:5]]
    sample = "; ".join(titles) if titles else "(none)"
    problem = f" Page errors: {'; '.join(errors)}." if errors else ""
    return f"Fetched {len(postings)} postings. Sample titles: {sample}.{problem}"


@tool
def search_adzuna(
    what: str,
    where: str,
    country: str,
    max_days_old: int = 14,
    distance_km: int = 25,
    what_or: str = "",
    state: Annotated[dict, InjectedState] = None,
    tool_call_id: Annotated[str, InjectedToolCallId] = "",
) -> Command:
    """Search live Adzuna job ads. Returns a short summary, not the full ads.

    what: job title keywords.
    where: city or region. Empty searches the whole country.
    country: Adzuna country code such as in, us, gb.
    max_days_old: drop ads older than this many days.
    distance_km: radius around `where`.
    what_or: extra title variants, space separated. Any one may match.
    """
    target = 80
    if isinstance(state, dict) and state.get("fetch_target"):
        target = int(state["fetch_target"])
    result = search_pages(
        what=what,
        where=where.split(",")[0].strip(),
        country=(country or "").lower(),
        max_days_old=max_days_old,
        distance_km=distance_km,
        what_or=what_or,
        target=target,
    )
    summary = summarise(result.postings, result.errors)
    # Command.update is merged into graph state. The ToolMessage is all the
    # model is allowed to see about this call.
    return Command(
        update={
            "postings": result.postings,
            "failures": result.errors,
            "messages": [
                ToolMessage(content=summary, tool_call_id=tool_call_id or "search")
            ],
        }
    )
