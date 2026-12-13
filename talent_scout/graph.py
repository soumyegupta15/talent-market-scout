"""The hiring-market graph.

intake -> assess_request -> ask_user or plan_search
ask_user only calls interrupt(). The node restarts from the top on resume,
so the model call that reads the answer lives in the next node.
plan_search -> optional approve_plan -> fetch_agent <-> search_tool
-> check_enough -> broaden (at most twice) or a Send fan-out over skill batches
-> write_brief
"""

import json
import re
import sqlite3
import uuid
from pathlib import Path

from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.runtime import Runtime
from langgraph.store.sqlite import SqliteStore
from langgraph.types import Command, Send, interrupt

from talent_scout.analysis import chunked, fallback_skills, filter_relevant
from talent_scout.brief import build_brief, render_markdown
from talent_scout.config import get_settings
from talent_scout.llm import structured_invoke, tool_calling_invoke
from talent_scout.locations import (
    location_is_broad,
    normalise,
    resolve_country,
    role_is_generic,
)
from talent_scout.schemas import (
    BatchSkills,
    ClarificationResult,
    RequestAssessment,
    SearchPlan,
)
from talent_scout.state import BatchInput, ScoutState
from talent_scout.tools import search_adzuna

# Brush-off replies. We assume and move on instead of asking again.
_VAGUE = {
    "whatever",
    "idk",
    "dunno",
    "not sure",
    "no idea",
    "you decide",
    "anything",
    "any",
    "dont know",
    "don t know",
    "unsure",
    "no clue",
}
_PREFS = ("scout", "prefs")
_FETCH_SYSTEM = (
    "You search the Adzuna jobs API. Call search_adzuna once, using the "
    "arguments in the latest plan message. Do not invent a different city."
)


# Words a model writes when it has nothing to put in a field.
_PLACEHOLDER = re.compile(
    r"\b(unspecified|not specified|not provided|unknown|none|null|n/a)\b", re.IGNORECASE
)


def clean(text: str) -> str:
    """Drop filler words so they never reach the job search."""
    return " ".join(_PLACEHOLDER.sub(" ", text or "").split())


def open_store(path: Path | None = None) -> SqliteStore:
    """File-backed store. The preferred currency survives a process restart.

    MemorySaver does not: checkpoints die when the process exits. The store
    is a different object on purpose (long-term prefs vs this run's pause).
    """
    path = path or get_settings().store_path
    path.parent.mkdir(parents=True, exist_ok=True)
    # isolation_level=None (autocommit) is required: SqliteStore issues BEGIN
    # itself. The default connection already starts a transaction, which raises
    # "cannot start a transaction within a transaction".
    conn = sqlite3.connect(str(path), check_same_thread=False, isolation_level=None)
    store = SqliteStore(conn)
    store.setup()
    return store


def load_currency(store) -> str:
    if store is None:
        return ""
    item = store.get(_PREFS, "currency")
    if not item:
        return ""
    return str((item.value or {}).get("currency") or "")


def remember_currency(store, currency: str) -> None:
    if store is None or not (currency or "").strip():
        return
    store.put(_PREFS, "currency", {"currency": currency.strip().upper()})


def split_request(text: str) -> tuple[str, str]:
    """'Data Analyst, Bangalore' or 'Data Analyst in Bangalore' -> role, place."""
    raw = (text or "").strip()
    if "," in raw:
        left, right = raw.split(",", 1)
        return left.strip(), right.strip()
    lower = raw.lower()
    marker = " in "
    if marker in lower:
        index = lower.rfind(marker)
        return raw[:index].strip(), raw[index + len(marker) :].strip()
    return raw, ""


def default_questions(role: str, location: str, workplace: str) -> list[str]:
    questions = []
    if role_is_generic(role) or not role.strip():
        label = role.strip() or "this role"
        questions.append(f"What kind of {label}? Name a discipline or a specialisation.")
    if location_is_broad(location):
        place = location.strip() or "that area"
        questions.append(f"Which city should we search around {place}? A whole region is very wide.")
    if not (workplace or "").strip():
        questions.append("Should the search prefer remote, on-site, or hybrid?")
    if not questions:
        questions.append("What should we narrow: the job title, the city, or the seniority?")
    return questions[:3]


def reply_is_vague(answer: str) -> bool:
    return normalise(answer) in _VAGUE


def format_plan(plan: dict, note: str) -> str:
    # Only a broaden step sets what_or; the first search stays simple.
    variants = plan.get("what_or") or ""
    return (
        f"{note}\n"
        "Call search_adzuna once with these arguments.\n"
        f"what: {plan.get('what', '')}\n"
        f"where: {plan.get('where', '')}\n"
        f"country: {plan.get('country', '')}\n"
        f"max_days_old: {plan.get('max_days_old', 14)}\n"
        f"distance_km: {plan.get('distance_km', 25)}\n"
        f"what_or: {variants}\n"
    )


def tool_messages_since_human(messages: list) -> int:
    """How many tool results belong to the latest plan message."""
    count = 0
    for message in reversed(messages or []):
        kind = getattr(message, "type", "")
        if kind == "human":
            break
        if kind == "tool":
            count += 1
    return count


def initial_state(
    request_text: str,
    *,
    currency: str = "",
    approve_plan: bool | None = None,
    fetch_target: int | None = None,
    enough_threshold: int | None = None,
    max_broaden: int | None = None,
    output_dir: str = "output",
) -> dict:
    settings = get_settings()
    return {
        "request_text": request_text,
        "role": "",
        "location": "",
        "seniority": "",
        "workplace": "",
        "currency": currency,
        "is_ambiguous": False,
        "questions": [],
        "answer": "",
        "assumptions": [],
        "search_plan": {},
        "approve_plan": settings.approve_plan if approve_plan is None else approve_plan,
        "plan_approved": False,
        "messages": [],
        "postings": [],
        "fetch_target": settings.fetch_target if fetch_target is None else fetch_target,
        "enough_threshold": settings.enough_threshold if enough_threshold is None else enough_threshold,
        "broaden_count": 0,
        "max_broaden": settings.max_broaden if max_broaden is None else max_broaden,
        "broadening_steps": [],
        "failures": [],
        "country_error": "",
        "relevant_count": 0,
        "skill_batches": [],
        "brief": {},
        "output_dir": output_dir,
    }


def run_config(thread_id: str) -> dict:
    """thread_id selects the checkpoint. max_concurrency caps parallel skill batches."""
    return {
        "configurable": {"thread_id": thread_id},
        "recursion_limit": 80,
        "max_concurrency": get_settings().max_concurrency,
    }


def pending_interrupt(graph, config):
    """The payload passed to interrupt(), or None if the run finished."""
    snapshot = graph.get_state(config)
    interrupts = getattr(snapshot, "interrupts", None) or ()
    if not interrupts:
        return None
    return interrupts[0].value


def intake(state: ScoutState, runtime: Runtime) -> dict:
    # A blank currency means "use whatever this user preferred last time".
    currency = (state.get("currency") or "").strip() or load_currency(runtime.store)
    return {"currency": currency}


def assess_request(state: ScoutState, runtime: Runtime) -> dict:
    raw_role, raw_location = split_request(state.get("request_text") or "")
    failures: list[str] = []
    prompt = (
        "You qualify a hiring request for a job-market search.\n"
        "Set is_ambiguous true only when the role or the place is too wide to search.\n"
        'Ambiguous example: role "Engineer" and location "Texas".\n'
        'Clear example: role "Data Analyst" and location "Bangalore".\n'
        "When ambiguous, ask 1 to 3 short questions. Otherwise return an empty list.\n"
        "Do not invent a city or a discipline the user did not say.\n\n"
        f"Request: {state.get('request_text') or ''}\n"
        f"Preferred currency already on file: {state.get('currency') or '(none)'}\n"
    )
    try:
        result = structured_invoke(RequestAssessment, prompt)
    except Exception as exc:
        # Still run. The raw request is enough to decide whether to pause.
        failures.append(f"Assessment model failed: {exc}")
        result = RequestAssessment(role=raw_role, location=raw_location, is_ambiguous=False, reason=str(exc))

    role = (result.role or raw_role).strip()
    location = (result.location or raw_location).strip()
    # The model must not quietly turn "Engineer, Texas" into a specific search
    # before the user has answered. The pause exists for that sentence.
    if role_is_generic(raw_role):
        role = raw_role
    if raw_location and location_is_broad(raw_location):
        location = raw_location

    forced = role_is_generic(role) or location_is_broad(location)
    ambiguous = bool(result.is_ambiguous) or forced
    questions = [q.strip() for q in result.questions if q and q.strip()][:3]
    assumptions: list[str] = []
    if forced and not result.is_ambiguous:
        assumptions.append(
            "Asked a clarifying question because the role is generic or the location "
            "is a whole region. A title like Data Analyst in a named city would skip this."
        )
    if ambiguous and not questions:
        questions = default_questions(role, location, result.workplace)
    elif ambiguous:
        questions = questions[:3]

    currency = (result.currency or state.get("currency") or "").upper()
    remember_currency(runtime.store, currency)
    if not role:
        role = state.get("request_text") or ""
        assumptions.append("The model returned no role; the raw request was used as the role text.")
    return {
        "role": role,
        "location": location,
        "seniority": result.seniority or "",
        "workplace": result.workplace or "",
        "currency": currency,
        "is_ambiguous": ambiguous,
        "questions": questions if ambiguous else [],
        "assumptions": assumptions,
        "failures": failures,
    }


def route_after_assess(state: ScoutState) -> str:
    if state.get("is_ambiguous"):
        return "ask_user"
    return "plan_search"


def ask_user(state: ScoutState) -> dict:
    # No model call here. On resume this function starts over, interrupt()
    # returns the value we pass to Command(resume=...), and we store it.
    answer = interrupt(
        {
            "type": "clarify",
            "questions": state.get("questions") or [],
            "hint": "Answer in a sentence. If you are unsure, say so and we will assume and move on.",
        }
    )
    return {"answer": "" if answer is None else str(answer)}


def interpret_answer(state: ScoutState, runtime: Runtime) -> dict:
    """One read of the reply. A vague reply becomes an assumption, not another pause."""
    prompt = (
        "Read the reply to clarifying questions about a hiring search.\n"
        "If it still does not name a discipline or a place, set still_vague true "
        "and write a reasonable assumption. Do not ask another question.\n\n"
        f"Role: {state.get('role') or ''}\n"
        f"Location: {state.get('location') or ''}\n"
        f"Questions: {state.get('questions') or []}\n"
        f"Reply: {state.get('answer') or ''}\n"
    )
    failures: list[str] = []
    try:
        result = structured_invoke(ClarificationResult, prompt)
    except Exception as exc:
        failures.append(f"Clarification model failed: {exc}")
        result = ClarificationResult(still_vague=True, assumption="")

    vague = bool(result.still_vague) or reply_is_vague(state.get("answer") or "")
    if vague:
        role = state.get("role") or ""
        if role_is_generic(role):
            # One documented default so the search can run. Recorded in the brief.
            role = f"software {role}".strip()
        assumption = (result.assumption or "").strip()
        if not assumption:
            assumption = (
                f"the reply was too vague, so we searched {role} across "
                f"{state.get('location') or 'the location'} and did not ask again"
            )
        if not assumption.lower().startswith("assumption"):
            assumption = "Assumption: " + assumption
        return {
            "role": role,
            "is_ambiguous": False,
            "assumptions": [assumption],
            "failures": failures,
        }

    currency = (result.currency or state.get("currency") or "").upper()
    remember_currency(runtime.store, currency)
    return {
        "role": (result.role or state.get("role") or "").strip(),
        "location": (result.location or state.get("location") or "").strip(),
        "seniority": result.seniority or state.get("seniority") or "",
        "workplace": result.workplace or state.get("workplace") or "",
        "currency": currency,
        "is_ambiguous": False,
        "failures": failures,
    }


def plan_search(state: ScoutState, runtime: Runtime) -> dict:
    prompt = (
        "Write an Adzuna search plan for this hiring request.\n"
        "Use a narrow first search: max_days_old 14 and distance_km 25.\n"
        "title_variants: zero to three close titles, not unrelated jobs.\n"
        "country: two-letter Adzuna code if you know it, else empty.\n\n"
        f"Role: {state.get('role') or ''}\n"
        f"Location: {state.get('location') or ''}\n"
        f"Seniority: {state.get('seniority') or ''}\n"
        f"Workplace: {state.get('workplace') or ''}\n"
        f"Currency: {state.get('currency') or ''}\n"
    )
    failures: list[str] = []
    try:
        plan = structured_invoke(SearchPlan, prompt)
    except Exception as exc:
        failures.append(f"Search plan model failed: {exc}")
        plan = SearchPlan(what=state.get("role") or "", where=state.get("location") or "")

    where = (plan.where or state.get("location") or "").strip()
    code, error = resolve_country(state.get("location") or where, plan.country)
    if error:
        return {"country_error": error, "failures": [error, *failures], "search_plan": {}}

    # The country is already resolved, so "Austin, Texas" can be sent as "Austin".
    where = where.split(",")[0].strip()

    assumptions = []
    hinted = (plan.country or "").lower()
    if hinted and hinted != code:
        assumptions.append(
            f"Used Adzuna country '{code}' for '{state.get('location') or where}' "
            f"(the model suggested '{plan.country}')."
        )
    what = clean(plan.what) or clean(state.get("role") or "")
    seniority = clean(state.get("seniority") or "")
    if seniority and seniority.lower() not in what.lower():
        what = f"{seniority} {what}".strip()
    # Fixed window on purpose: broaden step 1 is what widens the dates.
    search_plan = {
        "what": what,
        "where": where,
        "country": code,
        "max_days_old": 14,
        "distance_km": 25,
        "title_variants": [v.strip() for v in plan.title_variants if v and v.strip()][:3],
        "what_or": "",
    }
    remember_currency(runtime.store, state.get("currency") or "")
    return {
        "search_plan": search_plan,
        "country_error": "",
        "assumptions": assumptions,
        "failures": failures,
        "messages": [
            SystemMessage(content=_FETCH_SYSTEM),
            HumanMessage(content=format_plan(search_plan, "Initial search.")),
        ],
    }


def route_after_plan(state: ScoutState) -> str:
    if state.get("country_error"):
        return "write_brief"
    if state.get("approve_plan") and not state.get("plan_approved"):
        return "approve_plan"
    return "fetch_agent"


def approve_plan(state: ScoutState) -> dict:
    # Second pause. Off unless approve_plan is set. Same interrupt rule as ask_user.
    reply = interrupt(
        {
            "type": "approve_plan",
            "plan": state.get("search_plan") or {},
            "hint": "Press enter to approve, or type a replacement job-title query.",
        }
    )
    text = "" if reply is None else str(reply).strip()
    plan = dict(state.get("search_plan") or {})
    if text and text.lower() not in {"y", "yes", "approve", "ok"}:
        plan["what"] = text
        note = f"Search plan edited by the user. what={text}"
    else:
        note = "Search plan approved by the user."
    return {
        "search_plan": plan,
        "plan_approved": True,
        "assumptions": [note],
        "messages": [HumanMessage(content=format_plan(plan, "Approved search."))],
    }


def fetch_agent(state: ScoutState) -> dict:
    # Cap is per plan message. A broaden step sends a new human message, so the
    # counter starts again and the model may search once more with the new args.
    if tool_messages_since_human(state.get("messages") or []) >= get_settings().max_tool_calls:
        return {}
    ai_message = tool_calling_invoke(state.get("messages") or [], [search_adzuna])
    return {"messages": [ai_message]}


def route_after_fetch(state: ScoutState) -> str:
    messages = state.get("messages") or []
    if not messages:
        return "check_enough"
    last = messages[-1]
    calls = getattr(last, "tool_calls", None) or []
    under_cap = tool_messages_since_human(messages) < get_settings().max_tool_calls
    if calls and under_cap:
        return "search_tool"
    return "check_enough"


def search_tool(state: ScoutState) -> dict:
    """Run the tool calls the model just made, and keep full ads off the transcript."""
    last = (state.get("messages") or [])[-1]
    postings: list[dict] = []
    failures: list[str] = []
    messages = []
    for call in getattr(last, "tool_calls", None) or []:
        args = dict(call.get("args") or {})
        # .func skips the tool wrapper so a Command comes back as a Command.
        # Injected args are filled here; the model never saw them in the schema.
        command = search_adzuna.func(
            what=str(args.get("what") or ""),
            where=str(args.get("where") or ""),
            country=str(args.get("country") or ""),
            max_days_old=int(args.get("max_days_old") or 14),
            distance_km=int(args.get("distance_km") or 25),
            what_or=str(args.get("what_or") or ""),
            state=state,
            tool_call_id=str(call.get("id") or "search"),
        )
        update = command.update
        postings.extend(update.get("postings") or [])
        failures.extend(update.get("failures") or [])
        messages.extend(update.get("messages") or [])
    result: dict = {"postings": postings, "messages": messages}
    if failures:
        result["failures"] = failures
    return result


def check_enough(state: ScoutState) -> dict:
    plan = state.get("search_plan") or {}
    relevant = filter_relevant(
        state.get("postings") or [],
        state.get("role") or "",
        plan.get("title_variants") or [],
    )
    return {"relevant_count": len(relevant)}


def route_after_check(state: ScoutState):
    plan = state.get("search_plan") or {}
    count = int(state.get("relevant_count") or 0)
    enough = count >= int(state.get("enough_threshold") or 30)
    # Stop after max_broaden even if the sample is still small, and say so in the brief.
    if not enough and int(state.get("broaden_count") or 0) < int(state.get("max_broaden") or 2):
        return "broaden"
    return fan_out(state)


def fan_out(state: ScoutState):
    plan = state.get("search_plan") or {}
    relevant = filter_relevant(
        state.get("postings") or [],
        state.get("role") or "",
        plan.get("title_variants") or [],
    )
    batches = chunked(relevant, get_settings().batch_size)
    # An empty Send list would stall the graph. A named node lets zero ads
    # still produce an honest brief.
    if not batches:
        return "merge_analysis"
    return [
        Send("extract_skills", {"batch_index": index, "batch_postings": batch})
        for index, batch in enumerate(batches)
    ]


def broaden(state: ScoutState) -> dict:
    """Step 1 widens dates. Step 2 widens the radius, or the titles if already wide."""
    plan = dict(state.get("search_plan") or {})
    step = int(state.get("broaden_count") or 0)
    if step == 0:
        old = int(plan.get("max_days_old") or 14)
        plan["max_days_old"] = min(old * 3, 90)
        note = f"Broaden 1: max_days_old {old} -> {plan['max_days_old']} (wider date range)."
    else:
        distance = int(plan.get("distance_km") or 25)
        if plan.get("where") and distance < 80:
            plan["distance_km"] = 100
            note = f"Broaden 2: distance_km {distance} -> 100 (wider location)."
        else:
            variants = list(plan.get("title_variants") or []) or [
                f"{plan.get('what') or 'analyst'} lead",
            ]
            plan["title_variants"] = variants
            plan["what_or"] = " ".join(variants)
            note = f"Broaden 2: added title variants ({', '.join(variants)})."
    return {
        "search_plan": plan,
        "broaden_count": step + 1,
        "broadening_steps": [note],
        "messages": [HumanMessage(content=format_plan(plan, note))],
    }


def extract_skills(payload: BatchInput) -> dict:
    """The model lists skills. A bad payload is retried once, then a keyword scan."""
    postings = payload["batch_postings"]
    index = payload["batch_index"]
    lines = []
    for posting in postings:
        snippet = (posting.get("description") or "")[:400]
        lines.append(f"id={posting.get('id')} | title={posting.get('title')} | snippet={snippet}")
    prompt = (
        "Extract skills explicitly named in each snippet. "
        "Do not invent skills from the job title. "
        "Return every posting id, with an empty skills list when the snippet names none.\n"
        + "\n".join(lines)
    )
    error: Exception | None = None
    for _attempt in range(2):
        try:
            parsed = structured_invoke(BatchSkills, prompt)
            known = {str(posting.get("id") or "") for posting in postings}
            items = [
                {"posting_id": str(row.posting_id), "skills": list(row.skills)}
                for row in parsed.postings
                if str(row.posting_id) in known
            ]
            return {
                "skill_batches": [
                    {"batch_index": index, "size": len(postings), "items": items, "fallback": False}
                ]
            }
        except Exception as exc:
            error = exc
    items = [
        {"posting_id": str(posting.get("id") or ""), "skills": fallback_skills(posting)}
        for posting in postings
    ]
    return {
        "skill_batches": [
            {"batch_index": index, "size": len(postings), "items": items, "fallback": True}
        ],
        "failures": [
            f"Batch {index}: malformed LLM output twice ({error}); used the keyword fallback."
        ],
    }


def merge_analysis(state: ScoutState) -> dict:
    # Join point for the Send workers. Counts are computed later, in the brief,
    # so this node only exists to wait until every batch has landed.
    return {}


def write_brief(state: ScoutState) -> dict:
    brief = build_brief(state)
    out = Path(state.get("output_dir") or "output")
    out.mkdir(parents=True, exist_ok=True)
    payload = brief.model_dump(mode="json")
    (out / "brief.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    (out / "brief.md").write_text(render_markdown(brief), encoding="utf-8")
    _write_questions(out / "questions.txt", state)
    return {"brief": payload}


def _write_questions(path: Path, state: dict) -> None:
    lines = [f"Request: {state.get('request_text') or ''}", ""]
    questions = state.get("questions") or []
    if not questions:
        lines.append("No clarification questions. The request was specific enough to search.")
    else:
        for index, question in enumerate(questions, start=1):
            lines.append(f"Q{index}: {question}")
        lines.append(f"Answer: {state.get('answer') or ''}")
    lines.extend(["", "Assumptions:"])
    assumptions = state.get("assumptions") or []
    if assumptions:
        lines.extend(f"- {item}" for item in assumptions)
    else:
        lines.append("- none")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def build_graph(checkpointer=None, store=None):
    """MemorySaver is what the assessment asks for. It is an alias of InMemorySaver.

    Current docs: checkpoints are in-process, keyed by thread_id. Resume with
    Command(resume=...) on the same graph object and the same thread_id.
    """
    graph = StateGraph(ScoutState)
    graph.add_node("intake", intake)
    graph.add_node("assess_request", assess_request)
    graph.add_node("ask_user", ask_user)
    graph.add_node("interpret_answer", interpret_answer)
    graph.add_node("plan_search", plan_search)
    graph.add_node("approve_plan", approve_plan)
    graph.add_node("fetch_agent", fetch_agent)
    graph.add_node("search_tool", search_tool)
    graph.add_node("check_enough", check_enough)
    graph.add_node("broaden", broaden)
    graph.add_node("extract_skills", extract_skills)
    graph.add_node("merge_analysis", merge_analysis)
    graph.add_node("write_brief", write_brief)

    graph.add_edge(START, "intake")
    graph.add_edge("intake", "assess_request")
    graph.add_conditional_edges("assess_request", route_after_assess, ["ask_user", "plan_search"])
    graph.add_edge("ask_user", "interpret_answer")
    graph.add_edge("interpret_answer", "plan_search")
    graph.add_conditional_edges(
        "plan_search", route_after_plan, ["write_brief", "approve_plan", "fetch_agent"]
    )
    graph.add_edge("approve_plan", "fetch_agent")
    graph.add_conditional_edges("fetch_agent", route_after_fetch, ["search_tool", "check_enough"])
    graph.add_edge("search_tool", "fetch_agent")
    graph.add_conditional_edges(
        "check_enough", route_after_check, ["broaden", "extract_skills", "merge_analysis"]
    )
    graph.add_edge("broaden", "fetch_agent")
    graph.add_edge("extract_skills", "merge_analysis")
    graph.add_edge("merge_analysis", "write_brief")
    graph.add_edge("write_brief", END)

    if checkpointer is None:
        checkpointer = MemorySaver()
    return graph.compile(checkpointer=checkpointer, store=store)


def new_thread_id() -> str:
    return uuid.uuid4().hex
