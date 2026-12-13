"""Graph pauses, broaden cap, batches and briefs. The model and Adzuna are fakes."""

import uuid
from pathlib import Path

from langchain_core.messages import AIMessage
from langgraph.types import Command

from talent_scout.adzuna import FetchResult
from talent_scout.graph import (
    build_graph,
    initial_state,
    load_currency,
    open_store,
    pending_interrupt,
    run_config,
)
from talent_scout.schemas import BatchSkills, ClarificationResult, RequestAssessment, SearchPlan


def _line(prompt: str, label: str) -> str:
    prefix = label if label.endswith(":") else f"{label}:"
    for line in prompt.splitlines():
        if line.startswith(prefix):
            return line.split(":", 1)[1].strip()
    return ""


def _posting(posting_id: str, title: str, country: str = "in", description: str = "python sql") -> dict:
    if country == "in":
        low, high = 800_000, 1_200_000
    else:
        low, high = 90_000, 130_000
    return {
        "id": posting_id,
        "title": title,
        # Unique company so title+company+location dedupe does not collapse a batch of fakes.
        "company": f"Acme {posting_id}",
        "location": "Bangalore" if country == "in" else "Austin",
        "description": description,
        "created": "2026-12-01T00:00:00Z",
        "salary_min": low,
        "salary_max": high,
        "salary_is_predicted": 0,
        "url": "https://www.adzuna.co.uk/",
        "country": country,
    }


class Fakes:
    def __init__(self, postings):
        self.postings = postings
        self.skill_calls = 0
        self.search_calls = 0
        self.fail_skills = False

    def structured(self, schema, prompt: str):
        name = schema.__name__
        if name == "RequestAssessment":
            request = _line(prompt, "Request")
            if "," in request:
                role, location = [part.strip() for part in request.split(",", 1)]
            else:
                role, location = request, ""
            # Always "clear" so a pause means our rule, not this fake.
            return RequestAssessment(role=role, location=location, is_ambiguous=False)
        if name == "ClarificationResult":
            reply = _line(prompt, "Reply")
            lowered = reply.lower()
            if "backend" in lowered or "austin" in lowered:
                return ClarificationResult(
                    role="backend engineer",
                    location="Austin",
                    workplace="on-site",
                    still_vague=False,
                )
            return ClarificationResult(still_vague=False, assumption="")
        if name == "SearchPlan":
            return SearchPlan(
                what=_line(prompt, "Role"),
                where=_line(prompt, "Location"),
                country="",
                title_variants=[],
            )
        if name == "BatchSkills":
            self.skill_calls += 1
            if self.fail_skills:
                raise ValueError("malformed json")
            return BatchSkills(postings=[])
        raise AssertionError(f"unexpected schema {name}")

    def tools(self, messages, tools):
        last = messages[-1]
        if getattr(last, "type", "") == "tool":
            return AIMessage(content="Search complete.")
        text = ""
        for message in reversed(messages):
            if getattr(message, "type", "") == "human":
                text = message.content
                break
        args = {}
        for line in text.splitlines():
            if ":" not in line:
                continue
            key, value = line.split(":", 1)
            key = key.strip()
            if key in {"what", "where", "country", "what_or"}:
                args[key] = value.strip()
            elif key in {"max_days_old", "distance_km"}:
                args[key] = int(value.strip() or 0)
        return AIMessage(
            content="",
            tool_calls=[
                {
                    "name": "search_adzuna",
                    "args": args,
                    "id": uuid.uuid4().hex,
                    "type": "tool_call",
                }
            ],
        )

    def search(self, **kwargs):
        self.search_calls += 1
        if callable(self.postings):
            return self.postings(kwargs)
        return FetchResult(postings=self.postings)


def _install(monkeypatch, fakes: Fakes) -> None:
    monkeypatch.setattr("talent_scout.graph.structured_invoke", fakes.structured)
    monkeypatch.setattr("talent_scout.graph.tool_calling_invoke", fakes.tools)
    monkeypatch.setattr("talent_scout.tools.search_pages", fakes.search)


def _run(tmp_path: Path, monkeypatch, request: str, postings, **state_kwargs):
    fakes = Fakes(postings)
    _install(monkeypatch, fakes)
    store = open_store(tmp_path / "prefs.sqlite")
    graph = build_graph(store=store)
    thread_id = "thread-1"
    config = run_config(thread_id)
    state = initial_state(request, output_dir=str(tmp_path / "out"), **state_kwargs)
    graph.invoke(state, config)
    return graph, config, fakes, store


def test_clear_request_skips_the_pause(tmp_path, monkeypatch):
    graph, config, _fakes, _store = _run(
        tmp_path,
        monkeypatch,
        "Data Analyst, Bangalore",
        [_posting("1", "Data Analyst", description="LONG_SNIPPET python sql")],
        enough_threshold=1,
        currency="INR",
    )
    assert pending_interrupt(graph, config) is None
    values = graph.get_state(config).values
    assert values["questions"] == []
    assert values["answer"] == ""
    assert values["postings"][0]["description"].startswith("LONG_SNIPPET")
    tool_text = " ".join(
        message.content for message in values["messages"] if getattr(message, "type", "") == "tool"
    )
    assert "LONG_SNIPPET" not in tool_text
    assert "Fetched 1" in tool_text
    assert (tmp_path / "out" / "brief.json").exists()
    assert "Adzuna" in (tmp_path / "out" / "brief.md").read_text(encoding="utf-8")


def test_ambiguous_request_pauses_and_resumes_on_the_same_thread(tmp_path, monkeypatch):
    fakes = Fakes(lambda kwargs: FetchResult(postings=[_posting("1", kwargs.get("what") or "Engineer", country="us")]))
    _install(monkeypatch, fakes)
    store = open_store(tmp_path / "prefs.sqlite")
    graph = build_graph(store=store)
    config = run_config("same-thread")
    graph.invoke(
        initial_state(
            "Engineer, Texas",
            output_dir=str(tmp_path / "out"),
            enough_threshold=1,
            currency="USD",
        ),
        config,
    )
    payload = pending_interrupt(graph, config)
    assert payload["type"] == "clarify"
    assert 1 <= len(payload["questions"]) <= 3
    graph.invoke(Command(resume="backend engineer in Austin, on-site"), config)
    assert pending_interrupt(graph, config) is None
    values = graph.get_state(config).values
    assert values["answer"] == "backend engineer in Austin, on-site"
    assert "backend" in values["role"].lower()
    assert (tmp_path / "out" / "questions.txt").read_text(encoding="utf-8").startswith("Request:")


def test_vague_answer_assumes_and_does_not_ask_again(tmp_path, monkeypatch):
    fakes = Fakes(lambda kwargs: FetchResult(postings=[_posting("1", kwargs.get("what") or "Engineer", country="us")]))
    _install(monkeypatch, fakes)
    graph = build_graph(store=open_store(tmp_path / "prefs.sqlite"))
    config = run_config("vague")
    graph.invoke(
        initial_state(
            "Engineer, Texas",
            output_dir=str(tmp_path / "out"),
            enough_threshold=1,
            max_broaden=0,
            currency="USD",
        ),
        config,
    )
    assert pending_interrupt(graph, config)["type"] == "clarify"
    graph.invoke(Command(resume="whatever"), config)
    assert pending_interrupt(graph, config) is None
    values = graph.get_state(config).values
    assert any("ssumption" in note for note in values["assumptions"])
    assert values["role"].lower().startswith("software")


def test_broaden_stops_after_two_retries(tmp_path, monkeypatch):
    graph, config, fakes, _store = _run(
        tmp_path,
        monkeypatch,
        "Data Analyst, Bangalore",
        [_posting("1", "Data Analyst")],
        enough_threshold=30,
        currency="INR",
    )
    values = graph.get_state(config).values
    assert values["broaden_count"] == 2
    assert len(values["broadening_steps"]) == 2
    assert "max_days_old" in values["broadening_steps"][0]
    assert "distance_km" in values["broadening_steps"][1]
    # Initial search plus two widened searches, then it writes the brief anyway.
    assert fakes.search_calls == 3
    assert values["brief"]["run_notes"]["postings_analysed"] == 1


def test_two_hundred_postings_are_batched(tmp_path, monkeypatch):
    postings = [_posting(str(i), "Data Analyst", description="python") for i in range(220)]
    graph, config, fakes, _store = _run(
        tmp_path,
        monkeypatch,
        "Data Analyst, Bangalore",
        postings,
        enough_threshold=30,
        fetch_target=250,
        currency="INR",
    )
    values = graph.get_state(config).values
    batches = sorted(values["skill_batches"], key=lambda batch: batch["batch_index"])
    assert [batch["size"] for batch in batches] == [50, 50, 50, 50, 20]
    assert fakes.skill_calls == 5
    assert values["brief"]["run_notes"]["postings_analysed"] == 220


def test_zero_postings_brief_is_honest(tmp_path, monkeypatch):
    graph, config, _fakes, _store = _run(
        tmp_path,
        monkeypatch,
        "Data Analyst, Bangalore",
        [],
        enough_threshold=30,
        max_broaden=0,
        currency="INR",
    )
    brief = graph.get_state(config).values["brief"]
    assert "No matching" in brief["summary"]
    assert brief["recommendations"]["salary_band"] is None
    assert brief["insights"] == []


def test_few_postings_are_low_confidence_with_a_band(tmp_path, monkeypatch):
    postings = [_posting(str(i), "Data Analyst") for i in range(5)]
    graph, config, _fakes, _store = _run(
        tmp_path,
        monkeypatch,
        "Data Analyst, Bangalore",
        postings,
        enough_threshold=30,
        max_broaden=0,
        currency="INR",
    )
    brief = graph.get_state(config).values["brief"]
    assert brief["run_notes"]["postings_analysed"] == 5
    assert brief["recommendations"]["salary_band"]
    assert brief["insights"][0]["confidence"] == "Low"
    assert brief["hiring_outlook"]["label"] == "Favourable"


def test_malformed_skill_output_retries_once_then_uses_fallback(tmp_path, monkeypatch):
    fakes = Fakes([_posting("1", "Data Analyst", description="Must know python and sql")])
    fakes.fail_skills = True
    _install(monkeypatch, fakes)
    graph = build_graph(store=open_store(tmp_path / "prefs.sqlite"))
    config = run_config("skills")
    graph.invoke(
        initial_state(
            "Data Analyst, Bangalore",
            output_dir=str(tmp_path / "out"),
            enough_threshold=1,
            currency="INR",
        ),
        config,
    )
    values = graph.get_state(config).values
    assert fakes.skill_calls == 2
    assert values["skill_batches"][0]["fallback"] is True
    assert any("malformed" in item for item in values["failures"])
    assert "Python" in values["brief"]["recommendations"]["top_skills"]


def test_approve_plan_pause_is_optional(tmp_path, monkeypatch):
    fakes = Fakes([_posting("1", "Data Analyst")])
    _install(monkeypatch, fakes)
    graph = build_graph(store=open_store(tmp_path / "prefs.sqlite"))
    config = run_config("plan")
    graph.invoke(
        initial_state(
            "Data Analyst, Bangalore",
            output_dir=str(tmp_path / "out"),
            enough_threshold=1,
            approve_plan=True,
            currency="INR",
        ),
        config,
    )
    payload = pending_interrupt(graph, config)
    assert payload["type"] == "approve_plan"
    graph.invoke(Command(resume=""), config)
    assert pending_interrupt(graph, config) is None
    assert any("approved" in note.lower() for note in graph.get_state(config).values["assumptions"])


def test_preferred_currency_survives_a_new_store_connection(tmp_path, monkeypatch):
    path = tmp_path / "prefs.sqlite"
    fakes = Fakes([_posting("1", "Data Analyst")])
    _install(monkeypatch, fakes)
    graph = build_graph(store=open_store(path))
    graph.invoke(
        initial_state(
            "Data Analyst, Bangalore",
            output_dir=str(tmp_path / "one"),
            enough_threshold=1,
            currency="INR",
        ),
        run_config("first"),
    )
    reopened = open_store(path)
    assert load_currency(reopened) == "INR"
    graph2 = build_graph(store=reopened)
    graph2.invoke(
        initial_state(
            "Data Analyst, Bangalore",
            output_dir=str(tmp_path / "two"),
            enough_threshold=1,
            currency="",
        ),
        run_config("second"),
    )
    assert graph2.get_state(run_config("second")).values["currency"] == "INR"
