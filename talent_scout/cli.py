"""Command-line runner. The pause and the resume share one process and one thread_id.

MemorySaver forgets checkpoints when the process exits, so this loop asks the
question in the same session. The currency store on disk is the part that lasts.
"""

import argparse

from langgraph.types import Command

from talent_scout.config import get_settings
from talent_scout.graph import (
    build_graph,
    initial_state,
    new_thread_id,
    open_store,
    pending_interrupt,
    run_config,
)


def _print_interrupt(payload) -> None:
    if not isinstance(payload, dict):
        print(payload)
        return
    if payload.get("type") == "approve_plan":
        plan = payload.get("plan") or {}
        print("Approve the search plan.")
        print(f"  what: {plan.get('what')}")
        print(f"  where: {plan.get('where')} ({plan.get('country')})")
        print(f"  max_days_old: {plan.get('max_days_old')}  distance_km: {plan.get('distance_km')}")
        print(payload.get("hint") or "")
        return
    print("A couple of details would make this search useful.")
    for index, question in enumerate(payload.get("questions") or [], start=1):
        print(f"  {index}. {question}")
    if payload.get("hint"):
        print(payload["hint"])


def run(request: str, *, currency: str, approve_plan: bool, fetch_target: int | None, output_dir: str, thread_id: str) -> dict:
    settings_target = fetch_target if fetch_target else None
    store = open_store()
    graph = build_graph(store=store)
    config = run_config(thread_id)
    state = initial_state(
        request,
        currency=currency,
        approve_plan=approve_plan,
        fetch_target=settings_target,
        output_dir=output_dir,
    )
    print(f"thread_id={thread_id}")
    graph.invoke(state, config)
    while True:
        payload = pending_interrupt(graph, config)
        if payload is None:
            break
        _print_interrupt(payload)
        answer = input("> ").strip()
        graph.invoke(Command(resume=answer), config)
    values = graph.get_state(config).values
    brief = values.get("brief") or {}
    print()
    print(brief.get("summary") or "(no summary)")
    outlook = brief.get("hiring_outlook") or {}
    if outlook:
        print(f"Outlook: {outlook.get('label')}. {outlook.get('reason')}")
    print(f"Wrote {output_dir}/brief.json, brief.md and questions.txt")
    return values


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Talent Market Scout")
    parser.add_argument("request", help="Hiring request, e.g. 'Data Analyst, Bangalore'")
    parser.add_argument("--currency", default="", help="ISO currency for the salary band, e.g. INR")
    parser.add_argument("--approve-plan", action="store_true", help="Pause to approve the search plan")
    parser.add_argument("--target", type=int, default=0, help="Raw ads to fetch (Adzuna pages of 50)")
    parser.add_argument("--output", default="output", help="Directory for brief.json and brief.md")
    parser.add_argument("--thread-id", default="", help="Checkpoint id. Default is a new id.")
    args = parser.parse_args(argv)
    settings = get_settings()
    if not settings.gemini_api_key or not settings.adzuna_app_id or not settings.adzuna_app_key:
        parser.error("Set GEMINI_API_KEY, ADZUNA_APP_ID and ADZUNA_APP_KEY in .env (see .env.example).")
    run(
        args.request,
        currency=args.currency,
        approve_plan=args.approve_plan or settings.approve_plan,
        fetch_target=args.target or None,
        output_dir=args.output,
        thread_id=args.thread_id or new_thread_id(),
    )


if __name__ == "__main__":
    main()
