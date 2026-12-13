"""Small UI over the same graph.

The compiled graph and thread_id live in session_state so a Streamlit rerun
does not forget a pause. MemorySaver is inside that graph object; a full
browser refresh starts a new process and loses the pause. The currency SQLite
file does not.
"""

import uuid
from pathlib import Path

import streamlit as st
from langgraph.types import Command

from talent_scout.graph import (
    build_graph,
    initial_state,
    open_store,
    pending_interrupt,
    run_config,
)

st.set_page_config(page_title="Talent Market Scout", layout="centered")
st.title("Talent Market Scout")
st.caption("Adzuna postings, a short brief, and a pause when the request is too wide.")

if "graph" not in st.session_state:
    st.session_state.store = open_store()
    st.session_state.graph = build_graph(store=st.session_state.store)
    st.session_state.thread_id = None

request = st.text_area("Hiring request", placeholder="Data Analyst, Bangalore")
currency = st.text_input("Currency (optional)", placeholder="INR")
approve = st.checkbox("Pause to approve the search plan", value=False)
target = st.number_input("Ads to fetch", min_value=50, max_value=500, value=80, step=50)

if st.button("Start search", type="primary"):
    if not request.strip():
        st.warning("Enter a role and a place.")
    else:
        thread_id = uuid.uuid4().hex
        st.session_state.thread_id = thread_id
        output = str(Path("output") / "streamlit" / thread_id)
        state = initial_state(
            request.strip(),
            currency=currency.strip(),
            approve_plan=approve,
            fetch_target=int(target),
            output_dir=output,
        )
        st.session_state.graph.invoke(state, run_config(thread_id))
        st.rerun()

thread_id = st.session_state.thread_id
if not thread_id:
    st.info("The first run asks Gemini whether the request is specific enough to search.")
else:
    config = run_config(thread_id)
    payload = pending_interrupt(st.session_state.graph, config)
    if payload:
        if isinstance(payload, dict) and payload.get("type") == "approve_plan":
            plan = payload.get("plan") or {}
            st.subheader("Approve the search")
            st.write(plan)
            st.caption(payload.get("hint") or "")
        else:
            st.subheader("Quick clarification")
            for question in (payload or {}).get("questions") or []:
                st.write(f"- {question}")
            st.caption((payload or {}).get("hint") or "")
        reply = st.text_input("Your answer", key=f"reply-{thread_id}")
        if st.button("Continue"):
            st.session_state.graph.invoke(Command(resume=reply), config)
            st.rerun()
    else:
        values = st.session_state.graph.get_state(config).values
        brief_path = Path(values.get("output_dir") or "") / "brief.md"
        if brief_path.exists():
            st.markdown(brief_path.read_text(encoding="utf-8"))
        else:
            st.write((values.get("brief") or {}).get("summary") or "No brief was written.")
