# 2–3 minute demo script

**0:00 Setup.** Show the empty-ish repo: no assessment PDF, `.env` gitignored. `pytest -q` already green on mocks.

**0:20 Graph.** Open `talent_scout/graph.py`. Trace: intake → assess_request → (clear) plan_search or (ambiguous) ask_user. Point at `interrupt()` sitting alone in `ask_user`, and `Command(resume=...)` in `cli.py`. Mention `MemorySaver` + `thread_id`.

**0:50 Clear path.** Run:

```text
python -m talent_scout "Data Analyst, Bangalore"
```

No questions. One Adzuna tool call. Brief prints. Open `brief.md`: attribution line, “snippets are lower bounds”, outlook caveat (demand ≠ supply).

**1:20 Pause/resume.** New terminal:

```text
python -m talent_scout "Engineer, Texas"
```

Show the printed questions. Answer something useful (“Software, Austin, remote, USD”). Same `thread_id` resumes. If you answer “dunno”, show the assumption in run notes instead of a second pause.

**1:50 Numbers.** In the brief, pick a salary insight: predicted pay excluded, FX table, confidence from posting counts not from the model. Mention broadening if the role was thin.

**2:10 UI (optional).** `streamlit run app.py` — start the Texas request, type the answer, resume. Point out `thread_id` staying in `st.session_state` and the SQLite currency store.

**2:30 Close.** Tests cover pause/resume, 429, malformed LLM, 200+ batching. Known limits: Adzuna snippets, static FX, MemorySaver is in-process.
