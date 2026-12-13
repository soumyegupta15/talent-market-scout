# Talent Market Scout Agent

A human-in-the-loop LangGraph agent for a hiring request. It asks clarifying questions when the brief is vague, searches **live Adzuna job ads**, and writes a short market brief (JSON + Markdown) a customer success manager could send a client.

The LLM is used sparingly: triage the request, choose Adzuna search arguments (tool call), and extract skills. **Every number in the brief is computed in Python.**

## Setup

Python 3.11+ recommended.

```bash
cd talent-market-scout
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
copy .env.example .env
# macOS/Linux: source .venv/bin/activate && cp .env.example .env
```

Fill `.env`:

- `GOOGLE_API_KEY` from [Google AI Studio](https://aistudio.google.com)
- `GEMINI_MODEL` (default `gemini-3.5-flash-lite`; change if your project does not list that id)
- `ADZUNA_APP_ID` / `ADZUNA_APP_KEY` from [developer.adzuna.com](https://developer.adzuna.com)

Never commit `.env`. Do not put the assessment PDF in this folder.

## How to run

CLI (pause/resume on the same `thread_id`):

```bash
python -m talent_scout "Data Analyst, Bangalore"
python -m talent_scout "Engineer, Texas"
```

Ambiguous requests print questions, wait for your reply, then continue with `Command(resume=...)`.

Streamlit:

```bash
streamlit run app.py
```

Keep the tab open: the compiled graph and `thread_id` live in `st.session_state`, so a rerun can resume the interrupt.

Optional search-plan pause (off by default):

```bash
set APPROVE_PLAN=1
python -m talent_scout "Data Analyst, Bangalore"
```

Tests (mocked Adzuna + mocked LLM, no keys required):

```bash
pytest -q
```

## Graph

```mermaid
flowchart TD
  START --> intake
  intake --> assess_request
  assess_request -->|ambiguous| ask_user
  assess_request -->|clear| plan_search
  ask_user -->|interrupt then resume| interpret_answer
  interpret_answer --> plan_search
  plan_search -->|unsupported country| write_brief
  plan_search -->|optional flag| approve_plan
  plan_search -->|default| fetch_agent
  approve_plan --> fetch_agent
  fetch_agent -->|tool calls and under cap| search_tool
  search_tool --> fetch_agent
  fetch_agent -->|no tool or cap| check_enough
  check_enough -->|too few and retries less than 2| broaden
  broaden --> fetch_agent
  check_enough -->|enough or retries used up| extract_skills
  extract_skills -->|Send batches of 50| merge_analysis
  merge_analysis --> write_brief
  write_brief --> END
```

- **assess_request** is the triage LLM call. **ask_user** only calls `interrupt()`, because an interrupted node restarts from the top on resume.
- **search_tool** stores full ads in graph state and returns a short summary to the model.
- **extract_skills** is fanned out with LangGraph `Send` (50 ads per batch, `max_concurrency=2`).

## Confidence (assigned by code, not the LLM)

| Level | Rule |
| --- | --- |
| High | 50+ supporting postings |
| Medium | 15–49 |
| Low | under 15 |

Salary insights drop to **Low** if under 20% of ads disclose pay (Adzuna `salary_is_predicted` ads are excluded). Any broadening drops confidence one level. If fewer than 5 ads disclose pay, or disclosure is under 20%, we give **no salary band**. Zero ads → an honest “no data” brief.

Hiring outlook is **Favourable / Competitive / Hard to fill** from posting volume, employer concentration, and recency. **Postings are demand only, not candidate supply.** The outlook is a heuristic.

## Known limitations

- Adzuna descriptions are **truncated snippets**, so skill counts are **lower bounds**. We do not scrape other sites.
- Adzuna predicted salaries (`salary_is_predicted = 1`) are excluded from pay stats.
- FX is a **static table** in `talent_scout/analysis.py` (`FX_PER_USD`), not a live feed. Hourly/monthly vs annual is inferred with documented cutoffs when Adzuna omits a period.
- Official Adzuna terms (checked 2026-12-13) put numeric quotas in the **account dashboard**. Write-ups of those terms still cite 25 hits/minute; we wait 3 seconds between uncached calls, time out, and exponentially back off on 429/5xx. A failed page is skipped.
- `MemorySaver` checkpoints die with the process. Preferred **currency** is in a SQLite LangGraph Store (`data/preferences.sqlite`) and survives restarts.
- Gemini free-tier quotas are small; keep `GEMINI_MODEL` on a flash/lite id.

Job data attribution: [the Adzuna API](https://www.adzuna.co.uk/).
