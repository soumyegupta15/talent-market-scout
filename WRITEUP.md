# Talent Market Scout: write-up

## Architecture
The agent is a LangGraph `StateGraph` with a typed `ScoutState`:

`intake → assess_request → (ask_user → interpret_answer) → plan_search → fetch_agent ⇄ search_tool → check_enough → (broaden | extract_skills) → write_brief`

Two conditional edges carry the key decisions: clarify or skip, and fetch again or analyse. `search_adzuna` is a `@tool` bound to the model. Full ads go into graph state, while the model sees only a short summary, which saves quota. Skill extraction fans out in batches with `Send`. The LLM reads text (the request and skills); Python computes every number, confidence tag and outlook, so figures trace back to posting IDs. The brief is a Pydantic model exported as JSON and Markdown.

## Human-in-the-loop
If the role is generic or the location is a whole region, `ask_user` calls `interrupt()`. It does nothing else, because an interrupted node restarts from its first line on resume. `Command(resume=...)` on the same `thread_id` continues the run, with `MemorySaver` holding the checkpoint. A vague answer becomes a recorded assumption instead of a second question. An optional second pause approves the search plan.

## Failure modes
**Found in live runs**
- The model filled an empty seniority field with "Unspecified", which was added to the search title. Austin returned 0 ads. Mocked tests had passed. Placeholder words are now removed before searching.
- That empty result was labelled "Favourable". It now says there is not enough data.
- Few ads disclosed pay (3 of 42 in Bangalore, 5 of 48 in Austin), so no salary band was given.

**Known weaknesses**
- Adzuna descriptions are truncated, so skill counts are very low, and generic terms such as "analytics" appear as skills.
- The first search covers only 14 days, so "share of recent ads" is nearly always 100%. It is not a useful demand signal.
- The outlook uses demand only. Fewer than 15 ads reads as "Favourable", although it may mean a poor search or scarce hiring.
- The sample runs used about 50 ads because my Adzuna account had 25 test calls. Batching above 200 is tested with mocks only.
- The FX table is static, and a paused run is lost if the process exits.

## What's next
A durable checkpointer, fuller job descriptions from a permitted source, a stricter skill list, recency measured over a wider window, candidate-supply data for the outlook, and live exchange rates.
