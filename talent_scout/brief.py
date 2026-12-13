"""Build the client brief from counts we already computed. No model call.

The summary is a template so a number in the sentences cannot drift from the
tables. Skill names came from the model earlier; everything else is Python.
"""

from talent_scout.analysis import (
    annual_pay,
    confidence_for,
    employer_share,
    filter_relevant,
    format_money,
    hiring_outlook,
    percentile,
    recent_share,
    top_employers,
)
from talent_scout.schemas import Brief, HiringOutlook, Insight, Recommendations, RunNotes

ATTRIBUTION = (
    "Job postings and salary fields sourced from the Adzuna API "
    "(https://www.adzuna.co.uk/). Acknowledge Adzuna when you share this brief."
)
DATA_LIMITS = (
    "Adzuna descriptions are short truncated snippets, so skill counts are lower "
    "bounds: a skill can be missing from the snippet and still be on the full ad. "
    "salary_is_predicted = 1 means Adzuna estimated the pay; those ads are excluded "
    "from disclosed-pay statistics. Job postings show employer demand only, not "
    "how many candidates are available, so the hiring outlook is a heuristic."
)

# Fewer than this many disclosed salaries, or under 20% of the sample, and we
# refuse to print a band. A median of three numbers is not advice.
MIN_DISCLOSED_FOR_BAND = 5
MIN_DISCLOSURE_SHARE = 0.20


def _salary_table(postings: list[dict], currency: str) -> dict:
    amounts: list[float] = []
    disclosed_ids: list[str] = []
    counts = {"ok": 0, "predicted": 0, "missing": 0, "implausible": 0, "no_fx": 0}
    for posting in postings:
        amount, status = annual_pay(posting, currency or "USD")
        counts[status] = counts.get(status, 0) + 1
        if status == "ok" and amount is not None:
            amounts.append(amount)
            disclosed_ids.append(str(posting.get("id") or ""))
    return {"amounts": amounts, "ids": disclosed_ids, "counts": counts}


def _band(amounts: list[float], currency: str) -> str | None:
    if len(amounts) < MIN_DISCLOSED_FOR_BAND:
        return None
    low = percentile(amounts, 0.25)
    high = percentile(amounts, 0.75)
    if low is None or high is None:
        return None
    return (
        f"{format_money(low, currency)} to {format_money(high, currency)} per year "
        "(25th to 75th percentile of disclosed pay)"
    )


def _qa_lines(questions: list[str], answer: str) -> list[str]:
    if not questions:
        return ["No clarification questions. The request was specific enough to search."]
    lines = [f"Q{i}: {question}" for i, question in enumerate(questions, start=1)]
    lines.append(f"Answer: {answer or '(none)'}")
    return lines


def build_brief(state: dict) -> Brief:
    role = state.get("role") or "the role"
    location = state.get("location") or "the requested location"
    currency = (state.get("currency") or "USD").upper()
    variants = (state.get("search_plan") or {}).get("title_variants") or []
    postings = filter_relevant(state.get("postings") or [], role, variants)
    count = len(postings)
    broadened = bool(state.get("broadening_steps"))
    ids = [str(p.get("id") or "") for p in postings]
    country_error = state.get("country_error") or ""
    failures = list(state.get("failures") or [])
    assumptions = list(state.get("assumptions") or [])

    if country_error:
        failures = [country_error, *failures]

    pay = _salary_table(postings, currency)
    disclosed = len(pay["amounts"])
    share = (disclosed / count) if count else 0.0
    # A widened search is not the market the user first described.
    show_band = (
        count > 0
        and disclosed >= MIN_DISCLOSED_FOR_BAND
        and share >= MIN_DISCLOSURE_SHARE
    )
    band = _band(pay["amounts"], currency) if show_band else None

    if pay["counts"]["predicted"]:
        assumptions.append(
            f"Method: excluded {pay['counts']['predicted']} Adzuna-predicted "
            "salaries from pay statistics."
        )
    if pay["counts"]["implausible"]:
        assumptions.append(
            f"Method: dropped {pay['counts']['implausible']} salaries outside "
            "2,000 to 750,000 USD per year after conversion."
        )

    from talent_scout.analysis import count_skills

    skill_counts = count_skills(state.get("skill_batches") or [])
    top_skills = [name for name, _ in sorted(skill_counts.items(), key=lambda kv: (-kv[1], kv[0]))[:5]]

    insights: list[Insight] = []
    plan = state.get("search_plan") or {}
    if count == 0 and plan:
        assumptions.append(
            f"Last search sent: what='{plan.get('what', '')}', where='{plan.get('where', '')}', "
            f"country='{plan.get('country', '')}'; {len(state.get('postings') or [])} ads "
            "returned before title filtering."
        )
    if count == 0:
        summary = (
            f"No matching Adzuna postings were found for {role} in {location}. "
            "There is no market evidence to price the role or to list skills. "
            "Job postings would only have shown employer demand, not candidate supply."
        )
    else:
        top_name, top_share = employer_share(postings)
        employers = top_employers(postings, 3)
        employer_text = ", ".join(f"{name} ({n})" for name, n in employers) or "n/a"
        volume = (
            f"Found {count} relevant {role} postings around {location}. "
            f"The employers with the most ads: {employer_text}."
        )
        insights.append(
            Insight(
                finding=volume,
                confidence=confidence_for(count, broadened=broadened),
                supporting_posting_count=count,
                supporting_posting_ids=ids,
            )
        )
        if disclosed == 0 or share < MIN_DISCLOSURE_SHARE or disclosed < MIN_DISCLOSED_FOR_BAND:
            pay_finding = (
                f"Too little disclosed pay to quote a band "
                f"({disclosed} of {count} ads, {share:.0%}). "
                "Predicted Adzuna salaries were not counted as disclosed."
            )
        else:
            median = percentile(pay["amounts"], 0.50)
            pay_finding = (
                f"Median disclosed pay is {format_money(median or 0, currency)} per year "
                f"across {disclosed} of {count} ads ({share:.0%} disclose a usable salary)."
            )
        insights.append(
            Insight(
                finding=pay_finding,
                confidence=confidence_for(
                    disclosed, salary=True, disclosure=share, broadened=broadened
                ),
                supporting_posting_count=disclosed,
                supporting_posting_ids=pay["ids"],
            )
        )
        if top_skills:
            listed = ", ".join(
                f"{name} ({skill_counts[name]})" for name in top_skills
            )
            insights.append(
                Insight(
                    finding=(
                        f"Skills named in the snippets, counted once per ad: {listed}. "
                        "Counts are lower bounds because the description is truncated."
                    ),
                    confidence=confidence_for(count, broadened=broadened),
                    supporting_posting_count=count,
                    supporting_posting_ids=ids,
                )
            )
        fresh = recent_share(postings)
        summary = (
            f"We analysed {count} {role} postings around {location}. "
            f"{pay_finding} "
            f"About {fresh:.0%} of the ads are from the last 14 days"
            + (f"; {top_name} is the most frequent employer." if top_name else ".")
        )
        if not summary.endswith("."):
            summary += "."
        summary += " Job postings show employer demand only, not candidate supply."

    label, reason = hiring_outlook(count, *_outlook_inputs(postings))
    notes = RunNotes(
        questions_and_answers=_qa_lines(state.get("questions") or [], state.get("answer") or ""),
        postings_analysed=count,
        broadening_steps=list(state.get("broadening_steps") or []),
        assumptions=assumptions,
        failures=failures,
    )
    return Brief(
        summary=summary,
        insights=insights,
        recommendations=Recommendations(
            job_title=role,
            salary_band=band,
            top_skills=top_skills,
        ),
        hiring_outlook=HiringOutlook(label=label, reason=reason),
        run_notes=notes,
        data_limits=DATA_LIMITS,
        attribution=ATTRIBUTION,
    )


def _outlook_inputs(postings: list[dict]) -> tuple[float, float]:
    if not postings:
        return 0.0, 0.0
    _, share = employer_share(postings)
    return share, recent_share(postings)


def render_markdown(brief: Brief) -> str:
    lines = [
        f"# Hiring market brief: {brief.recommendations.job_title}",
        "",
        brief.summary,
        "",
        f"**Hiring outlook: {brief.hiring_outlook.label}.** {brief.hiring_outlook.reason}",
        "",
        "## Insights",
    ]
    if not brief.insights:
        lines.append("No insights. There were no matching postings.")
    for insight in brief.insights:
        lines.append(
            f"- {insight.finding} "
            f"(confidence: {insight.confidence}; "
            f"n={insight.supporting_posting_count})"
        )
    lines.extend(["", "## Recommendations", f"- Job title: {brief.recommendations.job_title}"])
    if brief.recommendations.salary_band:
        lines.append(f"- Salary band: {brief.recommendations.salary_band}")
    else:
        lines.append("- Salary band: not quoted. Too little disclosed pay.")
    skills = ", ".join(brief.recommendations.top_skills) or "none named in the snippets"
    lines.append(f"- Top skills: {skills}")
    notes = brief.run_notes
    lines.extend(["", "## Run notes", f"- Postings analysed: {notes.postings_analysed}"])
    lines.append("- Questions and answers:")
    for line in notes.questions_and_answers:
        lines.append(f"  - {line}")
    lines.append("- Broadening:")
    if notes.broadening_steps:
        for step in notes.broadening_steps:
            lines.append(f"  - {step}")
    else:
        lines.append("  - none")
    lines.append("- Assumptions:")
    if notes.assumptions:
        for item in notes.assumptions:
            lines.append(f"  - {item}")
    else:
        lines.append("  - none")
    lines.append("- Failures:")
    if notes.failures:
        for item in notes.failures:
            lines.append(f"  - {item}")
    else:
        lines.append("  - none")
    lines.extend(["", "## Limits", brief.data_limits, "", brief.attribution, ""])
    return "\n".join(lines)
