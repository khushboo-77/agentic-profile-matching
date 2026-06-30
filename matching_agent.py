"""
matching_agent.py
==================

Agentic Profile Matching - a LangGraph agent that screens a pool of resumes
against a job description through three rounds (initial RAG screen -> deep
ranked analysis -> final hire/no-hire recommendation), then drops into an
interactive human-feedback loop where a recruiter can ask follow-up
questions, refine requirements, compare candidates, or request interview
questions, all in natural language.

Graph shape (see diagrams/state_machine.png / state_machine.mmd):

    START -> parse_jd -> extract_requirements -> search_resumes
          -> rank_candidates -> generate_report -> human_feedback (interrupt)
          -> [conditional routing back into the graph, or END]

Run via chat_cli.py, not this file directly.
"""

from __future__ import annotations

import json
import os
from typing import Annotated, Literal, TypedDict

from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages
from langgraph.types import interrupt
from langgraph.checkpoint.memory import MemorySaver
from langchain_core.messages import AIMessage, HumanMessage

from tools.filesystem_tools import (
    list_resumes,
    read_resume,
    read_job_description,
    write_report,
)
from tools.rag_tool import search_resumes
from tools.agent_tools import (
    extract_requirements,
    compare_candidates,
    generate_interview_questions,
    get_llm,
    _extract_json,
)

ALL_TOOLS = [
    list_resumes, read_resume, read_job_description, write_report,
    search_resumes, extract_requirements, compare_candidates,
    generate_interview_questions,
]

# ---------------------------------------------------------------------------
# State
# ---------------------------------------------------------------------------


class Requirements(TypedDict, total=False):
    role_title: str
    min_years_experience: int
    must_have: list[str]
    nice_to_have: list[str]


class Candidate(TypedDict, total=False):
    candidate_id: str
    name: str
    years_experience: float
    relevance_score: float
    fit_score: float
    strengths: list[str]
    gaps: list[str]
    reasoning: str
    recommendation: str
    improvement_suggestions: list[str]


class AgentState(TypedDict):
    messages: Annotated[list, add_messages]
    jd_text: str
    requirements: Requirements
    candidate_pool: list[dict]
    shortlist: list[Candidate]
    previous_shortlist: list[Candidate]
    final_results: list[Candidate]
    report: str
    reasoning_log: list[str]
    next_action: str
    user_command: str
    resolved_candidate_ids: list[str]
    round: int
    refinement_count: int


def initial_state(jd_text: str = "") -> AgentState:
    return {
        "messages": [],
        "jd_text": jd_text,
        "requirements": {},
        "candidate_pool": [],
        "shortlist": [],
        "previous_shortlist": [],
        "final_results": [],
        "report": "",
        "reasoning_log": [],
        "next_action": "",
        "user_command": "",
        "resolved_candidate_ids": [],
        "round": 0,
        "refinement_count": 0,
    }


# ---------------------------------------------------------------------------
# Node: parse_jd
# ---------------------------------------------------------------------------

def parse_jd_node(state: AgentState) -> dict:
    jd_text = state.get("jd_text", "").strip()
    if not jd_text:
        jd_text = read_job_description.invoke({"path": ""})
    log = state.get("reasoning_log", []) + [
        "Parsed job description (length={} chars).".format(len(jd_text))
    ]
    return {"jd_text": jd_text, "reasoning_log": log}


# ---------------------------------------------------------------------------
# Node: extract_requirements
# ---------------------------------------------------------------------------

def extract_requirements_node(state: AgentState) -> dict:
    req = extract_requirements.invoke({"jd": state["jd_text"]})
    log = state.get("reasoning_log", []) + [
        f"Extracted requirements: {len(req.get('must_have', []))} must-have, "
        f"{len(req.get('nice_to_have', []))} nice-to-have, "
        f"min_years={req.get('min_years_experience')}."
    ]
    msg = AIMessage(
        content=(
            f"I parsed the job description for **{req.get('role_title', 'this role')}**.\n\n"
            f"**Must-have:** {', '.join(req.get('must_have', [])) or 'none parsed'}\n"
            f"**Nice-to-have:** {', '.join(req.get('nice_to_have', [])) or 'none parsed'}\n"
            f"**Minimum experience:** {req.get('min_years_experience', 0)} years"
        )
    )
    return {"requirements": req, "reasoning_log": log, "messages": [msg]}


# ---------------------------------------------------------------------------
# Node: search_resumes (ROUND 1 - initial screen, top 10 from full pool)
# ---------------------------------------------------------------------------

def search_resumes_node(state: AgentState) -> dict:
    req = state["requirements"]
    query = (
        f"{req.get('role_title', '')}. "
        f"Must have: {', '.join(req.get('must_have', []))}. "
        f"Nice to have: {', '.join(req.get('nice_to_have', []))}. "
        f"Minimum {req.get('min_years_experience', 0)} years of experience."
    )
    pool_size = len(list_resumes.invoke({}))
    hits = search_resumes.invoke({"query": query, "k": 10})
    log = state.get("reasoning_log", []) + [
        f"ROUND 1 (Initial Screen): RAG-searched {pool_size} resumes for "
        f"'{req.get('role_title', 'role')}' requirements, retrieved top {len(hits)} "
        f"by semantic relevance."
    ]
    msg = AIMessage(
        content=(
            f"**Round 1 - Initial Screen:** searched {pool_size} resumes and "
            f"shortlisted the top {len(hits)} by relevance to the role."
        )
    )
    return {"candidate_pool": hits, "reasoning_log": log, "messages": [msg], "round": 1}


# ---------------------------------------------------------------------------
# Node: rank_candidates (ROUND 2 - deep analysis of the top 10)
# ---------------------------------------------------------------------------

def _deep_analyze_candidate(candidate_id: str, requirements: Requirements) -> Candidate:
    resume_text = read_resume.invoke({"candidate_id": candidate_id})
    llm = get_llm()
    prompt = f"""You are a senior technical recruiter doing a deep-dive review of one
candidate against a role's requirements.

ROLE REQUIREMENTS (JSON):
{json.dumps(requirements)}

CANDIDATE RESUME:
{resume_text}

Score this candidate and return STRICT JSON with this schema:
{{
  "name": "<candidate name from resume>",
  "years_experience": <number>,
  "fit_score": <integer 0-100, weighted ~70% must-have coverage, 30% nice-to-have + seniority fit>,
  "strengths": ["...", "..."],
  "gaps": ["...", "..."],
  "reasoning": "<2-4 sentence explanation of the score, referencing specific must-have/nice-to-have items met or missed>"
}}
Return ONLY the JSON object.
"""
    response = llm.invoke(prompt)
    try:
        parsed = _extract_json(response.content)
    except Exception:
        parsed = {
            "name": candidate_id, "years_experience": 0, "fit_score": 0,
            "strengths": [], "gaps": [], "reasoning": response.content,
        }
    parsed["candidate_id"] = candidate_id
    return parsed


def rank_candidates_node(state: AgentState) -> dict:
    requirements = state["requirements"]
    candidate_ids = [c["candidate_id"] for c in state["candidate_pool"]]

    analyzed = [_deep_analyze_candidate(cid, requirements) for cid in candidate_ids]
    analyzed.sort(key=lambda c: c.get("fit_score", 0), reverse=True)

    log = state.get("reasoning_log", []) + [
        f"ROUND 2 (Deep Analysis): scored {len(analyzed)} shortlisted candidates "
        f"against must-have/nice-to-have requirements. Top score: "
        f"{analyzed[0]['fit_score'] if analyzed else 'n/a'} "
        f"({analyzed[0]['name'] if analyzed else ''})."
    ]
    for c in analyzed:
        log.append(
            f"  - {c['candidate_id']} ({c.get('name')}): fit_score={c.get('fit_score')} | "
            f"{c.get('reasoning', '')}"
        )

    summary_lines = [
        f"{i+1}. **{c.get('name')}** ({c['candidate_id']}) - fit score {c.get('fit_score')}/100"
        for i, c in enumerate(analyzed[:5])
    ]
    msg = AIMessage(
        content="**Round 2 - Deep Analysis complete.** Top candidates so far:\n"
        + "\n".join(summary_lines)
    )

    return {
        "shortlist": analyzed,
        "previous_shortlist": state.get("shortlist", []),
        "reasoning_log": log,
        "messages": [msg],
        "round": 2,
    }


# ---------------------------------------------------------------------------
# Node: generate_report (ROUND 3 - final hire/no-hire + explainability)
# ---------------------------------------------------------------------------

RECOMMENDATION_BANDS = [
    (85, "Strong Hire"),
    (70, "Hire"),
    (55, "Borderline"),
    (0, "No Hire"),
]


def _band_for_score(score: float) -> str:
    for threshold, label in RECOMMENDATION_BANDS:
        if score >= threshold:
            return label
    return "No Hire"


def _improvement_suggestions(candidate: Candidate, requirements: Requirements) -> list[str]:
    if not candidate.get("gaps"):
        return []
    llm = get_llm()
    prompt = f"""Candidate gaps vs role requirements: {candidate.get('gaps')}
Role: {requirements.get('role_title')}
In 2-3 short bullet points, suggest concrete, actionable steps this borderline
candidate could take to close these gaps (skills to learn, certifications,
project experience to gain). Return ONLY a JSON array of strings."""
    response = llm.invoke(prompt)
    try:
        text = response.content.strip().strip("`")
        if text.startswith("json"):
            text = text[4:]
        start, end = text.find("["), text.rfind("]")
        return json.loads(text[start:end + 1])
    except Exception:
        return [response.content]


def generate_report_node(state: AgentState) -> dict:
    requirements = state["requirements"]
    shortlist = state["shortlist"]
    final_results = []
    for c in shortlist:
        c = dict(c)
        score = c.get("fit_score", 0)
        c["recommendation"] = _band_for_score(score)
        if c["recommendation"] == "Borderline":
            c["improvement_suggestions"] = _improvement_suggestions(c, requirements)
        else:
            c["improvement_suggestions"] = []
        final_results.append(c)

    report_lines = [
        f"# Candidate Match Report - {requirements.get('role_title', 'Role')}",
        "",
        f"**Must-have:** {', '.join(requirements.get('must_have', []))}",
        f"**Nice-to-have:** {', '.join(requirements.get('nice_to_have', []))}",
        f"**Minimum experience:** {requirements.get('min_years_experience', 0)} years",
        "",
        "## Round 3 - Final Recommendations",
        "",
    ]
    for i, c in enumerate(final_results, start=1):
        report_lines += [
            f"### {i}. {c.get('name')} ({c['candidate_id']}) - "
            f"**{c.get('recommendation')}** (fit score {c.get('fit_score')}/100)",
            f"- Years of experience: {c.get('years_experience')}",
            f"- Strengths: {', '.join(c.get('strengths', [])) or 'n/a'}",
            f"- Gaps: {', '.join(c.get('gaps', [])) or 'n/a'}",
            f"- Reasoning: {c.get('reasoning', '')}",
        ]
        if c.get("improvement_suggestions"):
            report_lines.append(
                f"- Improvement suggestions: {'; '.join(c['improvement_suggestions'])}"
            )
        report_lines.append("")

    report_text = "\n".join(report_lines)
    path = write_report.invoke({
        "filename": f"match_report_round{state.get('refinement_count', 0)}.md",
        "content": report_text,
    })

    log = state.get("reasoning_log", []) + [
        f"ROUND 3 (Final Recommendation): wrote report to {path}. "
        f"Distribution: " + ", ".join(
            f"{label}={sum(1 for c in final_results if c['recommendation'] == label)}"
            for _, label in RECOMMENDATION_BANDS
        )
    ]

    top = final_results[:5]
    summary_lines = [
        f"{i+1}. **{c.get('name')}** ({c['candidate_id']}) - {c['recommendation']} "
        f"(score {c.get('fit_score')})"
        for i, c in enumerate(top)
    ]
    content = "**Round 3 - Final Report ready.**\n" + "\n".join(summary_lines)

    diff_text = ""
    if state.get("refinement_count", 0) > 0:
        diff_text = _diff_shortlists(state.get("previous_shortlist", []), final_results)
        if diff_text:
            content += "\n\n**What changed since the last ranking:**\n" + diff_text

    content += f"\n\nFull report saved to `{path}`."
    msg = AIMessage(content=content)

    return {
        "final_results": final_results,
        "report": report_text,
        "reasoning_log": log,
        "messages": [msg],
        "round": 3,
    }


# ---------------------------------------------------------------------------
# Node: human_feedback (interrupt-based human-in-the-loop)
# ---------------------------------------------------------------------------

INTENT_OPTIONS = ["refine", "compare", "explain", "interview", "new_search", "end"]


def _classify_intent(user_text: str, state: AgentState) -> dict:
    llm = get_llm()
    shortlist_summary = [
        {"candidate_id": c["candidate_id"], "name": c.get("name")}
        for c in state.get("final_results") or state.get("shortlist", [])
    ]
    prompt = f"""You are routing a recruiter's free-text message to the right action
in a candidate-matching agent.

CURRENT SHORTLIST: {json.dumps(shortlist_summary)}

USER MESSAGE: "{user_text}"

Classify into exactly one intent:
- "refine": user wants to change/add/adjust search or ranking criteria (e.g. "only show 5+ years", "I also need AWS experience", "drop the SQL requirement")
- "compare": user wants a head-to-head comparison of 2+ specific candidates
- "explain": user is asking why a candidate ranked higher/lower than another, or asking for more detail on a ranking
- "interview": user wants interview/screening questions for a candidate
- "new_search": user wants to search/start over with a different role or fresh query
- "end": user wants to quit / is done / says exit, quit, bye, stop

Also resolve which candidate_ids (from CURRENT SHORTLIST) are referenced by
name or id in the message, if any.

Return STRICT JSON: {{"intent": "<one of the above>", "candidate_ids": ["CAND-XXX", ...]}}
"""
    response = llm.invoke(prompt)
    try:
        parsed = _extract_json(response.content)
        if parsed.get("intent") not in INTENT_OPTIONS:
            parsed["intent"] = "refine"
        return parsed
    except Exception:
        return {"intent": "refine", "candidate_ids": []}


def human_feedback_node(state: AgentState) -> dict:
    user_text = interrupt({
        "prompt": "What would you like to do next?",
        "shortlist": [
            {"candidate_id": c["candidate_id"], "name": c.get("name"),
             "recommendation": c.get("recommendation")}
            for c in state.get("final_results", [])
        ],
    })
    classification = _classify_intent(user_text, state)
    return {
        "user_command": user_text,
        "next_action": classification["intent"],
        "resolved_candidate_ids": classification.get("candidate_ids", []),
        "messages": [HumanMessage(content=user_text)],
    }


def route_after_feedback(state: AgentState) -> str:
    return state.get("next_action", "end")


# ---------------------------------------------------------------------------
# Node: refine_requirements (Part B.2 - iterative refinement)
# ---------------------------------------------------------------------------

def refine_requirements_node(state: AgentState) -> dict:
    llm = get_llm()
    current_req = state["requirements"]
    prompt = f"""Current structured job requirements (JSON):
{json.dumps(current_req)}

The recruiter just said: "{state['user_command']}"

Update the requirements JSON to reflect this instruction (e.g. add/remove a
must-have, change minimum years, move something from nice-to-have to
must-have, etc). Keep everything else unchanged. Return STRICT JSON with the
same schema: role_title, min_years_experience, must_have, nice_to_have.
Return ONLY the JSON object."""
    response = llm.invoke(prompt)
    try:
        new_req = _extract_json(response.content)
    except Exception:
        new_req = current_req

    log = state.get("reasoning_log", []) + [
        f"Refinement #{state.get('refinement_count', 0) + 1}: applied instruction "
        f"'{state['user_command']}'. Requirements updated."
    ]
    msg = AIMessage(content=(
        f"Got it - updating requirements based on: \"{state['user_command']}\". "
        f"Re-ranking candidates now..."
    ))
    return {
        "requirements": new_req,
        "reasoning_log": log,
        "messages": [msg],
        "refinement_count": state.get("refinement_count", 0) + 1,
    }


def _diff_shortlists(old: list[Candidate], new: list[Candidate]) -> str:
    if not old:
        return ""
    old_order = {c["candidate_id"]: i for i, c in enumerate(old)}
    lines = []
    for i, c in enumerate(new[:5]):
        cid = c["candidate_id"]
        if cid not in old_order:
            lines.append(f"- {c.get('name')} ({cid}) is **new** to the top 5.")
        else:
            delta = old_order[cid] - i
            if delta > 0:
                lines.append(f"- {c.get('name')} ({cid}) moved up {delta} spot(s).")
            elif delta < 0:
                lines.append(f"- {c.get('name')} ({cid}) moved down {-delta} spot(s).")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Node: compare_node (Part B.1)
# ---------------------------------------------------------------------------

def compare_node(state: AgentState) -> dict:
    ids = state.get("resolved_candidate_ids", [])
    if len(ids) < 2:
        ids = [c["candidate_id"] for c in state.get("final_results", [])[:3]]
    result = compare_candidates.invoke({"candidate_ids": ids})
    lines = [f"**Comparing {', '.join(ids)}:**", ""]
    for cid, info in result.get("candidates", {}).items():
        lines.append(f"- **{cid}**: strengths={info.get('key_strengths')}, "
                      f"gaps={info.get('key_gaps')}, "
                      f"experience={info.get('years_experience')}y")
    lines.append("")
    lines.append(f"**Verdict:** {result.get('verdict', '')}")
    msg = AIMessage(content="\n".join(lines))
    log = state.get("reasoning_log", []) + [f"Compared candidates: {ids}."]
    return {"messages": [msg], "reasoning_log": log}


# ---------------------------------------------------------------------------
# Node: explain_node (Part B.1 - "Why did John rank higher than Jane?")
# ---------------------------------------------------------------------------

def explain_node(state: AgentState) -> dict:
    ids = state.get("resolved_candidate_ids", [])
    candidates_by_id = {c["candidate_id"]: c for c in state.get("final_results", [])}
    relevant = [candidates_by_id[i] for i in ids if i in candidates_by_id]
    if not relevant:
        relevant = state.get("final_results", [])[:3]

    llm = get_llm()
    detail_block = "\n\n".join(
        f"{c['candidate_id']} ({c.get('name')}): fit_score={c.get('fit_score')}, "
        f"strengths={c.get('strengths')}, gaps={c.get('gaps')}, "
        f"reasoning={c.get('reasoning')}"
        for c in relevant
    )
    prompt = f"""The recruiter asked: "{state['user_command']}"

Here is the scoring detail for the relevant candidate(s):
{detail_block}

Give a clear, specific 2-4 sentence explanation answering their question,
citing the concrete strengths/gaps that drove the score difference."""
    response = llm.invoke(prompt)
    msg = AIMessage(content=response.content)
    log = state.get("reasoning_log", []) + [f"Explained ranking for: {ids}."]
    return {"messages": [msg], "reasoning_log": log}


# ---------------------------------------------------------------------------
# Node: interview_questions_node
# ---------------------------------------------------------------------------

def interview_questions_node(state: AgentState) -> dict:
    ids = state.get("resolved_candidate_ids", [])
    if not ids:
        ids = [state["final_results"][0]["candidate_id"]] if state.get("final_results") else []
    all_msgs = []
    log = state.get("reasoning_log", [])
    for cid in ids:
        questions = generate_interview_questions.invoke({
            "candidate_id": cid,
            "requirements_json": json.dumps(state["requirements"]),
        })
        q_text = "\n".join(f"{i+1}. {q}" for i, q in enumerate(questions))
        all_msgs.append(f"**Interview questions for {cid}:**\n{q_text}")
        log.append(f"Generated {len(questions)} interview questions for {cid}.")
    msg = AIMessage(content="\n\n".join(all_msgs))
    return {"messages": [msg], "reasoning_log": log}


# ---------------------------------------------------------------------------
# Node: new_search_node (Part B - new natural-language query mid-conversation)
# ---------------------------------------------------------------------------

def new_search_node(state: AgentState) -> dict:
    # Treat the free-text command as an ad-hoc query layered onto existing
    # requirements (re-uses extract_requirements on a synthetic mini-JD).
    synthetic_jd = (
        f"{state['jd_text']}\n\nAdditional recruiter instruction: {state['user_command']}"
    )
    return {"jd_text": synthetic_jd}


# ---------------------------------------------------------------------------
# Graph assembly
# ---------------------------------------------------------------------------

def build_graph():
    graph = StateGraph(AgentState)

    graph.add_node("parse_jd", parse_jd_node)
    graph.add_node("extract_requirements", extract_requirements_node)
    graph.add_node("search_resumes", search_resumes_node)
    graph.add_node("rank_candidates", rank_candidates_node)
    graph.add_node("generate_report", generate_report_node)
    graph.add_node("human_feedback", human_feedback_node)
    graph.add_node("refine_requirements", refine_requirements_node)
    graph.add_node("compare", compare_node)
    graph.add_node("explain", explain_node)
    graph.add_node("interview", interview_questions_node)
    graph.add_node("new_search", new_search_node)

    graph.add_edge(START, "parse_jd")
    graph.add_edge("parse_jd", "extract_requirements")
    graph.add_edge("extract_requirements", "search_resumes")
    graph.add_edge("search_resumes", "rank_candidates")
    graph.add_edge("rank_candidates", "generate_report")
    graph.add_edge("generate_report", "human_feedback")

    graph.add_conditional_edges(
        "human_feedback",
        route_after_feedback,
        {
            "refine": "refine_requirements",
            "compare": "compare",
            "explain": "explain",
            "interview": "interview",
            "new_search": "new_search",
            "end": END,
        },
    )

    # Iterative refinement loops back through ranking + reporting so the
    # recruiter sees re-ranked results and an explanation of what changed.
    graph.add_edge("refine_requirements", "rank_candidates")
    # New natural-language search re-derives requirements then re-screens.
    graph.add_edge("new_search", "extract_requirements")

    # Side-conversation nodes return straight back into the feedback loop.
    graph.add_edge("compare", "human_feedback")
    graph.add_edge("explain", "human_feedback")
    graph.add_edge("interview", "human_feedback")

    checkpointer = MemorySaver()
    return graph.compile(checkpointer=checkpointer)


if __name__ == "__main__":
    # Smoke-test: just build the graph and print its structure.
    app = build_graph()
    print(app.get_graph().draw_mermaid())
