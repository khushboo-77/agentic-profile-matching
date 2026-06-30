"""
Part A - Additional agent tools.

extract_requirements   - parses a JD into structured must-have / nice-to-have
                          requirements.
compare_candidates     - head-to-head comparison of 2+ candidates.
generate_interview_questions - produces targeted screening questions for one
                          candidate based on their resume + the JD requirements.

These tools call the LLM directly (rather than being pure-python) because the
underlying task is itself a language-understanding task. Each is wrapped as a
LangChain @tool so the agent (and the LangGraph nodes) can invoke them
uniformly, and each also returns clean structured data that the rest of the
graph relies on.
"""

import json
import os
from langchain_core.tools import tool
from langchain_openai import ChatOpenAI
from tools.filesystem_tools import read_resume

_llm = None


def get_llm(temperature: float = 0.0) -> ChatOpenAI:
    global _llm
    model_name = os.environ.get("MATCHING_AGENT_MODEL", "gpt-4o")
    return ChatOpenAI(model=model_name, temperature=temperature)


def _extract_json(text: str) -> dict:
    """Best-effort extraction of a JSON object from an LLM response that may
    be wrapped in markdown code fences."""
    text = text.strip()
    if text.startswith("```"):
        text = text.strip("`")
        if text.startswith("json"):
            text = text[4:]
    text = text.strip()
    start = text.find("{")
    end = text.rfind("}")
    if start != -1 and end != -1:
        text = text[start:end + 1]
    return json.loads(text)


@tool
def extract_requirements(jd: str) -> dict:
    """Parse a job description into structured requirements: must-have
    skills/qualifications vs nice-to-have, minimum years of experience, and
    the role title. Returns a dict with keys: role_title, min_years_experience,
    must_have (list[str]), nice_to_have (list[str])."""
    llm = get_llm()
    prompt = f"""You are a technical recruiter. Read the job description below and
extract structured requirements as STRICT JSON with this exact schema:

{{
  "role_title": "<string>",
  "min_years_experience": <integer>,
  "must_have": ["<requirement 1>", "<requirement 2>", ...],
  "nice_to_have": ["<requirement 1>", "<requirement 2>", ...]
}}

Rules:
- must_have should be hard requirements explicitly called out as required.
- nice_to_have should be bonus/preferred skills.
- Keep each requirement short (a skill or qualification phrase, not a sentence).
- Return ONLY the JSON object, no commentary, no markdown fences.

JOB DESCRIPTION:
{jd}
"""
    response = llm.invoke(prompt)
    try:
        return _extract_json(response.content)
    except Exception:
        return {
            "role_title": "Unknown",
            "min_years_experience": 0,
            "must_have": [],
            "nice_to_have": [],
            "parse_error": response.content,
        }


@tool
def compare_candidates(candidate_ids: list[str]) -> dict:
    """Produce a head-to-head comparison of 2 or more candidates (by
    candidate_id) across skills, experience, and overall fit. Returns a dict
    with a comparison table (per-candidate breakdown) and a short verdict."""
    llm = get_llm()
    resumes = {}
    for cid in candidate_ids:
        resumes[cid] = read_resume.invoke({"candidate_id": cid})

    resume_block = "\n\n".join(
        f"=== {cid} ===\n{text}" for cid, text in resumes.items()
    )
    prompt = f"""You are a technical recruiter comparing candidates head-to-head.

{resume_block}

Return STRICT JSON with this schema:
{{
  "candidates": {{
    "<candidate_id>": {{
      "key_strengths": ["...", "..."],
      "key_gaps": ["...", "..."],
      "years_experience": <number>
    }}
  }},
  "verdict": "<2-3 sentence comparison summary explaining who is stronger and why, and for what kind of role each would be a better fit>"
}}
Return ONLY the JSON object.
"""
    response = llm.invoke(prompt)
    try:
        return _extract_json(response.content)
    except Exception:
        return {"candidates": {}, "verdict": response.content}


@tool
def generate_interview_questions(candidate_id: str, requirements_json: str = "") -> list[str]:
    """Generate 5-8 targeted technical screening questions for a candidate,
    based on their resume and (optionally) the structured job requirements
    JSON. Useful for borderline candidates to probe specific gaps."""
    llm = get_llm()
    resume_text = read_resume.invoke({"candidate_id": candidate_id})
    req_block = f"\nJOB REQUIREMENTS (JSON):\n{requirements_json}\n" if requirements_json else ""
    prompt = f"""You are preparing a technical phone screen for this candidate.

CANDIDATE RESUME:
{resume_text}
{req_block}
Generate 5-8 specific, targeted interview screening questions. Mix:
- 2-3 questions verifying depth on their claimed core skills
- 1-2 questions probing any apparent gaps vs the job requirements
- 1-2 behavioral/role-fit questions
- 1 question about a specific project from their resume

Return ONLY a JSON array of question strings, no commentary.
"""
    response = llm.invoke(prompt)
    try:
        text = response.content.strip()
        if text.startswith("```"):
            text = text.strip("`")
            if text.startswith("json"):
                text = text[4:]
        start = text.find("[")
        end = text.rfind("]")
        text = text[start:end + 1]
        return json.loads(text)
    except Exception:
        return [response.content]


AGENT_TOOLS = [extract_requirements, compare_candidates, generate_interview_questions]
