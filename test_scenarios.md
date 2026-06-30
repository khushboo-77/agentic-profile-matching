# Test Scenarios - Agentic Profile Matching

These are the 5+ conversation flows used to validate the agent and to script
the demo video. Each scenario states the setup, the turns, which graph
nodes/intent route they exercise, and what to look for in the output.

All scenarios assume the default sample JD (`data/job_description.txt` -
NimbusCart Senior Full Stack Engineer, React + Node.js, 3+ years) and the
100-resume synthetic pool in `data/resumes/`, unless stated otherwise.

Run any of them with:
```
export OPENAI_API_KEY=sk-...
python chat_cli.py
```

---

## Scenario 1 - Cold start through the three screening rounds

**Goal:** verify the autonomous part of the graph (no human input yet) runs
parse_jd -> extract_requirements -> search_resumes -> rank_candidates ->
generate_report correctly, then pauses for feedback.

**Turns:**
1. Start `python chat_cli.py` with no flags.

**Expected behavior:**
- Agent prints the parsed must-have / nice-to-have / min-years breakdown.
- Agent prints "Round 1 - Initial Screen: searched 100 resumes ... top 10".
- Agent prints "Round 2 - Deep Analysis complete" with a ranked top-5 list and
  fit scores.
- Agent prints "Round 3 - Final Report ready" with recommendation labels
  (Strong Hire / Hire / Borderline / No Hire) and a saved report path under
  `reports/`.
- Agent pauses with `You>` prompt waiting for input.

**Validates:** Part A graph workflow, Part C multi-round screening, report
generation + file output.

---

## Scenario 2 - Natural language refinement ("Find me candidates with React
and 3+ years experience" style query, then tightened further)

**Turns:**
1. `only show candidates with 5+ years of experience`
2. `actually also require AWS experience`

**Expected behavior:**
- Turn 1 routes to `refine_requirements` -> re-runs `rank_candidates` ->
  `generate_report`. The new report shows a "What changed since the last
  ranking" section (candidates moving up/down or dropping out).
- Turn 2 does the same again, layering AWS onto the must-have/nice-to-have
  list and re-ranking again.
- `requirements` in state visibly changes (`min_years_experience` becomes 5,
  `AWS` appears in `must_have` or `nice_to_have`).

**Validates:** Part B.2 Iterative Refinement (re-ranks + explains changes).

---

## Scenario 3 - Compare candidates side by side

**Turns:**
1. `Compare the top 3 matches side by side`

**Expected behavior:**
- Routes to `compare` node, calls `compare_candidates` tool on the top 3
  `candidate_id`s from the current shortlist.
- Output: per-candidate strengths/gaps/years, plus a verdict sentence
  explaining who is stronger and for what kind of role.
- Graph returns to `human_feedback` afterward (conversation continues, no
  re-ranking triggered).

**Validates:** Part B.1 conversational query "Compare the top 3 matches side
by side"; `compare_candidates` tool.

---

## Scenario 4 - Explainability ("Why did X rank higher than Y?")

**Turns:**
1. `Why did <top candidate name> rank higher than <another candidate name>?`
   (use real names printed in the Round 2/3 output from your run)

**Expected behavior:**
- Routes to `explain` node. The intent classifier resolves the two names to
  `candidate_id`s from the current shortlist.
- Agent answers citing the actual recorded `strengths`/`gaps`/`reasoning`
  fields from Round 2 deep analysis for both candidates (not a generic
  answer) - e.g. "X scored higher primarily because of direct AWS and
  TypeScript experience, which Y's resume does not show."

**Validates:** Part B.1 "Why did John rank higher than Jane?"; explainability
relies on the reasoning captured during Round 2, not a fresh re-read.

---

## Scenario 5 - Interview questions for a borderline candidate

**Turns:**
1. `Give me interview questions for the borderline candidate` OR
   `Generate interview questions for <candidate name>`

**Expected behavior:**
- Routes to `interview` node, calls `generate_interview_questions` tool.
- Returns 5-8 targeted questions: some verifying core skill depth, some
  probing the specific gaps recorded for that candidate, 1-2 behavioral, 1
  about a specific resume project.

**Validates:** `generate_interview_questions` tool; Part C explainability
(improvement suggestions / borderline-candidate handling pairs naturally with
this).

---

## Scenario 6 - New natural-language search mid-conversation (role pivot)

**Turns:**
1. `Actually, let's also look for someone who could be a strong DevOps
   generalist with Kubernetes and Terraform experience`

**Expected behavior:**
- Routes to `new_search`, which layers the instruction onto the JD text and
  re-runs `extract_requirements` -> `search_resumes` -> `rank_candidates` ->
  `generate_report`, producing a fresh Round 1-3 pass reflecting the pivoted
  query.
- Demonstrates the agent isn't locked into the original JD; it can pursue an
  ad hoc natural-language request mid-session.

**Validates:** Part B.1 free-form natural language query handling beyond the
three canned examples in the brief.

---

## Scenario 7 - Ending the session

**Turns:**
1. `exit` (or `quit`, `bye`, `stop`)

**Expected behavior:**
- Intent classifies as `end`, conditional edge routes `human_feedback -> END`.
- CLI prints "Session ended. Reports saved under reports/." and exits
  cleanly. The LangGraph thread checkpoint (in-memory) is discarded.

**Validates:** graceful termination of the human-feedback loop.

---

## Offline smoke test (no API key / no cost)

`_offline_test.py` exercises the entire graph - all 7 scenarios' routing
paths (refine, compare, explain, interview, new_search, end) - using a mocked
LLM and a mocked vector store, so the wiring can be verified for free before
recording the demo with a real `OPENAI_API_KEY`:

```
python3 _offline_test.py
```

It should print `ALL OFFLINE INTEGRATION CHECKS PASSED` with no exceptions.
