# Agentic Profile Matching

A LangGraph agent that screens resumes against a job description through
three rounds (RAG-based initial screen -> deep ranked analysis -> final
hire/no-hire recommendation), then drops into an interactive natural-language
loop where a recruiter can compare candidates, ask "why did X rank higher
than Y?", refine requirements on the fly, or request interview questions.

## Project structure

```
matching_agent.py          # the LangGraph agent (state, nodes, graph)
chat_cli.py                 # CLI chat interface (run this)
tools/
  filesystem_tools.py        # Milestone 1: list/read resumes, write reports
  rag_tool.py                 # Milestone 2: FAISS RAG search over resumes
  agent_tools.py               # extract_requirements, compare_candidates,
                                 # generate_interview_questions
data/
  job_description.txt          # sample JD (NimbusCart - Senior Full Stack Eng)
  resumes/                      # 100 synthetic candidate resumes
generate_synthetic_data.py    # regenerates the 100 resumes deterministically
diagrams/
  state_machine.png / .svg       # rendered state-machine diagram
  state_machine.dot               # graphviz source
  state_machine.mmd                # mermaid source (auto-exported from the graph)
test_scenarios.md             # 7 documented conversation flows (>= 5 required)
_offline_test.py              # free smoke test, no API key needed
reports/                      # generated match reports land here (gitignored)
requirements.txt
.env.example
```

## Setup

```bash
python3 -m venv venv && source venv/bin/activate     # optional but recommended
pip install -r requirements.txt

cp .env.example .env
# edit .env and set OPENAI_API_KEY=sk-...
export OPENAI_API_KEY=sk-...        # or `source .env` / use python-dotenv
```

Resumes are already generated and committed under `data/resumes/`. To
regenerate them (deterministic, seeded - same 100 resumes every time):

```bash
python3 generate_synthetic_data.py
```

## Running it

```bash
python chat_cli.py
# or point at a different JD:
python chat_cli.py --jd path/to/other_jd.txt
# save a transcript while you go (handy for the demo video / grading):
python chat_cli.py --log chat_logs/session_1.txt
```

The first run will build a FAISS index over the 100 resumes (cached to
`data/faiss_index/`), then automatically run through the three screening
rounds, then hand control to you at a `You>` prompt. Try things like:

- `Find me candidates with React and 3+ years experience` (this is already
  the default JD's ask, but you can re-state/narrow it)
- `Compare the top 3 matches side by side`
- `Why did <name> rank higher than <name>?`
- `Only show candidates with 5+ years of experience`
- `Give me interview questions for <name>`
- `exit`

See **`test_scenarios.md`** for 7 fully worked conversation flows with
expected behavior - use these as your demo video script.

### Free smoke test (no API key, no cost)

```bash
python3 _offline_test.py
```

This drives the entire graph - every routing branch (refine / compare /
explain / interview / new_search / end) - using a mocked LLM and mocked
vector store, so you can verify the wiring is intact before burning real API
calls. Should print `ALL OFFLINE INTEGRATION CHECKS PASSED`.

## Architecture

### Agent state (`AgentState` in `matching_agent.py`)

- `messages` - full conversation history (LangGraph `add_messages` reducer)
- `jd_text`, `requirements` - the job description and its parsed structured
  form (must-have / nice-to-have / min years / role title)
- `candidate_pool` - Round 1 RAG hits (~10 of 100)
- `shortlist` - Round 2 deep-analyzed & ranked candidates (scores, strengths,
  gaps, reasoning)
- `previous_shortlist` - kept around so refinements can show "what changed"
- `final_results` - Round 3 candidates with recommendation band + improvement
  suggestions for borderline cases
- `reasoning_log` - append-only audit trail of every step the agent took
  (this is what powers the "why did X rank higher" explanations - the agent
  explains from what it actually recorded, not a fresh guess)
- `next_action`, `resolved_candidate_ids` - output of the intent router that
  decides where `human_feedback` sends control next

### Graph (see `diagrams/state_machine.png`)

```
START -> parse_jd -> extract_requirements -> search_resumes (Round 1)
      -> rank_candidates (Round 2) -> generate_report (Round 3)
      -> human_feedback  <-- interrupt(), pauses for the recruiter
```

From `human_feedback`, a conditional edge routes on the classified intent:

| intent       | destination            | then                                   |
|--------------|-------------------------|------------------------------------------|
| `refine`     | `refine_requirements`   | -> `rank_candidates` -> `generate_report` -> back to `human_feedback` (re-ranks + reports what changed) |
| `compare`    | `compare`               | -> back to `human_feedback` |
| `explain`    | `explain`                | -> back to `human_feedback` |
| `interview`  | `interview`               | -> back to `human_feedback` |
| `new_search` | `new_search`               | -> `extract_requirements` (full re-screen for a pivoted query) |
| `end`        | `END`                       | session over |

`human_feedback` is implemented with LangGraph's `interrupt()` /
`Command(resume=...)` pattern and a `MemorySaver` checkpointer, which is the
idiomatic way to do human-in-the-loop in current LangGraph (rather than a
plain blocking `input()` call inside a node) - the graph genuinely pauses and
can be resumed across turns by thread id.

### Tools

- **Milestone 1 (file system):** `list_resumes`, `read_resume`,
  `read_job_description`, `write_report` - all sandboxed to `data/` and
  `reports/` with path-traversal protection.
- **Milestone 2 (RAG):** `search_resumes(query, k)` - FAISS index over all
  100 resumes using `text-embedding-3-small`, cached to disk after first
  build.
- **New tools (Part A):**
  - `extract_requirements(jd)` - LLM-parsed must-have vs nice-to-have JSON.
  - `compare_candidates(candidate_ids)` - head-to-head structured comparison.
  - `generate_interview_questions(candidate_id)` - targeted screening
    questions mixing skill-verification, gap-probing, behavioral, and
    project-specific questions.

### Multi-round screening (Part C)

Mapped directly onto the three required graph nodes so there's one
consistent pipeline rather than a parallel system:
- **Round 1 / `search_resumes`:** RAG narrows the full pool (100) to the top
  10 by semantic relevance to the role.
- **Round 2 / `rank_candidates`:** each of the 10 gets a full LLM deep-dive
  against the structured requirements - fit score, strengths, gaps, and a
  written rationale (this rationale is what later powers explainability).
- **Round 3 / `generate_report`:** scores are banded into Strong Hire / Hire
  / Borderline / No Hire, borderline candidates get concrete improvement
  suggestions, and a markdown report is written to `reports/`.

### Explainability (Part C)

Every Round-2 score is stored with its `reasoning`, `strengths`, and `gaps`.
The `explain` node never re-derives an answer from scratch - it quotes the
actual recorded reasoning for the specific candidates the recruiter asks
about, so "why did X beat Y" answers are grounded and reproducible rather
than re-rationalized after the fact.

## Regenerating the state machine diagram

```bash
cd diagrams
dot -Tpng state_machine.dot -o state_machine.png
dot -Tsvg state_machine.dot -o state_machine.svg
```

(`diagrams/state_machine.mmd` is the raw mermaid export straight from
`app.get_graph().draw_mermaid()` if you'd rather paste it into a mermaid
live editor.)

## Submission checklist

- [x] `matching_agent.py` - LangGraph implementation
- [x] State machine diagram - `diagrams/state_machine.png`
- [x] Chat interface - `chat_cli.py` (CLI)
- [x] 5+ test scenarios - `test_scenarios.md` (7 included)
- [ ] **Demo video (5-6 min)** - record yourself running `chat_cli.py`
      through Scenarios 1, 2, 3, 4 (and a couple more if time allows) from
      `test_scenarios.md`, narrating what each round/node is doing as it
      streams. Tools like OBS Studio, QuickTime (Mac), or the Windows Game
      Bar work well for terminal screen capture.
- [ ] **GitHub link** - push this directory as a repo:
  ```bash
  git init
  git add .
  git commit -m "Agentic Profile Matching - LangGraph agent"
  git branch -M main
  git remote add origin <your-empty-github-repo-url>
  git push -u origin main
  ```
  Double-check `.env` is NOT committed (it's gitignored) before pushing.

## Notes / known limitations

- The synthetic resume pool (`generate_synthetic_data.py`) is template-based
  and seeded for reproducibility - swap in real resumes by dropping `.txt`
  files into `data/resumes/` (one resume per file, plain text) and deleting
  `data/faiss_index/` so it rebuilds.
- Intent classification (`refine` vs `compare` vs `explain` vs ...) is itself
  an LLM call, so very ambiguous phrasing can occasionally be misrouted -
  the conversation continues either way since `human_feedback` is re-entered
  after every action.
- This was built and validated in a sandboxed environment without outbound
  access to `api.openai.com`, so the full graph logic was verified with
  `_offline_test.py` (mocked LLM/embeddings, exercises every routing branch)
  rather than a live OpenAI run. Run `_offline_test.py` first if you hit any
  issues, then layer in your real API key.
