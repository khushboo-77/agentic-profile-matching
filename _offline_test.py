"""
Offline integration test (NOT part of the deliverable) - validates the full
LangGraph wiring, state transitions, and node logic using a fake LLM and a
fake vector store, so we can catch bugs without spending real OpenAI calls
or needing network access in this sandbox. Run with: python3 _offline_test.py
"""
import json
import random
import sys
import types
import uuid

import tools.agent_tools as agent_tools
import tools.rag_tool as rag_tool


class FakeResponse:
    def __init__(self, content):
        self.content = content


class FakeLLM:
    def invoke(self, prompt):
        p = prompt if isinstance(prompt, str) else str(prompt)
        if "extract structured requirements" in p:
            return FakeResponse(json.dumps({
                "role_title": "Senior Full Stack Engineer",
                "min_years_experience": 3,
                "must_have": ["React", "Node.js", "REST APIs", "SQL"],
                "nice_to_have": ["AWS", "Docker", "TypeScript"],
            }))
        if "deep-dive review" in p:
            score = random.randint(40, 95)
            return FakeResponse(json.dumps({
                "name": f"Candidate {random.randint(1,999)}",
                "years_experience": random.randint(1, 10),
                "fit_score": score,
                "strengths": ["React", "REST APIs"],
                "gaps": [] if score > 70 else ["AWS", "TypeScript"],
                "reasoning": f"Scored {score} based on must-have coverage.",
            }))
        if "comparing candidates" in p:
            return FakeResponse(json.dumps({
                "candidates": {
                    "CAND-001": {"key_strengths": ["React"], "key_gaps": ["AWS"], "years_experience": 4},
                    "CAND-002": {"key_strengths": ["Node.js"], "key_gaps": ["SQL"], "years_experience": 3},
                },
                "verdict": "CAND-001 is stronger on frontend depth; CAND-002 stronger on backend breadth.",
            }))
        if "interview screen" in p or "phone screen" in p:
            return FakeResponse(json.dumps([
                "Walk me through your most complex React component.",
                "How do you design a REST API for pagination?",
            ]))
        if "routing a recruiter" in p:
            if "compare" in p.lower() and "compare" in p:
                pass
            return FakeResponse(json.dumps({"intent": "refine", "candidate_ids": []}))
        if "Update the requirements JSON" in p:
            return FakeResponse(json.dumps({
                "role_title": "Senior Full Stack Engineer",
                "min_years_experience": 5,
                "must_have": ["React", "Node.js", "REST APIs", "SQL"],
                "nice_to_have": ["AWS", "Docker", "TypeScript"],
            }))
        if "suggest concrete" in p:
            return FakeResponse(json.dumps(["Build an AWS side project", "Learn TypeScript basics"]))
        return FakeResponse("This is a fake explanation referencing strengths and gaps.")


def fake_get_llm(temperature: float = 0.0):
    return FakeLLM()


class FakeVectorStore:
    def similarity_search_with_relevance_scores(self, query, k=10):
        import os
        from langchain_core.documents import Document
        resume_dir = rag_tool.RESUME_DIR
        files = sorted(f for f in os.listdir(resume_dir) if f.endswith(".txt"))[:k]
        out = []
        for f in files:
            cid = f.replace(".txt", "")
            with open(os.path.join(resume_dir, f)) as fh:
                text = fh.read()
            out.append((Document(page_content=text, metadata={"candidate_id": cid}), random.random()))
        return out


def fake_get_vector_store(force_rebuild=False):
    return FakeVectorStore()


agent_tools.get_llm = fake_get_llm
rag_tool.get_vector_store = fake_get_vector_store

# matching_agent imported get_llm by reference at import time, so patch there too
import matching_agent
matching_agent.get_llm = fake_get_llm

from langgraph.types import Command

app = matching_agent.build_graph()
config = {"configurable": {"thread_id": str(uuid.uuid4())}}

state = matching_agent.initial_state("")

print("=== Running rounds 1-3 ===")
interrupt_payload = None
for event in app.stream(state, config=config, stream_mode="updates"):
    if "__interrupt__" in event:
        interrupt_payload = event["__interrupt__"][0].value
        continue
    for node, update in event.items():
        print(f"-- node: {node} -- keys: {list(update.keys()) if isinstance(update, dict) else update}")

assert interrupt_payload is not None, "Expected graph to pause at human_feedback"
print("\nInterrupt payload prompt:", interrupt_payload["prompt"])
print("Shortlist size at interrupt:", len(interrupt_payload["shortlist"]))

print("\n=== Simulating: refine requirements ===")
for event in app.stream(Command(resume="only show candidates with 5+ years experience"),
                         config=config, stream_mode="updates"):
    if "__interrupt__" in event:
        interrupt_payload = event["__interrupt__"][0].value
        continue
    for node, update in event.items():
        print(f"-- node: {node} -- keys: {list(update.keys()) if isinstance(update, dict) else update}")

print("\n=== Simulating: compare (forced intent via patch) ===")
# Force a 'compare' intent for this turn to exercise that branch
orig_classify = matching_agent._classify_intent
matching_agent._classify_intent = lambda text, state: {"intent": "compare", "candidate_ids": ["CAND-001", "CAND-002"]}
for event in app.stream(Command(resume="compare CAND-001 and CAND-002"),
                         config=config, stream_mode="updates"):
    if "__interrupt__" in event:
        interrupt_payload = event["__interrupt__"][0].value
        continue
    for node, update in event.items():
        print(f"-- node: {node} -- keys: {list(update.keys()) if isinstance(update, dict) else update}")
        if isinstance(update, dict):
            for m in update.get("messages", []) or []:
                if getattr(m, "type", "") == "ai":
                    print("   AI:", m.content[:200])

print("\n=== Simulating: explain ===")
matching_agent._classify_intent = lambda text, state: {"intent": "explain", "candidate_ids": ["CAND-001", "CAND-002"]}
for event in app.stream(Command(resume="why did CAND-001 rank higher than CAND-002?"),
                         config=config, stream_mode="updates"):
    if "__interrupt__" in event:
        interrupt_payload = event["__interrupt__"][0].value
        continue
    for node, update in event.items():
        if isinstance(update, dict):
            for m in update.get("messages", []) or []:
                if getattr(m, "type", "") == "ai":
                    print("   AI:", m.content[:200])

print("\n=== Simulating: interview questions ===")
matching_agent._classify_intent = lambda text, state: {"intent": "interview", "candidate_ids": ["CAND-001"]}
for event in app.stream(Command(resume="give me interview questions for CAND-001"),
                         config=config, stream_mode="updates"):
    if "__interrupt__" in event:
        interrupt_payload = event["__interrupt__"][0].value
        continue
    for node, update in event.items():
        if isinstance(update, dict):
            for m in update.get("messages", []) or []:
                if getattr(m, "type", "") == "ai":
                    print("   AI:", m.content[:300])

matching_agent._classify_intent = orig_classify

print("\n=== Simulating: end ===")
matching_agent._classify_intent = lambda text, state: {"intent": "end", "candidate_ids": []}
final_state = None
for event in app.stream(Command(resume="exit"), config=config, stream_mode="updates"):
    print(event)

print("\nALL OFFLINE INTEGRATION CHECKS PASSED")
