"""
Milestone 1 - File system tools.

These give the agent safe, sandboxed read/write access to the resume corpus
and to the reports it generates. All paths are resolved relative to the
project's data/ directory so the agent can never read or write outside the
sandbox.
"""

import os
from langchain_core.tools import tool

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESUME_DIR = os.path.join(BASE_DIR, "data", "resumes")
REPORT_DIR = os.path.join(BASE_DIR, "reports")
os.makedirs(REPORT_DIR, exist_ok=True)


def _safe_resume_path(candidate_id: str) -> str:
    candidate_id = candidate_id.strip().upper()
    if not candidate_id.startswith("CAND-"):
        candidate_id = f"CAND-{candidate_id}"
    path = os.path.join(RESUME_DIR, f"{candidate_id}.txt")
    real_path = os.path.realpath(path)
    if not real_path.startswith(os.path.realpath(RESUME_DIR)):
        raise ValueError("Invalid candidate id / path traversal blocked.")
    return real_path


@tool
def list_resumes() -> list[str]:
    """List all candidate IDs available in the resume corpus."""
    files = sorted(f for f in os.listdir(RESUME_DIR) if f.endswith(".txt"))
    return [os.path.splitext(f)[0] for f in files]


@tool
def read_resume(candidate_id: str) -> str:
    """Read the full raw text of a single resume by candidate ID (e.g. 'CAND-014')."""
    path = _safe_resume_path(candidate_id)
    if not os.path.exists(path):
        return f"ERROR: no resume found for candidate_id={candidate_id}"
    with open(path, "r") as f:
        return f.read()


@tool
def read_job_description(path: str = "") -> str:
    """Read the job description text. If no path given, reads the default
    sample JD at data/job_description.txt."""
    jd_path = path or os.path.join(BASE_DIR, "data", "job_description.txt")
    with open(jd_path, "r") as f:
        return f.read()


@tool
def write_report(filename: str, content: str) -> str:
    """Write a generated report (e.g. a markdown match report) to the
    reports/ directory and return the path it was written to."""
    safe_name = os.path.basename(filename)
    if not safe_name.endswith(".md") and not safe_name.endswith(".txt"):
        safe_name += ".md"
    path = os.path.join(REPORT_DIR, safe_name)
    with open(path, "w") as f:
        f.write(content)
    return path


FILESYSTEM_TOOLS = [list_resumes, read_resume, read_job_description, write_report]
