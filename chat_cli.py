"""
chat_cli.py
===========

Interactive CLI for the Agentic Profile Matching system.

Usage:
    export OPENAI_API_KEY=sk-...
    python chat_cli.py
    python chat_cli.py --jd data/job_description.txt
    python chat_cli.py --log chat_logs/my_session.txt   # also save transcript

The CLI drives matching_agent.build_graph() using LangGraph's interrupt/resume
pattern: the graph runs autonomously through parse_jd -> extract_requirements
-> search_resumes -> rank_candidates -> generate_report (rounds 1-3), then
pauses at human_feedback waiting for the recruiter's next message. Every
AIMessage emitted along the way is streamed to the terminal as it happens,
so you can see the agent's reasoning step by step.
"""

import argparse
import os
import sys
import uuid

from langgraph.types import Command
from rich.console import Console
from rich.markdown import Markdown
from rich.panel import Panel

from matching_agent import build_graph, initial_state

console = Console()


def print_ai_message(content: str):
    console.print(Panel(Markdown(content), title="[bold cyan]Agent[/bold cyan]",
                         border_style="cyan", expand=False))


def stream_until_interrupt(app, inputs_or_command, config, log_file=None):
    """Stream graph execution, printing any AIMessages emitted, until the
    graph either pauses on an interrupt() or finishes (END)."""
    interrupt_payload = None
    for event in app.stream(inputs_or_command, config=config, stream_mode="updates"):
        if "__interrupt__" in event:
            interrupt_payload = event["__interrupt__"][0].value
            continue
        for node_name, node_update in event.items():
            if not isinstance(node_update, dict):
                continue
            for msg in node_update.get("messages", []) or []:
                role = getattr(msg, "type", "")
                content = getattr(msg, "content", None)
                if role == "ai" and content:
                    print_ai_message(content)
                    if log_file:
                        log_file.write(f"\n[AGENT]\n{content}\n")
    return interrupt_payload


def main():
    parser = argparse.ArgumentParser(description="Agentic Profile Matching CLI")
    parser.add_argument("--jd", default="", help="Path to a job description .txt file")
    parser.add_argument("--log", default="", help="Optional path to save a transcript")
    args = parser.parse_args()

    if not os.environ.get("OPENAI_API_KEY"):
        console.print("[bold red]ERROR:[/bold red] OPENAI_API_KEY is not set. "
                       "Run `export OPENAI_API_KEY=sk-...` first.")
        sys.exit(1)

    jd_text = ""
    if args.jd:
        with open(args.jd, "r") as f:
            jd_text = f.read()

    log_file = open(args.log, "w") if args.log else None

    console.rule("[bold green]Agentic Profile Matching[/bold green]")
    console.print(
        "Loading default sample job description (NimbusCart - Senior Full "
        "Stack Engineer) unless --jd was passed.\n"
        if not jd_text else f"Loaded JD from {args.jd}\n"
    )

    app = build_graph()
    thread_id = str(uuid.uuid4())
    config = {"configurable": {"thread_id": thread_id}}

    state = initial_state(jd_text)
    interrupt_payload = stream_until_interrupt(app, state, config, log_file)

    while interrupt_payload is not None:
        prompt_text = interrupt_payload.get("prompt", "What would you like to do next?")
        console.print(f"\n[bold yellow]{prompt_text}[/bold yellow]")
        console.print(
            "[dim]Examples: 'compare the top 3', 'why did <name> rank higher "
            "than <name>?', 'only show candidates with 5+ years', "
            "'give me interview questions for <name>', 'exit'[/dim]"
        )
        try:
            user_text = console.input("[bold magenta]You> [/bold magenta]")
        except (EOFError, KeyboardInterrupt):
            user_text = "exit"

        if log_file:
            log_file.write(f"\n[USER]\n{user_text}\n")

        if user_text.strip().lower() in {"exit", "quit", "bye", "stop"}:
            user_text = "exit, end the session"

        interrupt_payload = stream_until_interrupt(
            app, Command(resume=user_text), config, log_file
        )

    console.print("\n[bold green]Session ended. Reports saved under reports/.[/bold green]")
    if log_file:
        log_file.close()


if __name__ == "__main__":
    main()
