"""
graph.py — LangGraph Orchestrator
-----------------------------------
Defines the multi-agent state graph.

Flow:
  START → orchestrate → research → review_research → write → email → END

The review_research node checks if notes are sufficient.
If not, it loops back to research for another pass (max 2 retries).
"""

from typing import TypedDict, Literal
from langgraph.graph import StateGraph, END, START
from langchain_groq import ChatGroq
from langchain_core.messages import HumanMessage, SystemMessage

from agents.research_agent import run_research
from agents.writer_agent import run_writer
from agents.email_agent import send_email


# ── State schema ────────────────────────────────────────────────────────────

class AgentState(TypedDict):
    topic: str                # Original user topic
    research_notes: str       # Output from Research Agent
    report: str               # Output from Writer Agent
    email_result: dict        # Output from Email Agent
    research_retries: int     # How many times we've looped research
    status_log: list[str]     # Human-readable log of what's happening
    send_email_flag: bool     # Whether to actually send email


# ── Node functions ───────────────────────────────────────────────────────────

def orchestrate_node(state: AgentState) -> AgentState:
    """Entry node — logs the task start."""
    log = state.get("status_log", [])
    log.append(f"Orchestrator received topic: '{state['topic']}'")
    log.append("Dispatching Research Agent...")
    return {**state, "status_log": log, "research_retries": 0}


def research_node(state: AgentState, llm: ChatGroq) -> AgentState:
    """Run the Research Agent."""
    log = state.get("status_log", [])
    retry = state.get("research_retries", 0)
    if retry > 0:
        log.append(f"Re-running Research Agent (attempt {retry + 1})...")
    else:
        log.append("Research Agent started — searching the web...")

    notes = run_research(llm, state["topic"])
    # Handle if notes is a list (should be a string)
    if isinstance(notes, list):
        notes_str = "\n".join(str(n) for n in notes)
    else:
        notes_str = str(notes)
    log.append(f"Research Agent complete — collected {len(notes_str.split())} words of notes.")
    return {**state, "research_notes": notes_str, "status_log": log}


def review_research_node(state: AgentState, llm: ChatGroq) -> AgentState:
    """
    Quality gate: check if the research notes are sufficient.
    Uses LLM to judge quality. Returns a 'quality_ok' flag in state.
    """
    log = state.get("status_log", [])
    notes = state.get("research_notes", "")
    retries = state.get("research_retries", 0)

    # Hard limits: if notes are very short, force retry (up to 2 times)
    if len(notes.split()) < 150 and retries < 2:
        log.append("Research notes too thin — looping back for more research.")
        return {**state, "status_log": log, "research_retries": retries + 1, "quality_ok": False}

    # LLM quality check
    messages = [
        SystemMessage(content=(
            "You are a quality checker. Given research notes, decide if they are "
            "sufficient to write a good report. Reply with only 'SUFFICIENT' or 'INSUFFICIENT'."
        )),
        HumanMessage(content=f"Are these research notes sufficient?\n\n{notes[:2000]}")
    ]
    response = llm.invoke(messages)
    quality_ok = "SUFFICIENT" in response.content.upper()

    if not quality_ok and retries < 2:
        log.append("Quality check: notes insufficient — retrying research.")
        return {**state, "status_log": log, "research_retries": retries + 1, "quality_ok": False}

    log.append("Quality check passed — handing off to Writer Agent.")
    return {**state, "status_log": log, "quality_ok": True}


def writer_node(state: AgentState, llm: ChatGroq) -> AgentState:
    """Run the Writer Agent."""
    log = state.get("status_log", [])
    log.append("Writer Agent started — composing report...")
    report = run_writer(llm, state["topic"], state["research_notes"])
    log.append(f"Writer Agent complete — report is {len(report.split())} words.")
    return {**state, "report": report, "status_log": log}


def email_node(state: AgentState) -> AgentState:
    """Run the Email Agent."""
    log = state.get("status_log", [])

    if not state.get("send_email_flag", True):
        log.append("Email skipped (send_email_flag=False).")
        return {**state, "email_result": {"success": False, "message": "Email skipped by user."}, "status_log": log}

    log.append("Email Agent started — sending report...")
    result = send_email(state["report"], state["topic"])

    if result["success"]:
        log.append(f"Email Agent complete — {result['message']}")
    else:
        log.append(f"Email Agent warning — {result['message']}")

    return {**state, "email_result": result, "status_log": log}


# ── Routing function ─────────────────────────────────────────────────────────

def should_retry_research(state: AgentState) -> Literal["research", "write"]:
    """Conditional edge: retry research or proceed to writing."""
    if not state.get("quality_ok", True):
        return "research"
    return "write"


# ── Graph builder ────────────────────────────────────────────────────────────

def build_graph(groq_api_key: str) -> object:
    """Build and compile the LangGraph state graph."""

    # Initialise LLM (Groq — free)
    llm = ChatGroq(
        model="llama-3.3-70b-versatile",   # Updated to latest supported model
        temperature=0.3,
        api_key=groq_api_key,
    )

    # Bind LLM into node functions
    def _research(state):  return research_node(state, llm)
    def _review(state):    return review_research_node(state, llm)
    def _write(state):     return writer_node(state, llm)

    graph = StateGraph(AgentState)

    # Add nodes
    graph.add_node("orchestrate", orchestrate_node)
    graph.add_node("research",    _research)
    graph.add_node("review",      _review)
    graph.add_node("write",       _write)
    graph.add_node("email",       email_node)

    # Add edges
    graph.add_edge(START,          "orchestrate")
    graph.add_edge("orchestrate",  "research")
    graph.add_edge("research",     "review")
    graph.add_conditional_edges("review", should_retry_research, {
        "research": "research",
        "write":    "write",
    })
    graph.add_edge("write", "email")
    graph.add_edge("email", END)

    return graph.compile()


# ── Direct runner (for CLI use) ───────────────────────────────────────────────

def run_pipeline(topic: str, send_email_flag: bool = True) -> AgentState:
    """
    Run the full pipeline for a given topic.
    Returns the final state dict.
    """
    import os
    from dotenv import load_dotenv
    load_dotenv()

    groq_api_key = os.getenv("GROQ_API_KEY")
    if not groq_api_key:
        raise ValueError("GROQ_API_KEY not found in environment. Check your .env file.")

    app = build_graph(groq_api_key)

    initial_state: AgentState = {
        "topic":            topic,
        "research_notes":   "",
        "report":           "",
        "email_result":     {},
        "research_retries": 0,
        "status_log":       [],
        "send_email_flag":  send_email_flag,
    }

    final_state = app.invoke(initial_state)
    return final_state


# ── CLI entry point ───────────────────────────────────────────────────────────

if __name__ == "__main__":
    import sys

    topic = " ".join(sys.argv[1:]) if len(sys.argv) > 1 else "Latest trends in AI agents 2025"
    print(f"\nRunning pipeline for: {topic}\n{'='*60}")

    result = run_pipeline(topic, send_email_flag=True)

    print("\n" + "="*60)
    print("STATUS LOG:")
    for entry in result["status_log"]:
        print(f"  • {entry}")

    print("\nREPORT PREVIEW (first 500 chars):")
    print(result["report"][:500] + "...")

    print(f"\nEMAIL: {result['email_result']}")
