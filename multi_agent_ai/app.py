"""
app.py — Streamlit UI for Multi-Agent AI Research System
---------------------------------------------------------
Run with:  streamlit run app.py
"""

import os
import time
import streamlit as st
from dotenv import load_dotenv
from langchain_groq import ChatGroq

load_dotenv()

# ── Page config ──────────────────────────────────────────────────────────────

st.set_page_config(
    page_title="Multi-Agent AI Research",
    page_icon="🤖",
    layout="wide",
)

# ── Sidebar — API key inputs ──────────────────────────────────────────────────

with st.sidebar:
    st.title("🔑 API Keys")
    st.caption("Keys are used only in your session and never stored.")

    groq_key   = st.text_input("Groq API Key (free)",   value=os.getenv("GROQ_API_KEY", ""),   type="password", help="Get free key at console.groq.com")
    tavily_key = st.text_input("Tavily API Key (free)", value=os.getenv("TAVILY_API_KEY", ""), type="password", help="Get free key at app.tavily.com")

    st.divider()
    st.subheader("📧 Email Settings")
    st.caption("Optional — leave blank to skip email and just view report here.")

    email_from  = st.text_input("Your Gmail address",    value=os.getenv("EMAIL_FROM", ""))
    email_pass  = st.text_input("Gmail App Password",    value=os.getenv("EMAIL_APP_PASSWORD", ""), type="password",
                                 help="Enable 2FA → Google Account → Security → App Passwords")
    email_to    = st.text_input("Send report to (email)", value=os.getenv("EMAIL_TO", ""))
    send_email  = st.toggle("Send email when done", value=bool(email_from and email_pass and email_to))

    st.divider()
    st.caption("💡 **Free stack:** Groq + Tavily + Gmail = $0/month")
    st.markdown("[Get Groq key](https://console.groq.com) · [Get Tavily key](https://app.tavily.com)")


# ── Inject keys into env for this session ─────────────────────────────────────

if groq_key:
    os.environ["GROQ_API_KEY"]       = groq_key
if tavily_key:
    os.environ["TAVILY_API_KEY"]     = tavily_key
if email_from:
    os.environ["EMAIL_FROM"]         = email_from
if email_pass:
    os.environ["EMAIL_APP_PASSWORD"] = email_pass
if email_to:
    os.environ["EMAIL_TO"]           = email_to


# ── Main UI ───────────────────────────────────────────────────────────────────

st.title("🤖 Multi-Agent AI Research System")
st.caption("Enter a topic → AI agents research, write a report, and email it to you automatically.")

col1, col2 = st.columns([3, 1])
with col1:
    topic = st.text_input(
        "Research topic",
        placeholder="e.g. Latest trends in AI agents 2025",
        label_visibility="collapsed",
    )
with col2:
    run_btn = st.button("🚀 Run agents", type="primary", use_container_width=True)

# Example topics
st.caption("Quick examples:")
example_cols = st.columns(4)
examples = [
    "Future of electric vehicles 2025",
    "GPT-4o vs Claude 3.5 comparison",
    "Quantum computing breakthroughs",
    "India startup ecosystem 2025",
]
for i, ex in enumerate(examples):
    if example_cols[i].button(ex, use_container_width=True):
        topic = ex
        run_btn = True

st.divider()

# ── Validation ────────────────────────────────────────────────────────────────

if run_btn and topic:
    if not groq_key:
        st.error("Please enter your Groq API key in the sidebar.")
        st.stop()
    if not tavily_key:
        st.error("Please enter your Tavily API key in the sidebar.")
        st.stop()

    # ── Pipeline execution ────────────────────────────────────────────────────

    from graph import build_graph

    status_box  = st.empty()
    progress    = st.progress(0, text="Starting agents...")

    # Live status display
    def update_status(msg: str, pct: int):
        progress.progress(pct, text=msg)
        status_box.info(f"**Status:** {msg}")

    try:
        update_status("Orchestrator initialising...", 5)
        app = build_graph(groq_key)

        # We'll run node-by-node and update UI between steps
        # Using stream() for live updates
        initial_state = {
            "topic":            topic,
            "research_notes":   "",
            "report":           "",
            "email_result":     {},
            "research_retries": 0,
            "status_log":       [],
            "send_email_flag":  send_email,
        }

        update_status("Research Agent searching the web...", 15)

        final_state = None
        log_placeholder = st.empty()

        for event in app.stream(initial_state, stream_mode="values"):
            final_state = event
            log = event.get("status_log", [])
            if log:
                last = log[-1]
                if "Research Agent" in last:
                    update_status(last, 35)
                elif "Quality check" in last or "Re-running" in last:
                    update_status(last, 50)
                elif "Writer Agent started" in last:
                    update_status("Writer Agent composing report...", 65)
                elif "Writer Agent complete" in last:
                    update_status("Report written! Sending email...", 85)
                elif "Email Agent" in last:
                    update_status(last, 95)

                log_placeholder.markdown(
                    "**Agent log:**\n" + "\n".join(f"- {l}" for l in log)
                )

        progress.progress(100, text="Done!")
        status_box.success("All agents completed successfully!")

        # ── Results ───────────────────────────────────────────────────────────

        tab1, tab2, tab3 = st.tabs(["📄 Report", "🔍 Research Notes", "📋 Agent Log"])

        with tab1:
            if final_state and final_state.get("report"):
                st.markdown(final_state["report"])
                st.download_button(
                    "⬇ Download report (.md)",
                    data=final_state["report"],
                    file_name=f"report_{topic[:30].replace(' ','_')}.md",
                    mime="text/markdown",
                )

                email_result = final_state.get("email_result", {})
                if email_result.get("success"):
                    st.success(f"📧 {email_result['message']}")
                elif send_email:
                    st.warning(f"📧 Email issue: {email_result.get('message','Unknown error')}")
            else:
                st.warning("No report generated. Check your API keys and try again.")

        with tab2:
            if final_state and final_state.get("research_notes"):
                st.markdown(final_state["research_notes"])
            else:
                st.info("No research notes available.")

        with tab3:
            if final_state:
                for i, entry in enumerate(final_state.get("status_log", []), 1):
                    st.markdown(f"`{i:02d}` {entry}")

    except Exception as e:
        progress.empty()
        status_box.empty()
        st.error(f"Pipeline error: {str(e)}")
        with st.expander("Error details"):
            import traceback
            st.code(traceback.format_exc())

elif run_btn and not topic:
    st.warning("Please enter a research topic first.")

else:
    # Landing state
    st.markdown("""
    ### How it works

    | Step | Agent | What it does |
    |------|-------|-------------|
    | 1 | Orchestrator | Receives your topic and initialises the pipeline |
    | 2 | Research Agent | Runs 3–4 Tavily web searches, collects facts and sources |
    | 3 | Quality Gate | Checks if notes are sufficient, retries if needed |
    | 4 | Writer Agent | Transforms notes into a structured 600–900 word report |
    | 5 | Email Agent | Sends the report to your inbox (optional) |

    **All agents run on Groq (free) — no OpenAI costs.**
    """)
