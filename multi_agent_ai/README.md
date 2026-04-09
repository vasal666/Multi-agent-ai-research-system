# Multi-Agent AI Research System

A fully autonomous multi-agent pipeline built with **LangGraph** + **Groq (free)** + **Tavily (free)**.

Give it a topic → it researches the web → writes a polished report → emails it to you. Zero human input after the trigger.

---

## Architecture

```
User Input → Orchestrator → Research Agent → Quality Gate → Writer Agent → Email Agent → Inbox
                                  ↑                |
                                  └── retry loop ──┘ (max 2x)
```

---

## Quick Start

### 1. Clone & install

```bash
git clone https://github.com/yourusername/multi-agent-ai
cd multi-agent-ai
pip install -r requirements.txt
```

### 2. Set up API keys (all free)

```bash
cp .env.example .env
# Edit .env with your keys
```

| Key | Where to get it | Cost |
|-----|----------------|------|
| `GROQ_API_KEY` | [console.groq.com](https://console.groq.com) | Free |
| `TAVILY_API_KEY` | [app.tavily.com](https://app.tavily.com) | Free (1000/mo) |
| `EMAIL_FROM` | Your Gmail address | Free |
| `EMAIL_APP_PASSWORD` | Google Account → Security → App Passwords | Free |
| `EMAIL_TO` | Any email address | Free |

### 3. Run

**Streamlit UI (recommended):**
```bash
streamlit run app.py
```

**Command line:**
```bash
python graph.py "Latest trends in generative AI 2025"
```

---

## Project Structure

```
multi_agent_ai/
├── app.py                  # Streamlit web UI
├── graph.py                # LangGraph orchestration + state machine
├── agents/
│   ├── research_agent.py   # Web search + note-taking agent
│   ├── writer_agent.py     # Report writing agent
│   └── email_agent.py      # Gmail SMTP email sender
├── requirements.txt
├── .env.example
└── README.md
```

---

## Tech Stack

- **LangGraph** — agent orchestration & state machine
- **Groq** — free LLM inference (LLaMA 3 70B)
- **Tavily** — web search API
- **LangChain** — agent tooling
- **Streamlit** — web UI
- **Gmail SMTP** — email delivery

---

## Features

- Multi-agent pipeline with shared state
- Quality gate with automatic retry loop (up to 2x)
- Live agent status updates in UI
- HTML + plain text email with markdown attachment
- Download report as `.md` file
- 100% free infrastructure

---

## Deploy for Free

Deploy on [Streamlit Community Cloud](https://streamlit.io/cloud):
1. Push this repo to GitHub
2. Go to share.streamlit.io → New app → select your repo
3. Add your API keys as Secrets in the Streamlit dashboard
4. Deploy — you'll get a public URL

---

## Built with

LangGraph · LangChain · Groq · Tavily · Streamlit · Python
