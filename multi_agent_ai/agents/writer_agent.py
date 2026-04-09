"""
Writer Agent
------------
Takes the raw research notes from the Research Agent and transforms them
into a polished, well-structured report ready for email delivery.
"""

from langchain_groq import ChatGroq
from langchain_core.messages import HumanMessage, SystemMessage


WRITER_SYSTEM_PROMPT = """You are a senior business analyst and professional report writer.

Your job is to take raw research notes and transform them into a clean, polished report.

Report structure to follow EXACTLY:

---
# [Descriptive Report Title]

**Prepared by:** AI Research Assistant  
**Date:** {date}  
**Topic:** {topic}

---

## Executive Summary
2–3 sentences capturing the most important insight from the research.

## Key Findings
Clear bullet points summarising the most important facts. Bold the critical numbers or terms.

## Detailed Analysis

### [Sub-section 1 — e.g. Current Landscape]
Paragraph(s) of analysis.

### [Sub-section 2 — e.g. Key Trends]
Paragraph(s) of analysis.

### [Sub-section 3 — e.g. Challenges & Opportunities]
Paragraph(s) of analysis.

## Notable Statistics
- Statistic 1: ...
- Statistic 2: ...

## Recent Developments
What has happened recently that is relevant.

## Conclusion
2–3 sentences wrapping up the most important takeaway and what to watch for.

## Sources
List the key sources referenced.

---

Rules:
- Write in a professional but readable tone
- Use markdown formatting
- No fluff or filler sentences
- Keep the report between 600–900 words
- Every section must have real content, not placeholder text
"""


def run_writer(llm: ChatGroq, topic: str, research_notes: str) -> str:
    """Run the writer agent to transform research notes into a polished report."""
    from datetime import date

    messages = [
        SystemMessage(content=WRITER_SYSTEM_PROMPT.format(
            date=date.today().strftime("%B %d, %Y"),
            topic=topic,
        )),
        HumanMessage(content=f"""
Topic: {topic}

Research Notes:
{research_notes}

Please write the full report now based on these notes. Follow the structure exactly.
""")
    ]

    response = llm.invoke(messages)
    return response.content
