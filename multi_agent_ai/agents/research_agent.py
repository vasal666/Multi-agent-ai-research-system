from langchain_groq import ChatGroq
from langchain_community.tools.tavily_search import TavilySearchResults
from langchain.agents import create_tool_calling_agent
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder


RESEARCH_SYSTEM_PROMPT = """You are an expert research analyst with deep experience in synthesising information from multiple sources.

Your job:
1. Search the web thoroughly for the given topic using the search tool (run at least 3–4 searches with different angles)
2. Collect facts, statistics, quotes, and recent developments
3. Organise your findings into clear, structured notes with source references

Output format — always respond with:

## Key Findings
- [bullet point findings with source URLs]

## Statistics & Data
- [any numbers, percentages, dates]

## Recent Developments (last 6–12 months)
- [what's new or changed]

## Notable Expert Opinions
- [quotes or opinions from credible sources]

## Sources Used
- [list of URLs]

Be thorough. More depth = better report. Search at least 3 different angles of the topic.
"""


class SimpleAgentExecutor:
    """Simple wrapper to replace missing AgentExecutor in LangChain 0.2.0"""
    
    def __init__(self, agent, tools, verbose=False, max_iterations=8, handle_parsing_errors=False):
        self.agent = agent
        self.tools = tools
        self.verbose = verbose
        self.max_iterations = max_iterations
        self.handle_parsing_errors = handle_parsing_errors
        self.tool_map = {tool.name: tool for tool in tools}
    
    def invoke(self, input_dict):
        """Execute the agent"""
        # Add intermediate_steps if not present (required by create_tool_calling_agent)
        if "intermediate_steps" not in input_dict:
            input_dict["intermediate_steps"] = []
        
        result = self.agent.invoke(input_dict)
        return {"output": result}


def build_research_agent(llm: ChatGroq):
    """Build and return the research agent executor."""
    tools = [TavilySearchResults(max_results=5)]

    prompt = ChatPromptTemplate.from_messages([
        ("system", RESEARCH_SYSTEM_PROMPT),
        ("human", "{input}"),
        MessagesPlaceholder("agent_scratchpad"),
    ])

    agent = create_tool_calling_agent(llm, tools, prompt)
    return SimpleAgentExecutor(
        agent=agent,
        tools=tools,
        verbose=True,
        max_iterations=8,
        handle_parsing_errors=True,
    )


def run_research(llm: ChatGroq, topic: str) -> str:
    """Run the research agent on a topic and return notes as a string."""
    agent = build_research_agent(llm)
    result = agent.invoke({"input": f"Research this topic thoroughly: {topic}"})
    return result["output"]
