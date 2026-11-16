
from dotenv import load_dotenv

from langchain_groq import ChatGroq
from langchain_core.prompts import (
    ChatPromptTemplate,
    MessagesPlaceholder,
)

from src.askMyDocs.tools.tools import search_documents, search_web
from src.askMyDocs.state.graph_state import graphState
from src.askMyDocs.prompts.prompt import react_agent_prompt
from src.askMyDocs.citation.citations import build_unified_sources


load_dotenv()


# --------------------------------------------------
# LLM CONFIGURATION
# --------------------------------------------------

llm = ChatGroq(
    model="openai/gpt-oss-120b",
    temperature=0,
)


# --------------------------------------------------
# TOOLS
# --------------------------------------------------

tools = [search_documents, search_web]

llm_with_tools = llm.bind_tools(tools)


# --------------------------------------------------
# AGENT PROMPT
# --------------------------------------------------


prompt = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            """
            {agent_instructions}

            EVALUATION FEEDBACK:
            {evaluation_feedback}

            RETRY INFORMATION:
            Current retry count: {retry_count}

            NEXT ACTION:
            {next_action}

            AVAILABLE CITATION SOURCES:
            {source_context}

            CITATION INSTRUCTIONS:
            - Use only numeric citation IDs listed above.
            - Cite factual claims using [n] format.
            - Never invent citation IDs.

            RETRY INSTRUCTIONS:
            - Address every issue identified in evaluation feedback.
            - Do not simply repeat the previous answer.
            - Search documents when relevant information may exist there.
            - Use web search when external or current information is needed.
            - Avoid repeating unsuccessful searches.
            - Preserve correct information from the previous answer.
            - Generate an improved final answer.
            """
        ),
        MessagesPlaceholder(variable_name="messages"),
    ]
)


agent_chain = prompt | llm_with_tools


# --------------------------------------------------
# AGENT NODE
# --------------------------------------------------


def agent_node(state: graphState):
    """Run the ReAct agent with evidence and evaluator feedback."""

    # 1. Build unified sources from accumulated evidence.
    unified_sources = build_unified_sources(
        state.get("conversation_chunks", []),
        state.get("web_citations", []),
    )

    # 2. Prepare citation information.
    source_context = "\n".join(
        (
            f"[{source['id']}] "
            f"Type: {source['type']} | "
            f"Source: {source['source']} | "
            f"Page: {source.get('page') or 'N/A'} | "
            f"URL: {source.get('url', 'N/A')} | "
            f"Snippet: {source['snippet']}"
        )
        for source in unified_sources
    )

    if not source_context:
        source_context = "No sources have been retrieved yet."

    # 3. Get evaluator feedback.
    evaluation_feedback = state.get("evaluation_feedback", "")

    if not evaluation_feedback:
        evaluation_feedback = "No previous evaluation feedback. Generate the initial answer."

    # 4. Invoke agent.
    response = agent_chain.invoke(
        {
            "agent_instructions": react_agent_prompt,
            "source_context": source_context,
            "evaluation_feedback": evaluation_feedback,
            "retry_count": state.get("retry_count", 0),
            "next_action": state.get("next_action", "finish"),
            "messages": state.get("messages", []),
        }
    )

    # 5. Update state.
    updates = {
        "messages": [response],
        "citations": unified_sources,
    }

    # 6. Save answer when no more tools are requested.
    if not response.tool_calls and response.content:
        updates["answer"] = response.content

    return updates
