from typing import Annotated
from dotenv import load_dotenv

from langchain_core.messages import ToolMessage
from langchain_core.tools import InjectedToolCallId, tool
from langgraph.prebuilt import InjectedState
from langgraph.types import Command

from src.askMyDocs.state.graph_state import graphState
from src.askMyDocs.retrieval.hybrid_retriever import create_hybrid_retriever
from src.askMyDocs.citation.citations import dedupe_chunks
from src.askMyDocs.nodes.web_search import web_search_node

load_dotenv()

hybrid_retriever = create_hybrid_retriever()
retrieve_and_rerank = hybrid_retriever["retrieve_and_rerank"]



@tool
def search_documents(
    query: str,
    state: Annotated[graphState, InjectedState],
    tool_call_id: Annotated[str, InjectedToolCallId],
) -> Command:
    """ 
        Search the knowledge base for evidence relevant to a question.
        Use this tool to retrieve relevant passages from the documents
        indexed in the application's vector database. You may call it
        again with a refined query if the initial results are insufficient.
    """

    chunks = retrieve_and_rerank(query)

    previous_chunks = state.get("conversation_chunks", [])

    combined_chunks = dedupe_chunks(previous_chunks + chunks)

    if chunks:
        observations = []

        for index, chunk in enumerate(chunks, start=1):
            observations.append(
                f"Retrieved chunk {index}\n"
                f"Content: {chunk.page_content}\n"
                f"Metadata: {chunk.metadata}"
            )

        observation = "\n\n".join(observations)
    else:
        observation = "No relevant document chunks were found."

    return Command(
        update={
            "retrieved_chunks": chunks,
            "conversation_chunks": combined_chunks,
            "messages": [
                ToolMessage(
                    content=observation,
                    tool_call_id=tool_call_id,
                )
            ],
        }
    )


@tool
def search_web(
    query: str,
    state: Annotated[graphState, InjectedState],
    tool_call_id: Annotated[str, InjectedToolCallId],
) -> Command:
    """Search the public web as a fallback for book-related questions.

    Use this tool when:

    1. The user asks about new developments, recent updates, or
       information that may have changed since the book was published.
    2. The indexed book knowledge base does not contain enough
       relevant information to answer the question successfully.

    Prefer searching the indexed document knowledge base first.

    If the book provides sufficient evidence, do not use this tool.

    When the book provides partial evidence, use this tool only
    to find the missing information needed to answer the question.

    When the question explicitly requires current information,
    use this tool to supplement the document evidence.

    Keep the web search focused on the original book-related topic
    and the specific information that is missing or outdated.

    Do not use this tool for unrelated topics or as the default
    source of information.
    """

    result = web_search_node({
        "standalone_question": query,
    })

    web_results = result.get("web_search_results", [])

    previous_results = state.get("web_search_results", [])

    # Accumulate results across multiple web tool calls.
    combined_results = previous_results + web_results

    # Deduplicate web sources by URL.
    unique_results = []
    seen_urls = set()

    for item in combined_results:
        url = item.get("url", "").strip()

        if not url or url in seen_urls:
            continue

        seen_urls.add(url)
        unique_results.append(item)

    web_citations = [
        {
            "source": item.get("title") or item.get("url", "Unknown"),
            "page": None,
            "snippet": item.get("content", ""),
            "url": item.get("url", ""),
        }
        for item in unique_results
    ]

    if web_results:
        observation = "\n\n".join(
            (
                f"Title: {item.get('title', '')}\n"
                f"URL: {item.get('url', '')}\n"
                f"Content: {item.get('content', '')}\n"
                f"Score: {item.get('score', 0.0)}"
            )
            for item in web_results
        )
    else:
        observation = "No relevant web search results were found."

    return Command(
        update={
            "web_search_results": unique_results,
            "web_citations": web_citations,
            "messages": [
                ToolMessage(
                    content=observation,
                    tool_call_id=tool_call_id,
                )
            ],
        }
    )