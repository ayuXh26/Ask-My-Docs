from src.askMyDocs.state.graph_state import graphState
from src.askMyDocs.retrieval.multi_query_retrieval import (
    create_multi_query_retriever,
)
from src.askMyDocs.citation.citations import dedupe_chunks


# Initialize the multi-query retriever once
retrieve_multiple_queries = create_multi_query_retriever()


async def multi_query_retrieve_node(state: graphState):

    # Get decomposed queries
    subqueries = state.get("subqueries", [])

    # Get original standalone question
    original_question = state.get("standalone_question", "")

    if not original_question:
        raise ValueError(
            "No standalone question available for multi-query retrieval."
        )

    if not subqueries:
        raise ValueError(
            "No subqueries available for multi-query retrieval."
        )

    top_k = state.get("retrieval_top_k", 5)

    chunks = await retrieve_multiple_queries(
        subqueries=subqueries,
        original_question=original_question,
        top_k=top_k,
    )

    # Preserve previously retrieved conversation chunks
    previous_chunks = state.get("conversation_chunks", [])

    return {
        "retrieved_chunks": chunks,
        "conversation_chunks": dedupe_chunks(
            previous_chunks + chunks
        ),
    }
