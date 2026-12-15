from src.askMyDocs.state.graph_state import graphState
from src.askMyDocs.retrieval.hybrid_retriever import (
    create_hybrid_retriever,
)
from src.askMyDocs.citation.citations import dedupe_chunks


hybrid_retriever = create_hybrid_retriever()

retrieve_and_rerank = hybrid_retriever["retrieve_and_rerank"]


def retrieve_node(state: graphState):

    question = state["standalone_question"]

    chunks = retrieve_and_rerank(question)

    top_k = state.get("retrieval_top_k", 5)
    chunks = chunks[:top_k]

    previous_chunks = state.get("conversation_chunks", [])

    return {
        "retrieved_chunks": chunks,
        "conversation_chunks": dedupe_chunks(
            previous_chunks + chunks
        ),
    }