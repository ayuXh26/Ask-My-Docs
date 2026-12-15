import asyncio

from src.askMyDocs.retrieval.hybrid_retriever import (
    create_hybrid_retriever,
)
from src.askMyDocs.citation.citations import dedupe_chunks


def create_multi_query_retriever():

    hybrid_retriever = create_hybrid_retriever()

    retrieve_candidates = hybrid_retriever["retrieve_candidates"]
    reranker = hybrid_retriever["reranker"]

    async def retrieve_multiple_queries(
        subqueries,
        original_question,
        top_k=5,
    ):

        if not subqueries:
            return []

        results = await asyncio.gather(
            *[
                asyncio.to_thread(retrieve_candidates, query)
                for query in subqueries
            ]
        )

        all_chunks = [
            chunk
            for query_chunks in results
            for chunk in query_chunks
        ]

        print(f"\nTotal candidates before deduplication: {len(all_chunks)}")

        unique_chunks = dedupe_chunks(all_chunks)

        print(f"Unique candidates after deduplication: {len(unique_chunks)}")

        if not unique_chunks:
            return []

        reranked_chunks = reranker.compress_documents(
            documents=unique_chunks,
            query=original_question,
        )

        print(f"Total globally reranked chunks: {len(reranked_chunks)}")

        final_chunks = reranked_chunks[:top_k]

        print(f"Final chunks returned: {len(final_chunks)}")

        return final_chunks

    return retrieve_multiple_queries