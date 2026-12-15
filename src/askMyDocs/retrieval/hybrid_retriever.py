from functools import lru_cache
from src.askMyDocs.retrieval.retriever import create_retriever
from src.askMyDocs.retrieval.bm25_retriever import create_bm25_retriever
from src.askMyDocs.rrf.rrf import rrf
from src.askMyDocs.reranker.reranker import create_reranker


@lru_cache(maxsize=1)
def create_hybrid_retriever():

    vector_retriever = create_retriever()
    bm25_retriever = create_bm25_retriever()
    reranker = create_reranker()

    def retrieve_candidates(query):

        vector_docs = vector_retriever.invoke(query)
        bm25_docs = bm25_retriever.invoke(query)

        print(f"\nDense documents: {len(vector_docs)}")
        print(f"BM25 documents: {len(bm25_docs)}")

        hybrid_docs = rrf(vector_docs, bm25_docs)

        print(f"RRF candidates: {len(hybrid_docs)}")

        return hybrid_docs

    def retrieve_and_rerank(query):

        hybrid_docs = retrieve_candidates(query)

        reranked_docs = reranker.compress_documents(
            documents=hybrid_docs,
            query=query,
        )

        print(f"Reranked documents: {len(reranked_docs)}")

        return reranked_docs

    return {
        "retrieve_candidates": retrieve_candidates,
        "retrieve_and_rerank": retrieve_and_rerank,
        "reranker": reranker,
    }