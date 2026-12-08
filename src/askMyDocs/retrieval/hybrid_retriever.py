from langchain_core.runnables import RunnableLambda

from src.askMyDocs.retrieval.retriever import create_retriever
from src.askMyDocs.retrieval.bm25_retriever import create_bm25_retriever
from src.askMyDocs.rrf.rrf import rrf
from src.askMyDocs.reranker.reranker import create_reranker


def create_hybrid_retriever():

    vector_retriever = create_retriever()
    bm25_retriever = create_bm25_retriever()
    reranker = create_reranker()

    
    def retrieve_and_rerank(query):

        # Step 1: Retrieve from both systems
        vector_docs = vector_retriever.invoke(query)
        bm25_docs = bm25_retriever.invoke(query)

        print("\n========== DENSE RETRIEVAL ==========")
        for rank, doc in enumerate(vector_docs, start=1):
            print(f"{rank}. {doc.metadata.get('chunk_id')} | Page: {doc.metadata.get('page')}")

        print("\n========== BM25 RETRIEVAL ==========")
        for rank, doc in enumerate(bm25_docs, start=1):
            print(f"{rank}. {doc.metadata.get('chunk_id')} | Page: {doc.metadata.get('page')}")

        # Step 2: Combine using RRF
        hybrid_docs = rrf(vector_docs, bm25_docs)

        print("\n========== RRF RESULTS ==========")
        for rank, doc in enumerate(hybrid_docs, start=1):
            print(f"{rank}. {doc.metadata.get('chunk_id')} | Page: {doc.metadata.get('page')}")

        # Step 3: Rerank
        reranked_docs = reranker.compress_documents(
            hybrid_docs,
            query
        )

        print("\n========== RERANKED RESULTS ==========")
        for rank, doc in enumerate(reranked_docs, start=1):
            print(f"{rank}. {doc.metadata.get('chunk_id')} | Page: {doc.metadata.get('page')}")

        return reranked_docs


    return RunnableLambda(retrieve_and_rerank)