from functools import lru_cache

from src.askMyDocs.ingestion.pinecone_vector_store import load_vector_store


@lru_cache(maxsize=1)
def create_retriever():

    vector_store = load_vector_store(
        index_name="ask-my-docs-350-50-v2"
    )

    retriever = vector_store.as_retriever(
        search_type="mmr",
        search_kwargs={"k": 20},
    )

    return retriever