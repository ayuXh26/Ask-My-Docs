from operator import itemgetter

from langchain_core.runnables import RunnablePassthrough

from src.askMyDocs.citation.context_builder import build_context
from src.askMyDocs.retrieval.hybrid_retriever import create_hybrid_retriever
from src.askMyDocs.prompts.prompt import rag_prompt
from src.askMyDocs.LLM.llm import create_llm
from src.askMyDocs.citation.citations import extract_sources


def create_rag_chain():

    hybrid_retriever = create_hybrid_retriever()
    retriever = hybrid_retriever["retrieve_and_rerank"]

    prompt = rag_prompt
    llm = create_llm()

    retrieval_chain = (
        {
            "question": RunnablePassthrough(),
            "documents": retriever
        }
        | RunnablePassthrough.assign(
            context=lambda x: build_context(x["documents"])
        )
    )

    answer_chain = (
        {
            "context": itemgetter("context"),
            "question": itemgetter("question")
        }
        | prompt
        | llm
    )

    chain = (
        retrieval_chain
        | RunnablePassthrough.assign(answer=answer_chain)
        | RunnablePassthrough.assign(
            sources=lambda x: extract_sources(x["documents"])
        )
    )

    return chain