# Ask My Docs

A document-grounded question-answering system built with LangChain and LangGraph. It combines hybrid retrieval, reranking, query decomposition, citation verification, web search, and a tool-using agent to answer questions over a local technical-document collection.

## Capabilities

- Conversational query rewriting for follow-up questions.
- Query classification and routing to direct response, document retrieval, web search, out-of-scope handling, or an agent workflow.
- Hybrid retrieval using dense Pinecone search and BM25 keyword search, combined with Reciprocal Rank Fusion (RRF).
- Cohere reranking to prioritize relevant passages.
- Multi-query retrieval: decompose complex questions, retrieve subqueries concurrently, deduplicate candidates, and rerank the combined results.
- Grounded answer generation and citation verification.
- LangGraph agent with document-search and Tavily web-search tools.
- LLM-as-a-judge answer evaluation using relevance, completeness, faithfulness, and correctness criteria.

## Architecture

```text
Question -> Rewrite -> Complexity classifier -> Router
                                         |
       +----------------+----------------+----------------+
       |                |                |                |
   Document RAG     Decomposed RAG    Web search      Agent loop
       |                |                |                |
 Dense + BM25       Subquery search  Web generation    Tool calls
       |                |                               |
      RRF        Deduplicate + rerank                Evaluate
       |                |                          Retry / finish
       +--------> Generate -> Verify citations <--------+
```

## Technology

Python 3.13+, LangChain, LangGraph, Groq-hosted `openai/gpt-oss-120b`, Pinecone, OpenAI `text-embedding-3-large`, BM25, Cohere Rerank, Tavily, Pydantic, DeepEval, and RAGAS.

## Configuration

Create a `.env` file in the project root. The integrations use these credentials:

```env
GROQ_API_KEY=...
OPENAI_API_KEY=...
PINECONE_API_KEY=...
COHERE_API_KEY=...
TAVILY_API_KEY=...
```

Never commit API keys, private documents, or private evaluation data.

## Document ingestion

The ingestion code searches for PDFs under:

```text
src/askMyDocs/data/documents/system_design/
```

Add documents you are authorized to index there, then run the repository's ingestion and Pinecone indexing workflow.

## Installation

The package metadata specifies Python 3.13 or newer.

```bash
git clone https://github.com/ayuXh26/Ask-My-Docs.git
cd Ask-My-Docs
python -m venv .venv
# Activate the environment, then:
pip install -e .
```

## Running and evaluation

The repository contains the core graph, retrieval, agent, citation, and evaluator components. A single documented application entry point and reproducible evaluation command still need to be finalized. Run the evaluation suite on a documented question/ground-truth dataset before publishing benchmark claims.

## Portfolio notes

- Evaluator score thresholds are acceptance criteria, not measured benchmark results.
- Retrieval quality depends on the PDF corpus, chunking, embedding model, and Pinecone index staying consistent.
- Publish dataset size, metric definitions, and measured results alongside any evaluation numbers.
