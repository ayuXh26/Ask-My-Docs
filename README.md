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

## RAG Evaluation and Optimization

A retrieval evaluation pipeline was implemented using DeepEval to measure how effectively the system retrieves relevant information from the knowledge base. The evaluation compares different chunking configurations and the impact of query decomposition.

### Evaluation Dataset

The evaluation dataset contains 24 questions across five categories:

| Category | Number of questions |
|---|---:|
| Factual | 7 |
| Conceptual | 5 |
| Multi-document | 4 |
| Terminology | 4 |
| Out-of-context | 4 |
| **Total** | **24** |

The contextual retrieval comparison below uses the 20 answerable questions. The four out-of-context questions are excluded from these contextual metrics; the system's ability to abstain when information is unavailable requires a separate evaluation.

### Evaluation Metrics

Each metric uses a threshold of **0.7**:

- **Contextual Precision:** Measures whether relevant retrieved chunks are ranked ahead of irrelevant chunks.
- **Contextual Recall:** Measures how much of the information required to answer a question is present in the retrieved context.
- **Contextual Relevancy:** Measures how relevant the retrieved context is to the question.

### Retrieval Configurations

Three configurations were evaluated using the same 20 answerable questions:

| Experiment | Chunk size | Overlap | Query decomposition |
|---|---:|---:|---|
| 1 | 500 | 75 | No |
| 2 | 350 | 50 | No |
| 3 | 350 | 50 | Yes |

In the query-decomposition configuration, a complex question is split into subqueries. Candidate chunks are retrieved for the subqueries, deduplicated, and reranked against the original question.

### Overall Results

| Metric | 500/75 | 350/50 (without query decomposition) | 350/50 (with query decomposition) |
|---|---:|---:|---:|
| Contextual Precision | **95.07%** | 94.90% | 90.93% |
| Contextual Recall | **97.50%** | 95.00% | 95.83% |
| Contextual Relevancy | 57.83% | ~58% | **62.61%** |

### Questions Passing the 0.7 Threshold

| Metric | 500/75 | 350/50 (without query decomposition) | 350/50 (with query decomposition) |
|---|---:|---:|---:|
| Contextual Precision | 20/20 | 20/20 | 19/20 |
| Contextual Recall | 19/20 | 18/20 | 18/20 |
| Contextual Relevancy | 4/20 | 4/20 | 8/20 |

### Analysis

**Experiment 1 — 500/75 baseline**

The initial configuration achieved the highest contextual precision (95.07%) and recall (97.50%). However, contextual relevancy was 57.83%, indicating that retrieved contexts often contained the required information alongside unrelated content.

**Experiment 2 — 350/50 without query decomposition**

Reducing chunk size and overlap kept precision almost unchanged (94.90%) while recall decreased to 95.00%. Contextual relevancy was approximately 58%, so smaller chunks alone did not produce a meaningful relevancy improvement in this experiment.

**Experiment 3 — 350/50 with query decomposition**

Adding query decomposition increased contextual recall slightly, from 95.00% to 95.83%, and improved contextual relevancy from approximately 58% to 62.61%. The number of questions passing the relevancy threshold increased from 4/20 to 8/20. Contextual precision decreased from 94.90% to 90.93%, suggesting that merging results from multiple subqueries can also introduce less relevant chunks.

### Key Observations

1. **Chunk size alone did not substantially improve relevancy.** The 350/50 configuration without decomposition produced results close to the 500/75 baseline.
2. **Query decomposition improved contextual relevancy.** With 350/50 chunking, relevancy increased to 62.61%, and twice as many questions passed the relevancy threshold compared with the non-decomposition run.
3. **Precision remains an area for optimization.** The decomposition run improved relevancy and slightly improved recall, but precision decreased.

### Evaluation Status

**In progress.** The results above represent the experiments completed so far and serve as a baseline for ongoing retrieval evaluation and optimization. Further experiments will investigate retrieval precision, contextual relevancy, and multi-document coverage.

> **Evaluation note:** The 350/50 without-query-decomposition relevancy is reported as approximately 58%, with 4/20 questions passing, based on the corrected experiment result. The exact unrounded score can be substituted when the corresponding evaluation output is finalized. DeepEval metrics are LLM-judge estimates and should be interpreted alongside the retrieved contexts and evaluation references.

## Portfolio Notes

- Evaluator score thresholds are acceptance criteria, not measured benchmark results.
- Retrieval quality depends on the PDF corpus, chunking, embedding model, and Pinecone index staying consistent.
- The evaluation results are experimental and should be compared using the same dataset and metric settings.
