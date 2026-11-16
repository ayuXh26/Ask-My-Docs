
from typing import Literal

from pydantic import BaseModel, Field

from src.askMyDocs.state.graph_state import graphState
from src.askMyDocs.LLM.llm import create_llm
from src.askMyDocs.prompts.prompt import evaluator_prompt


# --------------------------------------------------
# EVALUATION SCHEMA
# --------------------------------------------------

class AnswerEvaluation(BaseModel):

    is_satisfactory: bool = Field(
        description="Whether the answer meets the required quality standards."
    )

    score: float = Field(
        ge=0.0,
        le=1.0,
        description="Overall answer quality score between 0 and 1."
    )

    relevance: float = Field(
        ge=0.0,
        le=1.0,
        description="How relevant the answer is to the user's question."
    )

    completeness: float = Field(
        ge=0.0,
        le=1.0,
        description="How completely the answer addresses the question."
    )

    faithfulness: float = Field(
        ge=0.0,
        le=1.0,
        description="How well factual claims are supported by available evidence."
    )

    correctness: float = Field(
        ge=0.0,
        le=1.0,
        description="How factually and technically accurate the answer is."
    )

    correctness_basis: Literal[
        "retrieved_evidence",
        "insufficient_information"
    ] = Field(
        description="The basis on which factual correctness was assessed."
    )

    issues: list[str] = Field(
        default_factory=list,
        description="Specific problems found in the answer."
    )

    suggested_action: Literal[
        "search_documents",
        "search_web",
        "regenerate",
        "accept"
    ] = Field(
        description="The recommended next action."
    )

    feedback: str = Field(
        description="Actionable instructions for improving the answer."
    )


# --------------------------------------------------
# LLM CONFIGURATION
# --------------------------------------------------

llm = create_llm()

evaluator_llm = llm.with_structured_output(AnswerEvaluation)

evaluator_chain = evaluator_prompt | evaluator_llm


# --------------------------------------------------
# EVALUATION THRESHOLDS
# --------------------------------------------------

MIN_OVERALL_SCORE = 0.80
MIN_RELEVANCE = 0.70
MIN_FAITHFULNESS = 0.75
MIN_CORRECTNESS = 0.75


# --------------------------------------------------
# EVIDENCE CONTEXT LIMITS
# --------------------------------------------------

MAX_DOCUMENT_CHUNKS = 4
MAX_DOCUMENT_CHARS_PER_CHUNK = 1500
MAX_DOCUMENT_CONTEXT_CHARS = 6000

MAX_WEB_SOURCES = 5
MAX_WEB_SNIPPET_CHARS = 1000
MAX_WEB_CONTEXT_CHARS = 6000


# --------------------------------------------------
# BUILD DOCUMENT CONTEXT
# --------------------------------------------------

def build_document_context(document_chunks):

    selected_chunks = document_chunks[:MAX_DOCUMENT_CHUNKS]

    context_parts = []

    for chunk in selected_chunks:

        source = chunk.metadata.get("source", "Unknown")
        page = chunk.metadata.get("page_label", "Unknown")

        content = chunk.page_content[
            :MAX_DOCUMENT_CHARS_PER_CHUNK
        ]

        context_parts.append(
            f"Source: {source}\n"
            f"Page: {page}\n"
            f"Evidence: {content}"
        )

    document_context = "\n\n".join(context_parts)

    document_context = document_context[
        :MAX_DOCUMENT_CONTEXT_CHARS
    ]

    if not document_context:
        return "No document evidence retrieved."

    return document_context


# --------------------------------------------------
# BUILD WEB CONTEXT
# --------------------------------------------------

def build_web_context(web_citations):

    selected_sources = web_citations[:MAX_WEB_SOURCES]

    context_parts = []

    for source in selected_sources:

        snippet = source.get("snippet", "")

        snippet = snippet[:MAX_WEB_SNIPPET_CHARS]

        context_parts.append(
            f"Source: {source.get('source', 'Unknown')}\n"
            f"URL: {source.get('url', '')}\n"
            f"Evidence: {snippet}"
        )

    web_context = "\n\n".join(context_parts)

    web_context = web_context[:MAX_WEB_CONTEXT_CHARS]

    if not web_context:
        return "No web evidence retrieved."

    return web_context


# --------------------------------------------------
# ANSWER EVALUATOR NODE
# --------------------------------------------------

def answer_evaluator_node(state: graphState) -> dict:
    """
    Evaluate the agent's generated answer using LLM-as-a-Judge.

    Python calculates the overall score and enforces
    deterministic acceptance thresholds.
    """

    question = state.get("standalone_question", "")

    answer = state.get("answer", "")

    if not answer or not answer.strip():
        raise ValueError("Cannot evaluate an empty answer.")

    document_chunks = state.get("conversation_chunks", [])

    web_citations = state.get("web_citations", [])

    # ----------------------------------------------
    # BUILD LIMITED EVIDENCE CONTEXT
    # ----------------------------------------------

    document_context = build_document_context(
        document_chunks
    )

    web_context = build_web_context(
        web_citations
    )

    # ----------------------------------------------
    # INVOKE EVALUATOR
    # ----------------------------------------------

    evaluation = evaluator_chain.invoke({
        "question": question,
        "answer": answer,
        "document_context": document_context,
        "web_context": web_context,
    })

    # ----------------------------------------------
    # CALCULATE OVERALL SCORE
    # ----------------------------------------------

    overall_score = round(
        (
            evaluation.relevance
            + evaluation.completeness
            + evaluation.faithfulness
            + evaluation.correctness
        ) / 4,
        4,
    )

    # ----------------------------------------------
    # DETERMINISTIC ACCEPTANCE DECISION
    # ----------------------------------------------

    is_satisfactory = (
        overall_score >= MIN_OVERALL_SCORE
        and evaluation.relevance >= MIN_RELEVANCE
        and evaluation.faithfulness >= MIN_FAITHFULNESS
        and evaluation.correctness >= MIN_CORRECTNESS
    )

    # ----------------------------------------------
    # CONVERT EVALUATION TO DICTIONARY
    # ----------------------------------------------

    evaluation_result = evaluation.model_dump()

    evaluation_result["score"] = overall_score

    evaluation_result["is_satisfactory"] = is_satisfactory

    # ----------------------------------------------
    # ENFORCE SUGGESTED ACTION
    # ----------------------------------------------

    if is_satisfactory:

        evaluation_result["suggested_action"] = "accept"

    elif evaluation_result["suggested_action"] == "accept":

        evaluation_result["suggested_action"] = "regenerate"

    # ----------------------------------------------
    # ADD FEEDBACK FOR RETRY
    # ----------------------------------------------

    if not is_satisfactory:

        evaluation_result["feedback"] += (

            "\n\nThe answer failed the deterministic "
            "acceptance thresholds."

            f"\nOverall score: {overall_score} "
            f"(minimum {MIN_OVERALL_SCORE})."

            f"\nRelevance: {evaluation.relevance} "
            f"(minimum {MIN_RELEVANCE})."

            f"\nFaithfulness: {evaluation.faithfulness} "
            f"(minimum {MIN_FAITHFULNESS})."

            f"\nCorrectness: {evaluation.correctness} "
            f"(minimum {MIN_CORRECTNESS})."

            "\nImprove the answer before submitting it "
            "for evaluation again."
        )

    # ----------------------------------------------
    # RETURN UPDATED GRAPH STATE
    # ----------------------------------------------

    return {
        "evaluation_result": evaluation_result,
        "evaluation_feedback": evaluation_result["feedback"],
    }
