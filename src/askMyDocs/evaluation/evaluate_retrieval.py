import json
import os
from pathlib import Path

from dotenv import load_dotenv

from deepeval.models import OpenAIModel
from deepeval.metrics import (
    ContextualPrecisionMetric,
    ContextualRecallMetric,
    ContextualRelevancyMetric,
)
from deepeval.test_case import LLMTestCase


# --------------------------------------------------
# LOAD ENVIRONMENT VARIABLES
# --------------------------------------------------

load_dotenv()

if not os.getenv("OPENAI_API_KEY"):
    raise ValueError(
        "OPENAI_API_KEY not found. Check your .env file."
    )


# --------------------------------------------------
# PATHS
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent

INPUT_PATH = (
    BASE_DIR
    / "retrieval_result"
    / "retrieval_results_350_50_decomposition.json"
)

OUTPUT_DIR = BASE_DIR / "evaluation_result"

OUTPUT_PATH = (
    OUTPUT_DIR
    / "deepeval_results_350_50_decomposition.json"
)


# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------

THRESHOLD = 0.7

# OpenAI GPT-4.1 as the evaluation model
MODEL = OpenAIModel(
    model="gpt-4.1",
    temperature=0,
)


# --------------------------------------------------
# LOAD RETRIEVAL RESULTS
# --------------------------------------------------

def load_retrieval_results():

    if not INPUT_PATH.exists():
        raise FileNotFoundError(
            f"Retrieval results not found: {INPUT_PATH}"
        )

    with open(INPUT_PATH, "r", encoding="utf-8") as f:
        results = json.load(f)

    print("\n========== RETRIEVAL RESULTS ==========")
    print("Total questions:", len(results))

    return results


# --------------------------------------------------
# INITIALIZE DEEPEVAL METRICS
# --------------------------------------------------

def create_metrics():

    contextual_precision = ContextualPrecisionMetric(
        threshold=THRESHOLD,
        model=MODEL,
        include_reason=True,
    )

    contextual_recall = ContextualRecallMetric(
        threshold=THRESHOLD,
        model=MODEL,
        include_reason=True,
    )

    contextual_relevancy = ContextualRelevancyMetric(
        threshold=THRESHOLD,
        model=MODEL,
        include_reason=True,
    )

    return (
        contextual_precision,
        contextual_recall,
        contextual_relevancy,
    )


# --------------------------------------------------
# EVALUATE RETRIEVED CHUNKS
# --------------------------------------------------

def main():

    retrieval_results = load_retrieval_results()

    (
        contextual_precision,
        contextual_recall,
        contextual_relevancy,
    ) = create_metrics()

    evaluation_results = []

    for index, item in enumerate(retrieval_results, start=1):

        question = item["question"]

        ground_truth = item.get("ground_truth")

        retrieved_chunks = item.get("retrieved_chunks", [])

        retrieval_context = [
            chunk["page_content"]
            for chunk in retrieved_chunks
            if chunk.get("page_content")
        ]

        print("\n" + "=" * 60)
        print(f"QUESTION {index}/{len(retrieval_results)}")
        print("=" * 60)

        print("Question:", question)
        print("Retrieved chunks:", len(retrieval_context))

        # ------------------------------------------
        # CHECK GROUND TRUTH
        # ------------------------------------------

        if not ground_truth:

            print("Skipping: ground_truth is missing.")

            evaluation_results.append({
                "question_id": item.get("question_id"),
                "question": question,
                "status": "skipped",
                "reason": "Missing ground_truth",
            })

            continue

        # ------------------------------------------
        # CREATE DEEPEVAL TEST CASE
        # ------------------------------------------

        test_case = LLMTestCase(
            input=question,

            # Ground truth is used as a proxy output
            # because this experiment evaluates retrieval only.
            actual_output=ground_truth,

            expected_output=ground_truth,

            retrieval_context=retrieval_context,
        )

        # ------------------------------------------
        # RUN DEEPEVAL METRICS
        # ------------------------------------------

        contextual_precision.measure(test_case)

        contextual_recall.measure(test_case)

        contextual_relevancy.measure(test_case)

        # ------------------------------------------
        # COLLECT RESULTS
        # ------------------------------------------

        result = {

            "question_id": item.get("question_id"),

            "question": question,

            "retrieved_context_count": len(retrieval_context),

            "contextual_precision": contextual_precision.score,
            "contextual_precision_reason": contextual_precision.reason,

            "contextual_recall": contextual_recall.score,
            "contextual_recall_reason": contextual_recall.reason,

            "contextual_relevancy": contextual_relevancy.score,
            "contextual_relevancy_reason": contextual_relevancy.reason,

            "status": "evaluated",
        }

        evaluation_results.append(result)

        print("\nEvaluation Scores:")

        print(
            "Contextual Precision:",
            contextual_precision.score,
        )

        print(
            "Contextual Recall:",
            contextual_recall.score,
        )

        print(
            "Contextual Relevancy:",
            contextual_relevancy.score,
        )

    # ----------------------------------------------
    # SAVE EVALUATION RESULTS
    # ----------------------------------------------

    with open(OUTPUT_PATH, "w", encoding="utf-8") as f:

        json.dump(
            evaluation_results,
            f,
            indent=4,
            ensure_ascii=False,
        )

    print("\n" + "=" * 60)
    print("DEEPEVAL EVALUATION COMPLETED")
    print("=" * 60)

    print("Total questions:", len(retrieval_results))

    print(
        "Successfully evaluated:",
        sum(
            result["status"] == "evaluated"
            for result in evaluation_results
        ),
    )

    print("Results saved to:", OUTPUT_PATH)


# --------------------------------------------------
# RUN
# --------------------------------------------------

if __name__ == "__main__":
    main()
