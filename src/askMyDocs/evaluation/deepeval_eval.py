import json
from pathlib import Path
from deepeval import evaluate
from deepeval.metrics import (
    ContextualPrecisionMetric,
    ContextualRecallMetric,
    ContextualRelevancyMetric,
    AnswerRelevancyMetric,
    FaithfulnessMetric,
)
from deepeval.test_case import LLMTestCase

from src.askMyDocs.rag_chain.rag_chain import create_rag_chain


DATASET_PATH = path = Path(__file__).parent / "eval_dataset.json"


def load_dataset():
    with open(DATASET_PATH, "r", encoding="utf-8") as f:
        data = json.load(f)

    return data["test_cases"]


def run_rag(question, chain):
    result = chain.invoke(question)

    answer = result["answer"].content

    documents = result["documents"]

    retrieval_context = [
        document.page_content
        for document in result["documents"]
    ]

    return answer, documents, retrieval_context


def build_test_cases():
    dataset = load_dataset()
    chain = create_rag_chain()

    test_cases = []

    for item in dataset:

        question = item["question"]

        result = chain.invoke(question)

        answer = result["answer"].content

        retrieval_context = [
            doc.page_content
            for doc in result["documents"]
        ]

        test_case = LLMTestCase(
            input=question,
            actual_output=answer,
            expected_output=item["ground_truth"],
            retrieval_context=retrieval_context,
        )

        test_cases.append(test_case)

        print(f"Processed: {item['id']}")

    return test_cases


def run_evaluation():

    test_cases = build_test_cases()

    metrics = [
        ContextualPrecisionMetric(
            threshold=0.5,
            include_reason=True,
        ),

        ContextualRecallMetric(
            threshold=0.5,
            include_reason=True,
        ),

        ContextualRelevancyMetric(
            threshold=0.5,
            include_reason=True,
        ),

        AnswerRelevancyMetric(
            threshold=0.5,
            include_reason=True,
        ),

        FaithfulnessMetric(
            threshold=0.5,
            include_reason=True,
        ),
    ]

    results = evaluate(
        test_cases=test_cases,
        metrics=metrics,
    )

    return results


if __name__ == "__main__":
    run_evaluation()