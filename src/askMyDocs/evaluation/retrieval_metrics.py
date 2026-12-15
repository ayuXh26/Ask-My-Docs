
from deepeval.metrics import (
    ContextualPrecisionMetric,
    ContextualRecallMetric,
    ContextualRelevancyMetric,
)
from deepeval.test_case import LLMTestCase


def create_test_case(result):
    retrieved_contexts = [
        item["text"]
        for item in result["retrieved_contexts"]
    ]

    return LLMTestCase(
        input=result["question"],
        actual_output="\n\n".join(retrieved_contexts),
        expected_output=result["ground_truth"],
        retrieval_context=retrieved_contexts,
    )


def create_retrieval_metrics():
    return [
        ContextualPrecisionMetric(threshold=0.7),
        ContextualRecallMetric(threshold=0.7),
        ContextualRelevancyMetric(threshold=0.7),
    ]
