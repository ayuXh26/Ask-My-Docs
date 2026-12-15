from langchain_core import documents

from src.askMyDocs.evaluation.deepeval_eval import load_dataset
from src.askMyDocs.evaluation.deepeval_eval import run_rag
from src.askMyDocs.evaluation.deepeval_eval import build_test_cases
from src.askMyDocs.evaluation.deepeval_eval import run_evaluation
from src.askMyDocs.rag_chain.rag_chain import create_rag_chain
from deepeval.test_case import LLMTestCase
from deepeval import evaluate
from deepeval.metrics import FaithfulnessMetric, ContextualRelevancyMetric, ContextualRecallMetric, AnswerRelevancyMetric, ContextualPrecisionMetric

def build_test_cases():
    dataset = load_dataset()
    chain = create_rag_chain()

    test_cases = []

    for item in dataset:

        question = item["question"]

        answer, documents, retrieval_context = run_rag(
            question,
            chain
        )

        test_case = LLMTestCase(
            input=question,
            actual_output=answer,
            expected_output=item["ground_truth"],
            retrieval_context=retrieval_context,
        )

        test_cases.append(test_case)

        print(f"\nProcessed: {item['id']}")
        print(f"Question: {question}")
        print(f"Answer: {answer}")
        print(f"Retrieved documents: {len(retrieval_context)}")

    return test_cases

if __name__ == "__main__":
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

evaluate(
    test_cases=test_cases,
    metrics=metrics,
)