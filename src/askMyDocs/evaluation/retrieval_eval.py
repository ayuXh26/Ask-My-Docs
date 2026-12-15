
import json
from pathlib import Path
import time

from langchain.chat_models import init_chat_model
from deepeval.models import DeepEvalBaseLLM
from deepeval.metrics import (
    ContextualPrecisionMetric,
    ContextualRecallMetric,
    ContextualRelevancyMetric,
)

from src.askMyDocs.evaluation.retrieval_metrics import create_test_case


# File paths
RESULTS_DIR = Path(__file__).parent / "retrieval_results"

INPUT_PATH = RESULTS_DIR / "queryDecomposition_350_50.json"
OUTPUT_PATH = RESULTS_DIR / "deepeval_results_queryDecomposition.json"


# OpenAI evaluation model
class OpenAIEvaluationModel(DeepEvalBaseLLM):

    def __init__(self):
        self.model = init_chat_model(
            "gpt-4.1-mini",
            model_provider="openai",
            temperature=0,
        )

    def load_model(self):
        return self.model

    def generate(self, prompt: str) -> str:
        response = self.model.invoke(prompt)
        return response.content

    async def a_generate(self, prompt: str) -> str:
        response = await self.model.ainvoke(prompt)
        return response.content

    def get_model_name(self):
        return "OpenAI GPT-4.1-mini"


def run_evaluation():

    # 1. Load retrieval results
    with open(INPUT_PATH, "r", encoding="utf-8") as file:
        results = json.load(file)

    # 2. Keep only answerable questions
    results = [
        result for result in results
        if result["question_type"] != "out_of_context"
    ]

    print(f"Questions to evaluate: {len(results)}")

    # 3. Load previously evaluated results
    if OUTPUT_PATH.exists():
        with open(OUTPUT_PATH, "r", encoding="utf-8") as file:
            evaluation_results = json.load(file)
    else:
        evaluation_results = []

    completed_ids = {
        result["id"] for result in evaluation_results
    }

    print(f"Already evaluated: {len(completed_ids)}")

    # 4. Initialize evaluation model
    evaluation_model = OpenAIEvaluationModel()

    # 5. Create evaluation metrics
    metrics = [
        ContextualPrecisionMetric(threshold=0.7, model=evaluation_model),
        ContextualRecallMetric(threshold=0.7, model=evaluation_model),
        ContextualRelevancyMetric(threshold=0.7, model=evaluation_model),
    ]

    # 6. Evaluate remaining questions
    for result in results:

        if result["id"] in completed_ids:
            print(f"Skipping {result['id']} - already evaluated")
            continue

        print(f"\nEvaluating: {result['id']}")

        test_case = create_test_case(result)

        scores = {}

        for metric in metrics:

            metric.measure(test_case)

            scores[metric.__class__.__name__] = {
                "score": metric.score,
                "reason": metric.reason,
                "success": metric.is_successful(),
            }

            print(f"{metric.__class__.__name__}: {metric.score:.4f}")

            time.sleep(12)

        evaluation_results.append({
            "id": result["id"],
            "question_type": result["question_type"],
            "question": result["question"],
            "metrics": scores,
        })

        completed_ids.add(result["id"])

        # Save after every question
        OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)

        with open(OUTPUT_PATH, "w", encoding="utf-8") as file:
            json.dump(
                evaluation_results,
                file,
                indent=4,
                ensure_ascii=False,
            )

    print("\nEvaluation completed!")
    print(f"Total evaluated: {len(evaluation_results)}")
    print(f"Results saved at: {OUTPUT_PATH}")


if __name__ == "__main__":
    run_evaluation()
