
import asyncio
import json
from pathlib import Path

from cohere.errors import TooManyRequestsError
from langchain_core.messages import HumanMessage

from src.askMyDocs.graph.builder import build_graph


# File paths
EVALUATION_DIR = Path(__file__).parent
DATASET_PATH = EVALUATION_DIR / "eval_dataset.json"

RESULTS_DIR = EVALUATION_DIR / "retrieval_results"
OUTPUT_PATH = RESULTS_DIR / "queryDecomposition_350_50.json"


async def generate_retrieval_results():

    # Load dataset
    with open(DATASET_PATH, "r", encoding="utf-8") as file:
        dataset = json.load(file)["test_cases"]

    # Load existing results
    if OUTPUT_PATH.exists():
        with open(OUTPUT_PATH, "r", encoding="utf-8") as file:
            results = json.load(file)
    else:
        results = []

    completed_ids = [item["id"] for item in results]

    print(f"Total questions: {len(dataset)}")
    print(f"Already completed: {len(completed_ids)}")

    # Initialize graph
    graph = build_graph()

    for item in dataset:

        # Skip completed questions
        if item["id"] in completed_ids:
            print(f"Skipping {item['id']} - already completed")
            continue

        question = item["question"]

        print(f"\nProcessing: {item['id']}")
        print(f"Question: {question}")

        initial_state = {
            "question": question,
            "messages": [HumanMessage(content=question)],
        }

        # Execute LangGraph with rate-limit handling
        while True:
            try:
                result = await graph.ainvoke(
                    initial_state,
                    config={
                        "configurable": {
                            "thread_id": f"retrieval-eval-{item['id']}"
                        }
                    },
                )
                break

            except TooManyRequestsError:
                print("Cohere rate limit reached. Waiting 30 seconds...")
                await asyncio.sleep(30)

        # Extract retrieved documents
        documents = result.get("retrieved_chunks", [])

        retrieved_contexts = [
            {
                "text": doc.page_content,
                "metadata": doc.metadata
            }
            for doc in documents
        ]

        # Store result
        results.append({
            "id": item["id"],
            "question_type": item["question_type"],
            "question": question,
            "ground_truth": item["ground_truth"],
            "route": result.get("route"),
            "needs_decomposition": result.get("needs_decomposition"),
            "subqueries": result.get("subqueries", []),
            "answer": result.get("answer", ""),
            "retrieved_contexts": retrieved_contexts
        })

        # Save results after every question
        RESULTS_DIR.mkdir(parents=True, exist_ok=True)

        with open(OUTPUT_PATH, "w", encoding="utf-8") as file:
            json.dump(
                results,
                file,
                indent=4,
                ensure_ascii=False
            )

        completed_ids.append(item["id"])

        print(f"Route: {result.get('route')}")
        print(f"Subqueries: {result.get('subqueries', [])}")
        print(f"Retrieved: {len(documents)} documents")
        print(f"Saved: {len(results)} questions")

        # Wait before the next Cohere request
        await asyncio.sleep(10)

    print("\nRetrieval generation completed!")
    print(f"Total completed: {len(results)}")
    print(f"Results saved at: {OUTPUT_PATH}")


if __name__ == "__main__":
    asyncio.run(generate_retrieval_results())
