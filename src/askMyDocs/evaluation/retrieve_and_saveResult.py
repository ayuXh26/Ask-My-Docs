
import asyncio
import json
from pathlib import Path

from src.askMyDocs.nodes.decompose_query import decompose_chain
from src.askMyDocs.retrieval.multi_query_retrieval import (
    create_multi_query_retriever,
)


# --------------------------------------------------
# PATHS
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent

DATASET_PATH = BASE_DIR / "eval_dataset.json"

OUTPUT_DIR = BASE_DIR / "retrieval_result"

OUTPUT_PATH = (
    OUTPUT_DIR / "retrieval_results_350_50_decomposition.json"
)


# --------------------------------------------------
# INITIALIZE RETRIEVER
# --------------------------------------------------

retrieve_multiple_queries = create_multi_query_retriever()


# --------------------------------------------------
# LOAD DATASET
# --------------------------------------------------

def load_dataset():

    with open(DATASET_PATH, "r", encoding="utf-8") as f:
        data = json.load(f)

    print("\n========== DATASET STRUCTURE ==========")
    print("Dataset type:", type(data).__name__)

    if isinstance(data, dict):
        print("Dataset keys:", list(data.keys()))

        for key, value in data.items():
            if isinstance(value, list):
                print(f"\nFound list under key: {key}")
                print("Number of entries:", len(value))
                print("\nFirst entry:")
                print(json.dumps(value[0], indent=4)[:2000] if value else "Empty list")

                return value

    elif isinstance(data, list):
        print("Number of questions:", len(data))
        print("\nFirst entry:")
        print(json.dumps(data[0], indent=4)[:2000] if data else "Empty list")

        return data

    raise ValueError(
        "Dataset must be a JSON list or contain a list of questions."
    )


# --------------------------------------------------
# GET QUESTION
# --------------------------------------------------

def get_question(item):

    question = (
        item.get("question")
        or item.get("query")
        or item.get("input")
    )

    if not question:
        raise ValueError(
            f"Could not find question field in dataset entry: {item}"
        )

    return question


# --------------------------------------------------
# SERIALIZE DOCUMENTS
# --------------------------------------------------

def serialize_document(doc):

    return {
        "page_content": doc.page_content,
        "metadata": doc.metadata,
    }


# --------------------------------------------------
# MAIN RETRIEVAL PIPELINE
# --------------------------------------------------

async def main():

    dataset = load_dataset()

    results = []

    print("\n========== RETRIEVAL STARTED ==========")
    print("Total questions:", len(dataset))

    for index, item in enumerate(dataset, start=1):

        question = get_question(item)

        print("\n" + "=" * 60)
        print(f"QUESTION {index}/{len(dataset)}")
        print("=" * 60)

        print("Question:", question)

        # ------------------------------------------
        # STEP 1: QUERY DECOMPOSITION
        # ------------------------------------------

        decomposition = decompose_chain.invoke({
            "question": question
        })

        subqueries = decomposition.subqueries

        print("\nGenerated subqueries:")

        for query in subqueries:
            print("-", query)

        # ------------------------------------------
        # STEP 2: MULTI-QUERY RETRIEVAL
        # ------------------------------------------

        retrieved_docs = await retrieve_multiple_queries(
            subqueries=subqueries,
            original_question=question,
        )

        print("\nRetrieved chunks:", len(retrieved_docs))

        # ------------------------------------------
        # STEP 3: SAVE RESULTS
        # ------------------------------------------

        results.append({

            "question_id": item.get(
                "id",
                f"question_{index:02d}"
            ),

            "question": question,

            "ground_truth": item.get("ground_truth"),

            "subqueries": subqueries,

            "retrieved_chunks": [
                serialize_document(doc)
                for doc in retrieved_docs
            ],

        })

    # ----------------------------------------------
    # STEP 4: SAVE JSON
    # ----------------------------------------------

    with open(OUTPUT_PATH, "w", encoding="utf-8") as f:

        json.dump(
            results,
            f,
            indent=4,
            ensure_ascii=False,
        )

    print("\n" + "=" * 60)
    print("RETRIEVAL COMPLETED")
    print("=" * 60)

    print("Total questions:", len(results))
    print("Output file:", OUTPUT_PATH)


# --------------------------------------------------
# RUN
# --------------------------------------------------

if __name__ == "__main__":

    asyncio.run(main())
