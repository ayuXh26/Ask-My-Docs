
from src.askMyDocs.state.graph_state import graphState


def evaluation_decision_node(state: graphState) -> dict:

    evaluation = state.get("evaluation_result")

    if not evaluation:
        raise ValueError("Answer evaluation result is missing.")

    retry_count = state.get("retry_count", 0)
    max_retries = state.get("max_retries", 2)

    current_answer = state.get("answer", "")
    current_score = evaluation.get("score", 0.0)

    best_score = state.get("best_score", 0.0)
    best_answer = state.get("best_answer", "")
    best_citations = state.get("best_citations", [])

    updates = {}

    # 1. Preserve the best answer so far.
    if current_score >= best_score:
        best_score = current_score
        best_answer = current_answer
        best_citations = state.get("citations", [])

        updates.update({
            "best_score": best_score,
            "best_answer": best_answer,
            "best_citations": best_citations,
        })

    # 2. Accept a satisfactory answer.
    if evaluation.get("is_satisfactory"):
        updates["next_action"] = "finish"

    # 3. Stop when retry limit is reached.
    elif retry_count >= max_retries:
        updates.update({
            "answer": best_answer or current_answer,
            "citations": best_citations,
            "next_action": "finish",
        })

    # 4. Otherwise, select the next retry action.
    else:
        suggested_action = evaluation.get("suggested_action")

        action_mapping = {
            "search_documents": "retry_documents",
            "search_web": "search_web",
            "regenerate": "retry_combined",
        }

        if suggested_action not in action_mapping:
            raise ValueError(
                f"Invalid evaluator action: {suggested_action}"
            )

        updates["next_action"] = action_mapping[suggested_action]
        updates["retry_count"] = retry_count + 1

    return updates


def route_after_evaluation(state: graphState) -> str:

    if state.get("next_action") == "finish":
        return "finish"

    return "retry"
