
from pydantic import BaseModel, Field

from src.askMyDocs.LLM.llm import create_llm
from src.askMyDocs.prompts.prompt import query_classifier_prompt


llm = create_llm()


class QueryClassification(BaseModel):

    needs_decomposition: bool = Field(
        description=(
            "True if the question requires independently retrieving "
            "information from multiple distinct topics or sources. "
            "False if one retrieval query can adequately answer it."
        )
    )

    reason: str = Field(
        description="Brief explanation for the classification."
    )


classifier_chain = query_classifier_prompt | llm.with_structured_output(
    QueryClassification,
    method="json_schema"
)


def query_classifier_node(state):

    question = (
        state.get("standalone_question")
        or state.get("question")
        or ""
    )

    if not question:
        raise ValueError("No question available for classification.")

    result = classifier_chain.invoke({
        "question": question
    })

    return {
        "needs_decomposition": result.needs_decomposition,
        "classification_reason": result.reason,
    }
