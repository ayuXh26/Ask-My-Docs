from pydantic import BaseModel, Field
from src.askMyDocs.LLM.llm import create_llm
from src.askMyDocs.prompts.prompt import decompose_prompt

llm = create_llm()


class QueryDecomposition(BaseModel):

    subqueries: list[str] = Field(
        description=(
            "A list of independent search queries that together "
            "cover all the information needed to answer the original question."
        )
    )

decompose_chain = decompose_prompt | llm.with_structured_output(
    QueryDecomposition,
    method="json_schema",
)


def decompose_query_node(state):

    question = (
        state.get("standalone_question")
        or state.get("question")
        or ""
    )

    if not question:
        raise ValueError("No question available for decomposition.")

    result = decompose_chain.invoke({
        "question": question
    })

    return {
        "subqueries": result.subqueries
    }