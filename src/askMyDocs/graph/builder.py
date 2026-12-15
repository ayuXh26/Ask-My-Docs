
from langgraph.graph import StateGraph, START, END
from langgraph.checkpoint.memory import MemorySaver
from langgraph.prebuilt import ToolNode, tools_condition

from src.askMyDocs.state.graph_state import graphState

# Existing nodes
from src.askMyDocs.nodes.rewrite import rewrite_node
from src.askMyDocs.nodes.retrieve import retrieve_node
from src.askMyDocs.nodes.generate import generate_node
from src.askMyDocs.nodes.citation_veriffication import (
    citation_verification_node,
)
from src.askMyDocs.nodes.router import router_node
from src.askMyDocs.nodes.out_of_scope import out_of_scope_node
from src.askMyDocs.nodes.web_search import web_search_node
from src.askMyDocs.nodes.web_generate import web_generate_node
from src.askMyDocs.nodes.direct_response import direct_response_node
from src.askMyDocs.nodes.query_classifier import query_classifier_node

# New multi-query nodes
from src.askMyDocs.nodes.decompose_query import decompose_query_node
from src.askMyDocs.nodes.multi_query_retrieve import (
    multi_query_retrieve_node,
)

# Evaluation nodes
from src.askMyDocs.nodes.answer_evaluator import answer_evaluator_node
from src.askMyDocs.nodes.evaluation_decision import (
    evaluation_decision_node,
    route_after_evaluation,
)

# Agent
from src.askMyDocs.agents.agent import agent_node
from src.askMyDocs.tools.tools import search_documents, search_web


def route_after_router(state: graphState):
    return state["route"]


def build_graph():

    graph = StateGraph(graphState)

    # -------------------------
    # Register nodes
    # -------------------------

    graph.add_node("rewrite", rewrite_node)
    graph.add_node("query_classifier", query_classifier_node)
    graph.add_node("router", router_node)

    # Standard RAG
    graph.add_node("retrieve", retrieve_node)

    # Multi-query RAG
    graph.add_node("decompose_query", decompose_query_node)
    graph.add_node("multi_query_retrieve", multi_query_retrieve_node)

    graph.add_node("generate", generate_node)
    graph.add_node(
        "citation_verification",
        citation_verification_node,
    )

    # Other routes
    graph.add_node("out_of_scope", out_of_scope_node)
    graph.add_node("web_search", web_search_node)
    graph.add_node("web_generate", web_generate_node)
    graph.add_node("direct_response", direct_response_node)

    # Agent nodes
    graph.add_node("agent", agent_node)
    graph.add_node(
        "agent_tools",
        ToolNode([search_documents, search_web]),
    )

    # Evaluation nodes
    graph.add_node("answer_evaluator", answer_evaluator_node)
    graph.add_node(
        "evaluation_decision",
        evaluation_decision_node,
    )

    # -------------------------
    # Entry point
    # -------------------------

    graph.add_edge(START, "rewrite")
    graph.add_edge("rewrite", "query_classifier")
    graph.add_edge("query_classifier", "router")

    # -------------------------
    # Router
    # -------------------------

    graph.add_conditional_edges(
        "router",
        route_after_router,
        {
            "retrieve": "retrieve",
            "decompose_query": "decompose_query",
            "direct": "direct_response",
            "web_search": "web_search",
            "out_of_scope": "out_of_scope",
            "agent": "agent",
        },
    )

    # -------------------------
    # Standard RAG
    # -------------------------

    graph.add_edge("retrieve", "generate")

    # -------------------------
    # Multi-query RAG
    # -------------------------

    graph.add_edge("decompose_query", "multi_query_retrieve")
    graph.add_edge("multi_query_retrieve", "generate")

    # -------------------------
    # Shared generation and citations
    # -------------------------

    graph.add_edge("generate", "citation_verification")
    graph.add_edge("citation_verification", END)

    # -------------------------
    # Direct response
    # -------------------------

    graph.add_edge("direct_response", END)

    # -------------------------
    # Out of scope
    # -------------------------

    graph.add_edge("out_of_scope", END)

    # -------------------------
    # Web search
    # -------------------------

    graph.add_edge("web_search", "web_generate")
    graph.add_edge("web_generate", END)

    # -------------------------
    # ReAct Agent
    # -------------------------

    graph.add_conditional_edges(
        "agent",
        tools_condition,
        {
            "tools": "agent_tools",
            END: "answer_evaluator",
        },
    )

    graph.add_edge("agent_tools", "agent")

    # -------------------------
    # Answer Evaluation
    # -------------------------

    graph.add_edge(
        "answer_evaluator",
        "evaluation_decision",
    )

    graph.add_conditional_edges(
        "evaluation_decision",
        route_after_evaluation,
        {
            "retry": "agent",
            "finish": "citation_verification",
        },
    )

    # -------------------------
    # Compile graph
    # -------------------------

    memory = MemorySaver()

    return graph.compile(checkpointer=memory)
