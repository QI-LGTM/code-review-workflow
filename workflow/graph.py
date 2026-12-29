"""LangGraph StateGraph builder for the iterative multi-agent code review workflow."""

from __future__ import annotations

from typing import Optional

from langchain_core.language_models import BaseChatModel
from langgraph.graph import END, START, StateGraph

from agents.coder_agent import CoderAgent
from agents.fixer_agent import FixerAgent
from agents.reviewer_agent import ReviewerAgent
from agents.verifier import CodeVerifier
from workflow.config import WorkflowConfig, create_llm
from workflow.nodes import WorkflowNodes, route_entry, should_continue_fixing
from workflow.state import CodeReviewState


def build_workflow(
    config: WorkflowConfig,
    llm_override: Optional[BaseChatModel] = None,
):
    """Compile the closed-loop multi-agent code review StateGraph.

    Graph topology:
        START -> (generate: coder | review_only: verifier)
        coder -> verifier -> reviewer
        reviewer -> (fix: fixer | end: END)
        fixer -> verifier   (closed-loop re-verification & re-review)
    """
    llm = llm_override or create_llm(config)
    nodes = WorkflowNodes(
        config=config,
        coder=CoderAgent(llm),
        verifier=CodeVerifier(),
        reviewer=ReviewerAgent(llm),
        fixer=FixerAgent(llm),
    )

    graph = StateGraph(CodeReviewState)
    graph.add_node("coder", nodes.coder_node)
    graph.add_node("verifier", nodes.verifier_node)
    graph.add_node("reviewer", nodes.reviewer_node)
    graph.add_node("fixer", nodes.fixer_node)

    graph.add_conditional_edges(
        START,
        route_entry,
        {
            "generate": "coder",
            "review_only": "verifier",
        },
    )
    graph.add_edge("coder", "verifier")
    graph.add_edge("verifier", "reviewer")
    graph.add_conditional_edges(
        "reviewer",
        should_continue_fixing,
        {
            "fix": "fixer",
            "end": END,
        },
    )
    graph.add_edge("fixer", "verifier")

    return graph.compile()
