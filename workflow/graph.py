"""LangGraph Fan-Out / Fan-In StateGraph builder for the Multi-Specialist Closed-Loop Review Workflow."""

from __future__ import annotations

from typing import Optional

from langchain_core.language_models import BaseChatModel
from langgraph.graph import END, START, StateGraph

from agents.coder_agent import CoderAgent
from agents.fixer_agent import FixerAgent
from agents.reviewer_agent import (
    LogicEdgeReviewerAgent,
    SecurityAuditorAgent,
    StyleMaintainabilityAgent,
)
from agents.tester_agent import TesterAgent
from agents.verifier import CodeVerifier
from workflow.config import WorkflowConfig, create_llm
from workflow.nodes import WorkflowNodes, route_entry, should_continue_fixing
from workflow.state import CodeReviewState


def build_workflow(
    config: WorkflowConfig,
    llm_override: Optional[BaseChatModel] = None,
):
    """Compile the parallel multi-specialist closed-loop code review StateGraph.

    Graph topology:
        START -> (generate: coder | review_only: verifier)
        coder -> verifier -> tester
        tester -> [security_reviewer, logic_reviewer, style_reviewer]   (parallel fan-out)
        [security_reviewer, logic_reviewer, style_reviewer] -> arbitrator (fan-in)
        arbitrator -> (fix: fixer | end: END)
        fixer -> verifier   (closed-loop re-verification & re-review)
    """
    llm = llm_override or create_llm(config)
    nodes = WorkflowNodes(
        config=config,
        coder=CoderAgent(llm),
        verifier=CodeVerifier(),
        tester=TesterAgent(llm),
        security_reviewer=SecurityAuditorAgent(llm),
        logic_reviewer=LogicEdgeReviewerAgent(llm),
        style_reviewer=StyleMaintainabilityAgent(llm),
        fixer=FixerAgent(llm),
    )

    graph = StateGraph(CodeReviewState)
    graph.add_node("coder", nodes.coder_node)
    graph.add_node("verifier", nodes.verifier_node)
    graph.add_node("tester", nodes.tester_node)
    graph.add_node("security_reviewer", nodes.security_reviewer_node)
    graph.add_node("logic_reviewer", nodes.logic_reviewer_node)
    graph.add_node("style_reviewer", nodes.style_reviewer_node)
    graph.add_node("arbitrator", nodes.arbitrator_node)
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
    graph.add_edge("verifier", "tester")

    # Parallel Fan-Out to 3 Specialist Reviewers
    graph.add_edge("tester", "security_reviewer")
    graph.add_edge("tester", "logic_reviewer")
    graph.add_edge("tester", "style_reviewer")

    # Fan-In to ReviewArbitrator
    graph.add_edge(["security_reviewer", "logic_reviewer", "style_reviewer"], "arbitrator")

    graph.add_conditional_edges(
        "arbitrator",
        should_continue_fixing,
        {
            "fix": "fixer",
            "end": END,
        },
    )
    graph.add_edge("fixer", "verifier")

    return graph.compile()
