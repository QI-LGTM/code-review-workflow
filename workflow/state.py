"""Typed state definitions and Pydantic schemas for the parallel multi-agent review workflow."""

from __future__ import annotations

import operator
from typing import Annotated, Any, Dict, List, Literal, Optional, TypedDict

from pydantic import BaseModel, Field

SeverityLevel = Literal["Critical", "Warning", "Info"]


class ReviewIssue(BaseModel):
    """Structured code review finding."""

    severity: SeverityLevel = Field(default="Warning", description="问题严重程度：Critical / Warning / Info")
    category: str = Field(default="Logic", description="问题类别：Syntax / Logic / Security / Style / Runtime / Test")
    line: Optional[int] = Field(default=None, description="相关行号（可选）")
    description: str = Field(..., description="问题描述")
    suggestion: str = Field(default="", description="修复建议")
    source: str = Field(default="llm", description="来源：static / runtime / tester / security / logic / style")


class VerificationReport(BaseModel):
    """Deterministic static analysis and sandboxed execution verification report."""

    syntax_ok: bool = True
    static_issues: List[ReviewIssue] = Field(default_factory=list)
    executed: bool = False
    exec_ok: bool = True
    stdout: str = ""
    stderr: str = ""
    elapsed_ms: int = 0

    def has_blocking_errors(self) -> bool:
        if not self.syntax_ok:
            return True
        if self.executed and not self.exec_ok:
            return True
        return any(issue.severity == "Critical" for issue in self.static_issues)


class TestExecutionReport(BaseModel):
    """Adversarial pytest generation and execution report produced by TesterAgent."""

    __test__ = False

    enabled: bool = False
    generated_test_code: str = ""
    passed: bool = True
    passed_count: int = 0
    failed_count: int = 0
    output: str = ""
    elapsed_ms: int = 0


class CodeReviewState(TypedDict, total=False):
    """Global shared state passed across LangGraph nodes (supports parallel specialist fan-out)."""

    mode: str  # "generate" | "review_only"
    requirement: str
    initial_code: str
    current_code: str
    verification: Dict[str, Any]
    test_report: Dict[str, Any]
    security_issues: List[Dict[str, Any]]
    logic_issues: List[Dict[str, Any]]
    style_issues: List[Dict[str, Any]]
    review_issues: List[Dict[str, Any]]
    review_passed: bool
    review_summary: str
    quality_score: int
    iteration: int
    max_iterations: int
    iteration_history: Annotated[List[Dict[str, Any]], operator.add]
    logs: Annotated[List[str], operator.add]
