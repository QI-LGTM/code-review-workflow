"""LangGraph node adapters connecting domain agents to shared workflow state."""

from __future__ import annotations

import difflib
import time
from typing import Any, Dict, List

from agents.coder_agent import CoderAgent
from agents.fixer_agent import FixerAgent
from agents.reviewer_agent import ReviewerAgent
from agents.verifier import CodeVerifier
from workflow.config import WorkflowConfig
from workflow.state import CodeReviewState, ReviewIssue, VerificationReport


class WorkflowNodes:
    """Binds domain agents and verifier into LangGraph state-transition nodes."""

    def __init__(
        self,
        config: WorkflowConfig,
        coder: CoderAgent,
        verifier: CodeVerifier,
        reviewer: ReviewerAgent,
        fixer: FixerAgent,
    ) -> None:
        self.config = config
        self.coder = coder
        self.verifier = verifier
        self.reviewer = reviewer
        self.fixer = fixer

    def coder_node(self, state: CodeReviewState) -> Dict[str, Any]:
        started = time.perf_counter()
        code = self.coder.run(state.get("requirement", ""))
        elapsed_ms = int((time.perf_counter() - started) * 1000)
        return {
            "initial_code": code,
            "current_code": code,
            "logs": [f"[CoderAgent] 初始代码生成完成（{len(code.splitlines())} 行，耗时 {elapsed_ms} ms）"],
        }

    def verifier_node(self, state: CodeReviewState) -> Dict[str, Any]:
        code = state.get("current_code", "")
        report = self.verifier.verify(
            code=code,
            enable_execution=self.config.enable_execution_check,
            timeout=self.config.execution_timeout,
        )
        exec_note = (
            f"沙箱运行{'通过' if report.exec_ok else '失败'}（{report.elapsed_ms} ms）"
            if report.executed
            else "未执行沙箱运行"
        )
        log_line = (
            f"[CodeVerifier] 语法{'通过' if report.syntax_ok else '失败'} | "
            f"静态发现 {len(report.static_issues)} 项 | {exec_note}"
        )
        return {
            "verification": report.model_dump(),
            "logs": [log_line],
        }

    def reviewer_node(self, state: CodeReviewState) -> Dict[str, Any]:
        started = time.perf_counter()
        current_iter = int(state.get("iteration", 0)) + 1
        code = state.get("current_code", "")
        verification = VerificationReport.model_validate(state.get("verification") or {})

        passed, summary, issues = self.reviewer.run(
            code=code,
            requirement=state.get("requirement", ""),
            verification=verification,
        )
        elapsed_ms = int((time.perf_counter() - started) * 1000)
        serialized_issues = [issue.model_dump() for issue in issues]

        critical_cnt = sum(1 for i in issues if i.severity == "Critical")
        warning_cnt = sum(1 for i in issues if i.severity == "Warning")
        info_cnt = sum(1 for i in issues if i.severity == "Info")

        record = {
            "iteration": current_iter,
            "code": code,
            "passed": passed,
            "summary": summary,
            "issues": serialized_issues,
            "verification": verification.model_dump(),
            "elapsed_ms": elapsed_ms,
        }

        status_label = "通过" if passed else "未通过"
        log_line = (
            f"[ReviewerAgent] 第 {current_iter} 轮审查{status_label}（耗时 {elapsed_ms} ms）"
            f"：Critical={critical_cnt}, Warning={warning_cnt}, Info={info_cnt}"
        )
        return {
            "iteration": current_iter,
            "review_passed": passed,
            "review_summary": summary,
            "review_issues": serialized_issues,
            "iteration_history": [record],
            "logs": [log_line],
        }

    def fixer_node(self, state: CodeReviewState) -> Dict[str, Any]:
        started = time.perf_counter()
        code = state.get("current_code", "")
        issues = [ReviewIssue.model_validate(item) for item in state.get("review_issues", [])]
        verification = VerificationReport.model_validate(state.get("verification") or {})

        fixed_code = self.fixer.run(
            code=code,
            requirement=state.get("requirement", ""),
            issues=issues,
            verification=verification,
        )
        elapsed_ms = int((time.perf_counter() - started) * 1000)
        current_iter = int(state.get("iteration", 1))
        return {
            "current_code": fixed_code,
            "logs": [f"[FixerAgent] 完成第 {current_iter} 轮代码修复（{len(fixed_code.splitlines())} 行，耗时 {elapsed_ms} ms），送回复审"],
        }


def route_entry(state: CodeReviewState) -> str:
    """Choose entry node: generate code from requirement or review existing code directly."""
    return "review_only" if state.get("mode") == "review_only" else "generate"


def should_continue_fixing(state: CodeReviewState) -> str:
    """Loop to fixer if review failed and max_iterations has not been reached."""
    if state.get("review_passed", False):
        return "end"
    current_iter = int(state.get("iteration", 1))
    max_iters = int(state.get("max_iterations", 3))
    if current_iter >= max_iters:
        return "end"
    return "fix"


def compute_unified_diff(initial_code: str, final_code: str) -> str:
    """Compute a unified diff comparing initial code and final repaired code."""
    diff_lines = list(
        difflib.unified_diff(
            initial_code.splitlines(keepends=True),
            final_code.splitlines(keepends=True),
            fromfile="initial_code.py",
            tofile="final_code.py",
            lineterm="",
        )
    )
    return "".join(diff_lines).strip()


def render_markdown_report(state: Dict[str, Any]) -> str:
    """Export a clean Markdown report of the multi-agent review workflow run."""
    lines: List[str] = [
        "# 多 Agent 代码审查工作流报告",
        "",
        f"- **运行模式**：{'需求生成 + 闭环审查' if state.get('mode') != 'review_only' else '已有代码直接审查修复'}",
        f"- **最终结论**：{'✅ 审查通过' if state.get('review_passed') else '⚠️ 达到最大迭代次数仍存在待处理项'}",
        f"- **总审查轮次**：{state.get('iteration', 0)} / {state.get('max_iterations', 3)}",
        f"- **总结**：{state.get('review_summary', '')}",
        "",
    ]

    if state.get("requirement"):
        lines.extend(["## 需求描述", "", state["requirement"], ""])

    lines.extend(["## 最终代码", "", "```python", state.get("current_code", ""), "```", ""])

    issues = state.get("review_issues", [])
    lines.append(f"## 最终审查问题清单（{len(issues)} 项）")
    lines.append("")
    if not issues:
        lines.append("未发现任何问题。")
    else:
        for idx, issue in enumerate(issues, 1):
            loc = f"第 {issue['line']} 行" if issue.get("line") else "全局"
            lines.append(
                f"{idx}. **[{issue.get('severity')}/{issue.get('category')}]** ({loc}) {issue.get('description')}"
                + (f" — 建议：{issue.get('suggestion')}" if issue.get("suggestion") else "")
            )
    lines.append("")

    diff_text = compute_unified_diff(state.get("initial_code", ""), state.get("current_code", ""))
    if diff_text:
        lines.extend(["## 代码变更 Diff", "", "```diff", diff_text, "```", ""])

    lines.extend(["## 执行日志", ""])
    for log in state.get("logs", []):
        lines.append(f"- {log}")
    lines.append("")
    return "\n".join(lines)
