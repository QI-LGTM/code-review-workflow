"""LangGraph node adapters connecting Coder, Verifier, Tester, 3 Parallel Specialists, Arbitrator, and Fixer."""

from __future__ import annotations

import difflib
import time
from typing import Any, Dict, List

from agents.coder_agent import CoderAgent
from agents.fixer_agent import FixerAgent
from agents.reviewer_agent import (
    LogicEdgeReviewerAgent,
    ReviewArbitrator,
    SecurityAuditorAgent,
    StyleMaintainabilityAgent,
)
from agents.tester_agent import TesterAgent
from agents.verifier import CodeVerifier
from workflow.config import WorkflowConfig
from workflow.state import CodeReviewState, ReviewIssue, TestExecutionReport, VerificationReport


class WorkflowNodes:
    """Binds all domain agents into LangGraph state-transition nodes."""

    def __init__(
        self,
        config: WorkflowConfig,
        coder: CoderAgent,
        verifier: CodeVerifier,
        tester: TesterAgent,
        security_reviewer: SecurityAuditorAgent,
        logic_reviewer: LogicEdgeReviewerAgent,
        style_reviewer: StyleMaintainabilityAgent,
        fixer: FixerAgent,
    ) -> None:
        self.config = config
        self.coder = coder
        self.verifier = verifier
        self.tester = tester
        self.security_reviewer = security_reviewer
        self.logic_reviewer = logic_reviewer
        self.style_reviewer = style_reviewer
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
        return {
            "verification": report.model_dump(),
            "logs": [
                f"[CodeVerifier] 语法{'通过' if report.syntax_ok else '失败'} | "
                f"静态规则发现 {len(report.static_issues)} 项 | {exec_note}"
            ],
        }

    def tester_node(self, state: CodeReviewState) -> Dict[str, Any]:
        verification = VerificationReport.model_validate(state.get("verification") or {})
        if not self.config.enable_tester_agent or not verification.syntax_ok:
            skipped = TestExecutionReport(enabled=False, passed=True)
            reason = "已关闭" if not self.config.enable_tester_agent else "语法未通过跳过"
            return {
                "test_report": skipped.model_dump(),
                "logs": [f"[TesterAgent] 跳过自动 pytest 验证（{reason}）"],
            }

        report = self.tester.run(
            code=state.get("current_code", ""),
            requirement=state.get("requirement", ""),
            timeout=max(self.config.execution_timeout, 12),
        )
        status = "通过" if report.passed else "失败"
        return {
            "test_report": report.model_dump(),
            "logs": [
                f"[TesterAgent] 自动 pytest 验证{status}（passed={report.passed_count}, "
                f"failed={report.failed_count}，耗时 {report.elapsed_ms} ms）"
            ],
        }

    def security_reviewer_node(self, state: CodeReviewState) -> Dict[str, Any]:
        started = time.perf_counter()
        verification = VerificationReport.model_validate(state.get("verification") or {})
        test_report = TestExecutionReport.model_validate(state.get("test_report") or {})
        issues = self.security_reviewer.run(
            code=state.get("current_code", ""),
            requirement=state.get("requirement", ""),
            verification=verification,
            test_report=test_report,
        )
        elapsed_ms = int((time.perf_counter() - started) * 1000)
        return {
            "security_issues": [i.model_dump() for i in issues],
            "logs": [f"[SecurityAuditor] 并行安全审计完成（发现 {len(issues)} 项，耗时 {elapsed_ms} ms）"],
        }

    def logic_reviewer_node(self, state: CodeReviewState) -> Dict[str, Any]:
        started = time.perf_counter()
        verification = VerificationReport.model_validate(state.get("verification") or {})
        test_report = TestExecutionReport.model_validate(state.get("test_report") or {})
        issues = self.logic_reviewer.run(
            code=state.get("current_code", ""),
            requirement=state.get("requirement", ""),
            verification=verification,
            test_report=test_report,
        )
        elapsed_ms = int((time.perf_counter() - started) * 1000)
        return {
            "logic_issues": [i.model_dump() for i in issues],
            "logs": [f"[LogicEdgeReviewer] 并行逻辑与边界审查完成（发现 {len(issues)} 项，耗时 {elapsed_ms} ms）"],
        }

    def style_reviewer_node(self, state: CodeReviewState) -> Dict[str, Any]:
        started = time.perf_counter()
        verification = VerificationReport.model_validate(state.get("verification") or {})
        test_report = TestExecutionReport.model_validate(state.get("test_report") or {})
        issues = self.style_reviewer.run(
            code=state.get("current_code", ""),
            requirement=state.get("requirement", ""),
            verification=verification,
            test_report=test_report,
        )
        elapsed_ms = int((time.perf_counter() - started) * 1000)
        return {
            "style_issues": [i.model_dump() for i in issues],
            "logs": [f"[StyleMaintainability] 并行规范与可维护性审查完成（发现 {len(issues)} 项，耗时 {elapsed_ms} ms）"],
        }

    def arbitrator_node(self, state: CodeReviewState) -> Dict[str, Any]:
        current_iter = int(state.get("iteration", 0)) + 1
        code = state.get("current_code", "")
        verification = VerificationReport.model_validate(state.get("verification") or {})
        test_report = TestExecutionReport.model_validate(state.get("test_report") or {})

        raw_specialist = (
            list(state.get("security_issues") or [])
            + list(state.get("logic_issues") or [])
            + list(state.get("style_issues") or [])
        )
        specialist_issues = [ReviewIssue.model_validate(item) for item in raw_specialist]

        passed, score, summary, merged = ReviewArbitrator.arbitrate(
            verification=verification,
            test_report=test_report,
            specialist_issues=specialist_issues,
        )
        serialized = [i.model_dump() for i in merged]

        record = {
            "iteration": current_iter,
            "code": code,
            "passed": passed,
            "quality_score": score,
            "summary": summary,
            "issues": serialized,
            "verification": verification.model_dump(),
            "test_report": test_report.model_dump(),
        }
        return {
            "iteration": current_iter,
            "review_passed": passed,
            "quality_score": score,
            "review_summary": summary,
            "review_issues": serialized,
            "iteration_history": [record],
            "logs": [f"[ReviewArbitrator] 第 {current_iter} 轮汇总裁决：{summary}"],
        }

    def fixer_node(self, state: CodeReviewState) -> Dict[str, Any]:
        started = time.perf_counter()
        code = state.get("current_code", "")
        issues = [ReviewIssue.model_validate(item) for item in state.get("review_issues", [])]
        verification = VerificationReport.model_validate(state.get("verification") or {})
        test_report = TestExecutionReport.model_validate(state.get("test_report") or {})

        fixed_code = self.fixer.run(
            code=code,
            requirement=state.get("requirement", ""),
            issues=issues,
            verification=verification,
            test_report=test_report,
        )
        elapsed_ms = int((time.perf_counter() - started) * 1000)
        current_iter = int(state.get("iteration", 1))
        return {
            "current_code": fixed_code,
            "logs": [
                f"[FixerAgent] 完成第 {current_iter} 轮综合修复（{len(fixed_code.splitlines())} 行，耗时 {elapsed_ms} ms），送回复审闭环"
            ],
        }


def route_entry(state: CodeReviewState) -> str:
    return "review_only" if state.get("mode") == "review_only" else "generate"


def should_continue_fixing(state: CodeReviewState) -> str:
    if state.get("review_passed", False):
        return "end"
    current_iter = int(state.get("iteration", 1))
    max_iters = int(state.get("max_iterations", 3))
    return "end" if current_iter >= max_iters else "fix"


def compute_unified_diff(initial_code: str, final_code: str) -> str:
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
    lines: List[str] = [
        "# 多专家并行代码审查与闭环修复报告",
        "",
        f"- **运行模式**：{'需求生成 + 闭环审查' if state.get('mode') != 'review_only' else '已有代码直接审查修复'}",
        f"- **最终结论**：{'✅ 审查通过' if state.get('review_passed') else '⚠️ 达到最大迭代次数仍存在待处理项'}",
        f"- **最终质量评分**：{state.get('quality_score', 0)} / 100",
        f"- **总审查轮次**：{state.get('iteration', 0)} / {state.get('max_iterations', 3)}",
        f"- **裁决总结**：{state.get('review_summary', '')}",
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
                f"{idx}. **[{issue.get('severity')}/{issue.get('category')}/{issue.get('source')}]** ({loc}) "
                f"{issue.get('description')}"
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
