"""Multi-specialist parallel review agents and deterministic ReviewArbitrator (0-100 scoring)."""

from __future__ import annotations

from typing import List, Tuple

from langchain_core.language_models import BaseChatModel

from agents.base_agent import BaseAgent, extract_json_payload
from workflow.state import ReviewIssue, TestExecutionReport, VerificationReport

VALID_SEVERITIES = {"Critical", "Warning", "Info"}


def _format_evidence(verification: VerificationReport, test_report: TestExecutionReport) -> str:
    lines = [
        f"- 语法检查：{'通过' if verification.syntax_ok else '失败'}",
        f"- AST 静态发现：{len(verification.static_issues)} 项",
    ]
    for item in verification.static_issues:
        loc = f"第{item.line}行 " if item.line else ""
        lines.append(f"  * [{item.severity}/{item.category}] {loc}{item.description}")

    if verification.executed:
        lines.append(f"- 沙箱运行：{'通过' if verification.exec_ok else '失败'}（{verification.elapsed_ms} ms）")
        if verification.stderr:
            lines.append(f"  * 运行报错：{verification.stderr[:400]}")

    if test_report.enabled:
        lines.append(
            f"- TesterAgent pytest 验证：{'通过' if test_report.passed else '失败'} "
            f"(passed={test_report.passed_count}, failed={test_report.failed_count})"
        )
        if not test_report.passed and test_report.output:
            lines.append(f"  * 测试失败堆栈：{test_report.output[:500]}")

    return "\n".join(lines)


class SpecialistReviewerAgent(BaseAgent):
    """Focused specialist reviewer returning structured JSON ReviewIssue items."""

    def __init__(
        self,
        name: str,
        source_tag: str,
        focus_prompt: str,
        default_category: str,
        llm: BaseChatModel,
    ) -> None:
        super().__init__(name=name, llm=llm)
        self.source_tag = source_tag
        self.focus_prompt = focus_prompt
        self.default_category = default_category

    def run(
        self,
        code: str,
        requirement: str,
        verification: VerificationReport,
        test_report: TestExecutionReport,
    ) -> List[ReviewIssue]:
        evidence = _format_evidence(verification, test_report)
        prompt = f"""你是评审委员会中的【{self.name}】。
你的专属审查职责：
{self.focus_prompt}

需求描述：
{requirement or "（仅审查代码本身质量）"}

自动化客观验证证据：
{evidence}

待审查代码：
```python
{code}
```

请严格仅输出一个合法的 JSON 对象（不要输出其他多余文字），其中 `description` 和 `suggestion` **必须全部使用清晰易懂的简体中文编写，禁止输出英文描述**：
{{
  "issues": [
    {{
      "severity": "Critical" 或 "Warning" 或 "Info",
      "category": "{self.default_category}",
      "line": 整数行号或 null,
      "description": "具体中文问题描述",
      "suggestion": "明确的可执行中文修复建议"
    }}
  ]
}}
如果在你的专属维度内没有发现问题，请返回 `{{"issues": []}}`。
"""
        raw = self._invoke_text(prompt)
        return self._parse_issues(raw)

    def _parse_issues(self, raw: str) -> List[ReviewIssue]:
        payload = extract_json_payload(raw)
        if not isinstance(payload, dict):
            return []

        raw_issues = payload.get("issues", [])
        if not isinstance(raw_issues, list):
            return []

        parsed: List[ReviewIssue] = []
        for entry in raw_issues:
            if not isinstance(entry, dict):
                continue
            desc = str(entry.get("description", "")).strip()
            if not desc:
                continue
            severity = str(entry.get("severity", "Warning")).strip()
            if severity not in VALID_SEVERITIES:
                severity = "Warning"
            line_val = entry.get("line")
            line_num = line_val if isinstance(line_val, int) and line_val > 0 else None
            parsed.append(
                ReviewIssue(
                    severity=severity,  # type: ignore[arg-type]
                    category=str(entry.get("category", self.default_category)).strip() or self.default_category,
                    line=line_num,
                    description=desc,
                    suggestion=str(entry.get("suggestion", "")).strip(),
                    source=self.source_tag,
                )
            )
        return parsed


class SecurityAuditorAgent(SpecialistReviewerAgent):
    """Specialist focused on security vulnerabilities and unsafe primitives."""

    def __init__(self, llm: BaseChatModel) -> None:
        super().__init__(
            name="SecurityAuditorAgent",
            source_tag="security",
            default_category="Security",
            focus_prompt=(
                "专注检查代码注入（eval/exec/os.system/subprocess shell=True/SQL拼接）、"
                "路径穿越、不安全反序列化、硬编码敏感密钥、资源泄漏与异常信息泄露。"
            ),
            llm=llm,
        )


class LogicEdgeReviewerAgent(SpecialistReviewerAgent):
    """Specialist focused on algorithmic correctness, edge cases, and runtime/test failures."""

    def __init__(self, llm: BaseChatModel) -> None:
        super().__init__(
            name="LogicEdgeReviewerAgent",
            source_tag="logic",
            default_category="Logic",
            focus_prompt=(
                "专注检查算法逻辑正确性、越界/off-by-one 错误、除零/空值/空集合边界、"
                "可变默认参数状态污染、异常处理漏洞，以及沙箱运行或 pytest 测试失败的根因。"
            ),
            llm=llm,
        )


class StyleMaintainabilityAgent(SpecialistReviewerAgent):
    """Specialist focused on PEP 8 style, type hints, docstrings, and maintainability."""

    def __init__(self, llm: BaseChatModel) -> None:
        super().__init__(
            name="StyleMaintainabilityAgent",
            source_tag="style",
            default_category="Style",
            focus_prompt=(
                "专注检查 PEP 8 规范、类型注解完整性、函数/类文档注释 (docstring)、"
                "命名清晰度、函数职责单一性与圈复杂度（仅提出高价值建议，避免吹毛求疵）。"
            ),
            llm=llm,
        )


class ReviewArbitrator:
    """Deterministic Fan-In aggregator that deduplicates issues, computes 0-100 score, and decides pass/fail."""

    @staticmethod
    def arbitrate(
        verification: VerificationReport,
        test_report: TestExecutionReport,
        specialist_issues: List[ReviewIssue],
    ) -> Tuple[bool, int, str, List[ReviewIssue]]:
        merged: List[ReviewIssue] = []
        seen = set()

        def _add(issue: ReviewIssue) -> None:
            key = (issue.line, issue.category.lower(), issue.description[:36].lower())
            if key not in seen:
                seen.add(key)
                merged.append(issue)

        for item in verification.static_issues:
            _add(item)

        if verification.executed and not verification.exec_ok:
            _add(
                ReviewIssue(
                    severity="Critical",
                    category="Runtime",
                    line=None,
                    description=f"沙箱试运行失败：{verification.stderr or '非零退出码'}",
                    suggestion="请根据报错堆栈修复运行时异常或超时缺陷。",
                    source="runtime",
                )
            )

        if test_report.enabled and not test_report.passed:
            _add(
                ReviewIssue(
                    severity="Critical",
                    category="Test",
                    line=None,
                    description=f"TesterAgent 自动 pytest 验证失败（{test_report.failed_count} 项未通过）。",
                    suggestion="请根据 pytest 失败用例与断言报错修复边界或逻辑缺陷。",
                    source="tester",
                )
            )

        for item in specialist_issues:
            _add(item)

        rank = {"Critical": 0, "Warning": 1, "Info": 2}
        merged.sort(key=lambda i: (rank.get(i.severity, 3), i.line or 99999))

        critical_cnt = sum(1 for i in merged if i.severity == "Critical")
        warning_cnt = sum(1 for i in merged if i.severity == "Warning")
        info_cnt = sum(1 for i in merged if i.severity == "Info")

        score = max(0, min(100, 100 - critical_cnt * 25 - warning_cnt * 10 - info_cnt * 2))
        has_blocking = (
            verification.has_blocking_errors()
            or (test_report.enabled and not test_report.passed)
            or critical_cnt > 0
            or warning_cnt > 0
        )
        passed = not has_blocking

        if passed:
            summary = f"多专家并行评审通过（综合质量分 {score}/100，Info 建议 {info_cnt} 项）。"
        else:
            summary = (
                f"多专家并行评审未通过（综合质量分 {score}/100）："
                f"Critical={critical_cnt}，Warning={warning_cnt}，Info={info_cnt}。"
            )
        return passed, score, summary, merged
