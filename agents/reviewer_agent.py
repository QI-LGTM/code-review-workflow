"""ReviewerAgent: combines deterministic verification reports with structured LLM code review."""

from __future__ import annotations

from typing import List, Tuple

from langchain_core.language_models import BaseChatModel

from agents.base_agent import BaseAgent, extract_json_payload
from workflow.state import ReviewIssue, VerificationReport

VALID_SEVERITIES = {"Critical", "Warning", "Info"}


def _format_verification_summary(report: VerificationReport) -> str:
    lines = [
        f"- 语法检查：{'通过' if report.syntax_ok else '失败'}",
        f"- 静态规则发现：{len(report.static_issues)} 项",
    ]
    for item in report.static_issues:
        line_hint = f"第{item.line}行 " if item.line else ""
        lines.append(f"  * [{item.severity}/{item.category}] {line_hint}{item.description}")

    if report.executed:
        lines.append(f"- 沙箱试运行：{'通过' if report.exec_ok else '失败'}（耗时 {report.elapsed_ms} ms）")
        if report.stdout:
            lines.append(f"  * 标准输出：{report.stdout[:300]}")
        if report.stderr:
            lines.append(f"  * 错误输出：{report.stderr[:500]}")
    else:
        lines.append("- 沙箱试运行：未执行")
    return "\n".join(lines)


class ReviewerAgent(BaseAgent):
    """Performs structured code review combining AST/runtime evidence with LLM semantic analysis."""

    def __init__(self, llm: BaseChatModel) -> None:
        super().__init__(name="ReviewerAgent", llm=llm)

    def run(
        self,
        code: str,
        requirement: str,
        verification: VerificationReport,
    ) -> Tuple[bool, str, List[ReviewIssue]]:
        verification_text = _format_verification_summary(verification)
        prompt = f"""你是一名严格的 Python 代码审查专家。请结合以下需求描述、待审查代码以及自动化静态/运行验证报告，进行全面代码审查（涵盖语法、逻辑漏洞、边界处理、安全性、代码规范与可维护性）。

需求描述：
{requirement or "（未提供需求，仅审查代码本身质量与正确性）"}

自动化验证报告：
{verification_text}

待审查代码：
```python
{code}
```

请严格仅输出一个合法的 JSON 对象（不要输出其他多余文字），格式如下：
{{
  "passed": true 或 false,
  "summary": "一句简洁的总体审查结论",
  "issues": [
    {{
      "severity": "Critical" 或 "Warning" 或 "Info",
      "category": "Syntax" 或 "Logic" 或 "Security" 或 "Style" 或 "Runtime",
      "line": 整数行号或 null,
      "description": "具体问题描述",
      "suggestion": "明确的可执行修复建议"
    }}
  ]
}}

判定标准：只要存在任意 Critical 或 Warning 级别问题，或自动化语法/运行验证失败，passed 必须为 false；仅存在 Info 级别建议或无问题时，passed 可为 true。
"""
        raw = self._invoke_text(prompt)
        llm_passed, summary, llm_issues = self._parse_llm_review(raw)

        merged_issues = self._merge_issues(verification, llm_issues)
        has_blocking = verification.has_blocking_errors() or any(
            issue.severity in {"Critical", "Warning"} for issue in merged_issues
        )
        passed = llm_passed and not has_blocking
        if not summary:
            summary = "代码审查通过，未发现阻塞性问题。" if passed else f"发现 {len(merged_issues)} 项待处理问题，需要进入修复环节。"
        return passed, summary, merged_issues

    def _parse_llm_review(self, raw: str) -> Tuple[bool, str, List[ReviewIssue]]:
        payload = extract_json_payload(raw)
        if not isinstance(payload, dict):
            # Fallback if the model failed to return valid JSON
            cleaned = (raw or "").strip()
            if not cleaned:
                return True, "未收到额外语义审查意见。", []
            return False, "审查输出未遵循 JSON 格式，已按原始意见记录。", [
                ReviewIssue(
                    severity="Warning",
                    category="Logic",
                    description=cleaned[:400],
                    suggestion="请根据审查意见检查并优化代码。",
                    source="llm",
                )
            ]

        passed = bool(payload.get("passed", False))
        summary = str(payload.get("summary", "")).strip()
        raw_issues = payload.get("issues", [])
        parsed_issues: List[ReviewIssue] = []

        if isinstance(raw_issues, list):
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
                parsed_issues.append(
                    ReviewIssue(
                        severity=severity,  # type: ignore[arg-type]
                        category=str(entry.get("category", "Logic")).strip() or "Logic",
                        line=line_num,
                        description=desc,
                        suggestion=str(entry.get("suggestion", "")).strip(),
                        source="llm",
                    )
                )

        return passed, summary, parsed_issues

    @staticmethod
    def _merge_issues(
        verification: VerificationReport,
        llm_issues: List[ReviewIssue],
    ) -> List[ReviewIssue]:
        """Ensure deterministic syntax, runtime, and critical static findings are never silently dropped."""
        merged: List[ReviewIssue] = []
        seen_keys = set()

        def _add(issue: ReviewIssue) -> None:
            key = (issue.line, issue.category.lower(), issue.description[:40].lower())
            if key not in seen_keys:
                seen_keys.add(key)
                merged.append(issue)

        for static_issue in verification.static_issues:
            _add(static_issue)

        if verification.executed and not verification.exec_ok:
            _add(
                ReviewIssue(
                    severity="Critical",
                    category="Runtime",
                    line=None,
                    description=f"沙箱运行失败：{verification.stderr or '非零退出码'}",
                    suggestion="请修复导致运行时异常或超时的代码逻辑。",
                    source="runtime",
                )
            )

        for llm_issue in llm_issues:
            _add(llm_issue)

        severity_rank = {"Critical": 0, "Warning": 1, "Info": 2}
        merged.sort(key=lambda item: (severity_rank.get(item.severity, 3), item.line or 99999))
        return merged
