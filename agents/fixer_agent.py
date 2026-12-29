"""FixerAgent: repairs Python code using multi-specialist issues, runtime stderr, and pytest tracebacks."""

from __future__ import annotations

from typing import List, Optional

from langchain_core.language_models import BaseChatModel

from agents.base_agent import BaseAgent, extract_python_code
from workflow.state import ReviewIssue, TestExecutionReport, VerificationReport


class FixerAgent(BaseAgent):
    """Repairs source code based on aggregated specialist review findings and test/runtime errors."""

    def __init__(self, llm: BaseChatModel) -> None:
        super().__init__(name="FixerAgent", llm=llm)

    def run(
        self,
        code: str,
        requirement: str,
        issues: List[ReviewIssue],
        verification: VerificationReport,
        test_report: Optional[TestExecutionReport] = None,
    ) -> str:
        issue_lines = []
        for idx, issue in enumerate(issues, 1):
            loc = f"第 {issue.line} 行" if issue.line else "全局"
            suggestion = f"（建议：{issue.suggestion}）" if issue.suggestion else ""
            issue_lines.append(
                f"{idx}. [{issue.severity}/{issue.category}/{issue.source}] {loc}：{issue.description}{suggestion}"
            )
        issues_text = "\n".join(issue_lines) if issue_lines else "请优化代码规范、类型注解与健壮性。"

        runtime_block = ""
        if verification.executed and not verification.exec_ok and verification.stderr:
            runtime_block += f"\n沙箱运行报错：\n{verification.stderr[:800]}\n"
        if test_report and test_report.enabled and not test_report.passed and test_report.output:
            runtime_block += f"\nTesterAgent pytest 失败输出：\n{test_report.output[:1000]}\n"

        prompt = f"""你是一名资深 Python 缺陷修复专家。请综合需求描述、多专家审查问题清单及客观测试/运行报错，对代码进行精准修复。

需求描述：
{requirement or "保持核心功能语义不变，彻底修复所有安全、逻辑与规范缺陷。"}

待修复代码：
```python
{code}
```

多专家审查问题清单：
{issues_text}
{runtime_block}
修复要求：
1. 彻底修复所有 Critical 与 Warning 问题，确保通过 AST 安全检查、沙箱运行与 pytest 边界测试。
2. 补齐清晰的类型注解、文档注释 (docstring) 并遵循 PEP 8 规范；**所有行内注释、文档字符串与异常提示必须全部使用简体中文（若原代码含英文注释请一并改写为清晰中文），禁止使用英文注释。**
3. 保证代码可独立运行且不阻塞等待标准输入 `input()`。
4. 只输出修复后的完整 Python 代码，不要附带任何解释说明。
"""
        raw = self._invoke_text(prompt)
        fixed = extract_python_code(raw)
        return fixed if fixed else code
