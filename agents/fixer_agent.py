"""FixerAgent: repairs Python code using structured review issues and runtime error feedback."""

from __future__ import annotations

from typing import List

from langchain_core.language_models import BaseChatModel

from agents.base_agent import BaseAgent, extract_python_code
from workflow.state import ReviewIssue, VerificationReport


class FixerAgent(BaseAgent):
    """Repairs source code based on review findings and execution errors."""

    def __init__(self, llm: BaseChatModel) -> None:
        super().__init__(name="FixerAgent", llm=llm)

    def run(
        self,
        code: str,
        requirement: str,
        issues: List[ReviewIssue],
        verification: VerificationReport,
    ) -> str:
        issue_lines = []
        for idx, issue in enumerate(issues, 1):
            loc = f"第 {issue.line} 行" if issue.line else "全局"
            suggestion = f"（建议：{issue.suggestion}）" if issue.suggestion else ""
            issue_lines.append(f"{idx}. [{issue.severity}/{issue.category}] {loc}：{issue.description}{suggestion}")
        issues_text = "\n".join(issue_lines) if issue_lines else "无具体问题清单，请优化代码规范与健壮性。"

        runtime_block = ""
        if verification.executed and not verification.exec_ok and verification.stderr:
            runtime_block = f"\n沙箱运行报错信息：\n{verification.stderr}\n"

        prompt = f"""你是一名资深 Python 缺陷修复专家。请根据需求描述、审查问题清单与运行报错信息，对以下 Python 代码进行精准修复。

需求描述：
{requirement or "保持原有代码核心功能不变，彻底修复所有缺陷与安全/规范问题。"}

待修复代码：
```python
{code}
```

审查问题清单：
{issues_text}
{runtime_block}
修复要求：
1. 逐项修复上述 Critical 与 Warning 问题，兼顾代码可读性与 PEP 8 规范。
2. 保证修复后的代码语法正确、可直接独立运行且不会阻塞等待用户输入。
3. 只输出修复后的完整 Python 代码，不要附带任何解释说明。
"""
        raw = self._invoke_text(prompt)
        fixed = extract_python_code(raw)
        return fixed if fixed else code
