"""End-to-end unit tests for the closed-loop LangGraph multi-agent workflow."""

from __future__ import annotations

import json
from typing import Any, List, Optional

from langchain_core.callbacks import CallbackManagerForLLMRun
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage
from langchain_core.outputs import ChatGeneration, ChatResult

from agents.reviewer_agent import ReviewerAgent
from workflow.config import WorkflowConfig
from workflow.graph import build_workflow
from workflow.nodes import compute_unified_diff, render_markdown_report
from workflow.state import VerificationReport


class _SequenceMockLLM(BaseChatModel):
    """Deterministic mock LLM returning a queued sequence of responses."""

    responses: List[str]
    call_index: int = 0

    @property
    def _llm_type(self) -> str:
        return "sequence-mock-llm"

    def _generate(
        self,
        messages: List[BaseMessage],
        stop: Optional[List[str]] = None,
        run_manager: Optional[CallbackManagerForLLMRun] = None,
        **kwargs: Any,
    ) -> ChatResult:
        idx = min(self.call_index, len(self.responses) - 1)
        text = self.responses[idx]
        self.call_index += 1
        return ChatResult(generations=[ChatGeneration(message=AIMessage(content=text))])


def test_workflow_config_validation():
    assert WorkflowConfig(llm_api_key="").validate() is not None
    assert WorkflowConfig(llm_api_key="your_api_key_here").validate() is not None
    assert WorkflowConfig(llm_api_key="sk-valid").validate() is None


def test_reviewer_forces_fail_when_runtime_verification_fails():
    # Even if LLM falsely claims passed=True, runtime failure must block approval.
    llm = _SequenceMockLLM(responses=[json.dumps({"passed": True, "summary": "看起来没问题", "issues": []})])
    reviewer = ReviewerAgent(llm)
    failed_ver = VerificationReport(syntax_ok=True, executed=True, exec_ok=False, stderr="ZeroDivisionError")

    passed, _, issues = reviewer.run("print(1/0)", "测试", failed_ver)
    assert passed is False
    assert any(i.category == "Runtime" and i.severity == "Critical" for i in issues)


def test_closed_loop_generate_mode_fixes_and_re_reviews():
    buggy_code = "```python\ndef div(a, b):\n    return a / b\nprint(div(1, 0))\n```"
    review_fail = json.dumps({
        "passed": False,
        "summary": "存在除零错误且缺少文档注释",
        "issues": [
            {
                "severity": "Critical",
                "category": "Runtime",
                "line": 3,
                "description": "未检查除数为 0",
                "suggestion": "当 b == 0 时抛出 ValueError 或安全处理",
            }
        ],
    })
    fixed_code = '''```python
def div(a: float, b: float) -> float:
    """Safely divide a by b."""
    if b == 0:
        raise ValueError("b cannot be zero")
    return a / b

print(div(10, 2))
```'''
    review_pass = json.dumps({"passed": True, "summary": "修复完成，运行与规范均通过", "issues": []})

    llm = _SequenceMockLLM(responses=[buggy_code, review_fail, fixed_code, review_pass])
    cfg = WorkflowConfig(llm_api_key="sk-test", max_iterations=3, enable_execution_check=True)
    app = build_workflow(cfg, llm_override=llm)

    final_state = app.invoke({
        "mode": "generate",
        "requirement": "实现安全除法函数",
        "iteration": 0,
        "max_iterations": 3,
        "iteration_history": [],
        "logs": [],
    })

    assert final_state["review_passed"] is True
    assert final_state["iteration"] == 2
    assert len(final_state["iteration_history"]) == 2
    assert "if b == 0:" in final_state["current_code"]

    diff = compute_unified_diff(final_state["initial_code"], final_state["current_code"])
    assert "if b == 0:" in diff

    md = render_markdown_report(final_state)
    assert "审查通过" in md


def test_review_only_mode_respects_max_iterations_guard():
    always_fail = json.dumps({
        "passed": False,
        "summary": "仍有问题",
        "issues": [{"severity": "Warning", "category": "Logic", "description": "需要继续优化", "suggestion": "重构"}],
    })
    unchanged_code = '''def f(x: int) -> int:
    """Echo x."""
    return x
'''
    # Sequence: review1 -> fix1 -> review2 (hits max_iterations=2 and stops)
    llm = _SequenceMockLLM(responses=[always_fail, unchanged_code, always_fail])
    cfg = WorkflowConfig(llm_api_key="sk-test", max_iterations=2, enable_execution_check=False)
    app = build_workflow(cfg, llm_override=llm)

    final_state = app.invoke({
        "mode": "review_only",
        "requirement": "",
        "initial_code": unchanged_code,
        "current_code": unchanged_code,
        "iteration": 0,
        "max_iterations": 2,
        "iteration_history": [],
        "logs": [],
    })

    assert final_state["review_passed"] is False
    assert final_state["iteration"] == 2
    assert len(final_state["iteration_history"]) == 2
