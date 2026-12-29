"""End-to-end unit tests for the parallel 3-specialist fan-out/fan-in review workflow and TesterAgent."""

from __future__ import annotations

import json
from typing import Any, List, Optional

from langchain_core.callbacks import CallbackManagerForLLMRun
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage
from langchain_core.outputs import ChatGeneration, ChatResult

from agents.reviewer_agent import ReviewArbitrator
from agents.tester_agent import run_pytest_in_sandbox
from workflow.config import PROVIDER_PRESETS, WorkflowConfig, detect_provider_preset
from workflow.graph import build_workflow
from workflow.nodes import compute_unified_diff, render_markdown_report
from workflow.runner import WorkflowTaskRunner, build_rollback_state_from_iteration
from workflow.state import ReviewIssue, TestExecutionReport, VerificationReport


class _PromptRoutedMockLLM(BaseChatModel):
    """Thread-safe prompt-aware mock LLM supporting parallel LangGraph specialist nodes."""

    buggy_code: str = ""
    fixed_code: str = ""
    test_code: str = ""

    @property
    def _llm_type(self) -> str:
        return "prompt-routed-mock-llm"

    def _generate(
        self,
        messages: List[BaseMessage],
        stop: Optional[List[str]] = None,
        run_manager: Optional[CallbackManagerForLLMRun] = None,
        **kwargs: Any,
    ) -> ChatResult:
        prompt = str(messages[-1].content) if messages else ""

        if "QA 测试工程师" in prompt:
            return ChatResult(generations=[ChatGeneration(message=AIMessage(content=self.test_code))])

        if "缺陷修复专家" in prompt:
            return ChatResult(generations=[ChatGeneration(message=AIMessage(content=self.fixed_code))])

        if "评审委员会" in prompt:
            # Round 1 detects division-by-zero bug; Round 2 passes once `if b == 0` is present
            if "if b == 0" in prompt:
                return ChatResult(generations=[ChatGeneration(message=AIMessage(content=json.dumps({"issues": []})))])
            if "LogicEdgeReviewerAgent" in prompt:
                payload = {
                    "issues": [
                        {
                            "severity": "Critical",
                            "category": "Logic",
                            "line": 2,
                            "description": "缺少除数为 0 的边界检查",
                            "suggestion": "当 b == 0 时抛出 ValueError",
                        }
                    ]
                }
                return ChatResult(generations=[ChatGeneration(message=AIMessage(content=json.dumps(payload)))])
            return ChatResult(generations=[ChatGeneration(message=AIMessage(content=json.dumps({"issues": []})))])

        # Default: CoderAgent
        return ChatResult(generations=[ChatGeneration(message=AIMessage(content=self.buggy_code))])


def test_provider_presets_and_config_validation():
    assert "DeepSeek" in PROVIDER_PRESETS
    assert detect_provider_preset("https://api.deepseek.com") == "DeepSeek"
    assert WorkflowConfig(llm_api_key="").validate() is not None
    assert WorkflowConfig(llm_api_key="sk-valid").validate() is None


def test_tester_sandbox_runs_pytest_pass_and_fail():
    src = "def div(a: float, b: float) -> float:\n    return a / b\n"
    failing_test = "import pytest\nfrom target import div\ndef test_zero():\n    with pytest.raises(ValueError):\n        div(1, 0)\n"
    rep_fail = run_pytest_in_sandbox(src, failing_test, timeout=10)
    assert rep_fail.passed is False
    assert rep_fail.failed_count >= 1

    fixed_src = "def div(a: float, b: float) -> float:\n    if b == 0:\n        raise ValueError('zero')\n    return a / b\n"
    rep_pass = run_pytest_in_sandbox(fixed_src, failing_test, timeout=10)
    assert rep_pass.passed is True
    assert rep_pass.passed_count == 1


def test_arbitrator_scoring_and_blocking_guard():
    ver_fail = VerificationReport(syntax_ok=True, executed=True, exec_ok=False, stderr="ZeroDivisionError")
    test_fail = TestExecutionReport(enabled=True, passed=False, failed_count=1, output="AssertionError")
    passed, score, _, issues = ReviewArbitrator.arbitrate(
        verification=ver_fail,
        test_report=test_fail,
        specialist_issues=[ReviewIssue(severity="Warning", category="Style", description="命名不清晰", source="style")],
    )
    assert passed is False
    assert score <= 40
    assert any(i.source == "runtime" for i in issues)
    assert any(i.source == "tester" for i in issues)


def test_parallel_fanout_closed_loop_improves_score_and_passes():
    buggy = "```python\ndef div(a, b):\n    return a / b\n```"
    fixed = '''```python
def div(a: float, b: float) -> float:
    """Safely divide a by b."""
    if b == 0:
        raise ValueError("b cannot be zero")
    return a / b
```'''
    pytest_code = """```python
import pytest
from target import div

def test_div_normal():
    assert div(10, 2) == 5

def test_div_zero():
    with pytest.raises(ValueError):
        div(1, 0)
```"""

    llm = _PromptRoutedMockLLM(buggy_code=buggy, fixed_code=fixed, test_code=pytest_code)
    cfg = WorkflowConfig(
        llm_api_key="sk-test",
        max_iterations=3,
        enable_execution_check=True,
        enable_tester_agent=True,
    )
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
    # Quality score must improve from round 1 to round 2!
    r1_score = final_state["iteration_history"][0]["quality_score"]
    r2_score = final_state["iteration_history"][1]["quality_score"]
    assert r2_score > r1_score
    assert r2_score == 100

    diff = compute_unified_diff(final_state["initial_code"], final_state["current_code"])
    assert "if b == 0:" in diff

    md = render_markdown_report(final_state)
    assert "100 / 100" in md


def test_review_only_mode_respects_max_iterations():
    buggy = "def f(x):\n    return eval(x)\n"
    llm = _PromptRoutedMockLLM(buggy_code=buggy, fixed_code=buggy, test_code="def test_ok():\n    assert True\n")
    cfg = WorkflowConfig(
        llm_api_key="sk-test",
        max_iterations=2,
        enable_execution_check=False,
        enable_tester_agent=False,
    )
    app = build_workflow(cfg, llm_override=llm)

    final_state = app.invoke({
        "mode": "review_only",
        "requirement": "",
        "initial_code": buggy,
        "current_code": buggy,
        "iteration": 0,
        "max_iterations": 2,
        "iteration_history": [],
        "logs": [],
    })

    assert final_state["review_passed"] is False
    assert final_state["iteration"] == 2
    assert len(final_state["iteration_history"]) == 2


def test_workflow_runner_cancel_resume_and_iteration_rollback():
    buggy = "def f(x):\n    return x + 1\n"
    llm = _PromptRoutedMockLLM(buggy_code=buggy, fixed_code=buggy, test_code="def test_ok():\n    assert True\n")
    cfg = WorkflowConfig(
        llm_api_key="sk-test",
        max_iterations=2,
        enable_execution_check=False,
        enable_tester_agent=False,
    )
    init_state = {
        "mode": "generate",
        "requirement": "实现自增函数",
        "iteration": 0,
        "max_iterations": 2,
        "iteration_history": [],
        "logs": [],
    }

    runner = WorkflowTaskRunner(config=cfg, initial_state=init_state, llm_override=llm)
    runner.request_cancel()
    runner.start()
    runner.join(timeout=5)
    snap = runner.snapshot()
    assert snap["status"] == "cancelled"

    # Inject simulated partial code and verify resume switches to review_only with supplement
    runner._state["current_code"] = buggy
    runner._state["initial_code"] = buggy
    resumed = runner.build_resume_state("增加参数类型检查")
    assert resumed["mode"] == "review_only"
    assert "增加参数类型检查" in resumed["requirement"]
    assert resumed["current_code"] == buggy.strip()

    # Rollback to a specific historical iteration snapshot
    mock_result = {
        "requirement": "原需求",
        "initial_code": "v0",
        "iteration_history": [
            {"iteration": 1, "code": "def v1(): pass"},
            {"iteration": 2, "code": "def v2(): pass"},
        ],
    }
    rb = build_rollback_state_from_iteration(mock_result, 0, "保持 v1 结构", max_iterations=3)
    assert rb["mode"] == "review_only"
    assert rb["current_code"] == "def v1(): pass"
    assert "保持 v1 结构" in rb["requirement"]

