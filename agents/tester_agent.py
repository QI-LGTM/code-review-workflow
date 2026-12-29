"""TesterAgent: generates adversarial pytest boundary tests and executes them in an isolated sandbox."""

from __future__ import annotations

import os
import re
import subprocess
import sys
import tempfile
import time
from pathlib import Path

from langchain_core.language_models import BaseChatModel

from agents.base_agent import BaseAgent, extract_python_code
from workflow.state import TestExecutionReport

_PASSED_RE = re.compile(r"(\d+)\s+passed")
_FAILED_RE = re.compile(r"(\d+)\s+(?:failed|error)")


def run_pytest_in_sandbox(source_code: str, test_code: str, timeout: int = 12) -> TestExecutionReport:
    """Execute generated pytest test_code against source_code (saved as target.py) in an isolated temp dir."""
    if not source_code.strip() or not test_code.strip():
        return TestExecutionReport(enabled=True, generated_test_code=test_code, passed=True, output="无可执行测试。")

    started = time.perf_counter()
    try:
        with tempfile.TemporaryDirectory(prefix="review_pytest_") as tmp_dir:
            root = Path(tmp_dir)
            (root / "target.py").write_text(source_code, encoding="utf-8")
            test_file = root / "test_target.py"
            test_file.write_text(test_code, encoding="utf-8")

            env = os.environ.copy()
            env["PYTHONIOENCODING"] = "utf-8"
            env["PYTHONUTF8"] = "1"
            env["PYTHONPATH"] = str(root)

            completed = subprocess.run(
                [sys.executable, "-m", "pytest", "-q", "--tb=short", str(test_file)],
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=timeout,
                cwd=str(root),
                env=env,
            )
            elapsed_ms = int((time.perf_counter() - started) * 1000)
            combined = (completed.stdout + "\n" + completed.stderr).strip()
            if len(combined) > 3500:
                combined = combined[:3500] + "\n... [测试输出过长已截断]"

            passed_match = _PASSED_RE.search(combined)
            failed_match = _FAILED_RE.search(combined)
            passed_cnt = int(passed_match.group(1)) if passed_match else 0
            failed_cnt = int(failed_match.group(1)) if failed_match else (0 if completed.returncode == 0 else 1)

            # Exit code 5 means no tests collected; do not falsely block review on empty collection
            is_ok = completed.returncode in (0, 5)
            return TestExecutionReport(
                enabled=True,
                generated_test_code=test_code,
                passed=is_ok,
                passed_count=passed_cnt,
                failed_count=0 if is_ok else max(1, failed_cnt),
                output=combined,
                elapsed_ms=elapsed_ms,
            )
    except subprocess.TimeoutExpired:
        elapsed_ms = int((time.perf_counter() - started) * 1000)
        return TestExecutionReport(
            enabled=True,
            generated_test_code=test_code,
            passed=False,
            failed_count=1,
            output=f"pytest 沙箱测试超时（超过 {timeout} 秒）。",
            elapsed_ms=elapsed_ms,
        )
    except Exception as exc:  # pragma: no cover
        elapsed_ms = int((time.perf_counter() - started) * 1000)
        return TestExecutionReport(
            enabled=True,
            generated_test_code=test_code,
            passed=False,
            failed_count=1,
            output=f"pytest 沙箱运行异常：{exc}",
            elapsed_ms=elapsed_ms,
        )


class TesterAgent(BaseAgent):
    """Generates targeted pytest unit & boundary tests to uncover hidden logic bugs."""

    def __init__(self, llm: BaseChatModel) -> None:
        super().__init__(name="TesterAgent", llm=llm)

    def run(self, code: str, requirement: str, timeout: int = 12) -> TestExecutionReport:
        prompt = f"""你是一名严谨的 Python QA 测试工程师。请为以下被测代码（它将被保存为同目录下的 `target.py` 模块）编写 3~5 个高质量的 `pytest` 单元测试函数，重点覆盖：
1. 正常核心功能场景
2. 典型边界条件（空列表、0、负数、单元素、极值等）
3. 异常或状态污染场景（例如多次调用是否受可变默认参数影响）

需求背景：
{requirement or "测试 target.py 中定义的核心函数/类的正确性与健壮性"}

被测代码 (`target.py`)：
```python
{code}
```

要求：
- 使用 `import target` 或 `from target import ...` 导入被测对象。
- 仅使用 Python 标准库与 `pytest`，不要依赖网络或外部文件，不要调用 `input()`。
- **所有测试函数的文档注释、行内注释与断言说明必须全部使用简体中文，禁止使用英文注释。**
- 只输出纯 Python pytest 测试代码，不要任何额外解释。
"""
        raw = self._invoke_text(prompt)
        test_code = extract_python_code(raw)
        return run_pytest_in_sandbox(source_code=code, test_code=test_code, timeout=timeout)
