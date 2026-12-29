"""Deterministic AST static analyzer and isolated subprocess runtime verifier."""

from __future__ import annotations

import ast
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import List

from workflow.state import ReviewIssue, VerificationReport

MAX_OUTPUT_CHARS = 4000


def _truncate(text: str, limit: int = MAX_OUTPUT_CHARS) -> str:
    if len(text) <= limit:
        return text
    return f"{text[:limit]}\n... [已截断 {len(text) - limit} 个字符]"


class CodeVerifier:
    """Runs deterministic AST static checks and optional sandboxed execution."""

    def check_static(self, code: str) -> tuple[bool, List[ReviewIssue]]:
        """Perform syntax parsing and AST rule checks."""
        issues: List[ReviewIssue] = []
        if not code.strip():
            issues.append(
                ReviewIssue(
                    severity="Critical",
                    category="Syntax",
                    line=1,
                    description="代码内容为空。",
                    suggestion="请提供有效的 Python 代码。",
                    source="static",
                )
            )
            return False, issues

        try:
            tree = ast.parse(code)
        except SyntaxError as exc:
            issues.append(
                ReviewIssue(
                    severity="Critical",
                    category="Syntax",
                    line=exc.lineno,
                    description=f"语法错误：{exc.msg}",
                    suggestion="请根据报错行号修正 Python 语法错误。",
                    source="static",
                )
            )
            return False, issues

        for node in ast.walk(tree):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                if not ast.get_docstring(node):
                    issues.append(
                        ReviewIssue(
                            severity="Info",
                            category="Style",
                            line=node.lineno,
                            description=f"函数 `{node.name}` 缺少文档注释 (docstring)。",
                            suggestion="为函数添加简洁的文档字符串说明用途、参数与返回值。",
                            source="static",
                        )
                    )

                defaults = list(node.args.defaults) + [d for d in node.args.kw_defaults if d is not None]
                for default_val in defaults:
                    if isinstance(default_val, (ast.List, ast.Dict, ast.Set)):
                        issues.append(
                            ReviewIssue(
                                severity="Warning",
                                category="Logic",
                                line=node.lineno,
                                description=f"函数 `{node.name}` 使用了可变对象作为默认参数，跨调用可能产生状态污染。",
                                suggestion="将默认值改为 None，并在函数体内初始化新对象。",
                                source="static",
                            )
                        )
                        break

                end_line = getattr(node, "end_lineno", node.lineno) or node.lineno
                if end_line - node.lineno > 60:
                    issues.append(
                        ReviewIssue(
                            severity="Info",
                            category="Style",
                            line=node.lineno,
                            description=f"函数 `{node.name}` 长度超过 60 行（{end_line - node.lineno} 行）。",
                            suggestion="考虑拆分为职责更单一的辅助函数以提升可读性。",
                            source="static",
                        )
                    )

            elif isinstance(node, ast.ExceptHandler) and node.type is None:
                issues.append(
                    ReviewIssue(
                        severity="Warning",
                        category="Logic",
                        line=node.lineno,
                        description="使用了裸 `except:`，会吞掉 KeyboardInterrupt/SystemExit 等系统异常。",
                        suggestion="明确捕获具体异常类型（例如 `except ValueError as exc:`）。",
                        source="static",
                    )
                )

            elif isinstance(node, ast.Call):
                if isinstance(node.func, ast.Name) and node.func.id in {"eval", "exec"}:
                    issues.append(
                        ReviewIssue(
                            severity="Critical",
                            category="Security",
                            line=node.lineno,
                            description=f"调用了高风险动态执行函数 `{node.func.id}()`，存在代码注入风险。",
                            suggestion="使用安全替代方案（如 `ast.literal_eval` 或显式逻辑分支）。",
                            source="static",
                        )
                    )
                elif (
                    isinstance(node.func, ast.Attribute)
                    and node.func.attr == "system"
                    and isinstance(node.func.value, ast.Name)
                    and node.func.value.id == "os"
                ):
                    issues.append(
                        ReviewIssue(
                            severity="Critical",
                            category="Security",
                            line=node.lineno,
                            description="调用了 `os.system()`，存在命令注入风险。",
                            suggestion="改用 `subprocess.run([...], shell=False)` 传参列表方式执行。",
                            source="static",
                        )
                    )

        return True, issues

    def run_sandbox(self, code: str, timeout: int = 10) -> tuple[bool, str, str, int]:
        """Execute Python code in an isolated UTF-8 subprocess with timeout protection."""
        tmp_path: Path | None = None
        started = time.perf_counter()
        try:
            with tempfile.NamedTemporaryFile(
                mode="w", suffix=".py", delete=False, encoding="utf-8"
            ) as tmp_file:
                tmp_file.write(code)
                tmp_path = Path(tmp_file.name)

            env = os.environ.copy()
            env["PYTHONIOENCODING"] = "utf-8"
            env["PYTHONUTF8"] = "1"

            completed = subprocess.run(
                [sys.executable, str(tmp_path)],
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=timeout,
                env=env,
            )
            elapsed_ms = int((time.perf_counter() - started) * 1000)
            stdout = _truncate(completed.stdout.strip())
            stderr = _truncate(completed.stderr.strip())
            return completed.returncode == 0, stdout, stderr, elapsed_ms
        except subprocess.TimeoutExpired:
            elapsed_ms = int((time.perf_counter() - started) * 1000)
            return False, "", f"执行超时（超过 {timeout} 秒），子进程已被终止。", elapsed_ms
        except Exception as exc:  # pragma: no cover
            elapsed_ms = int((time.perf_counter() - started) * 1000)
            return False, "", f"沙箱运行异常：{exc}", elapsed_ms
        finally:
            if tmp_path is not None and tmp_path.exists():
                try:
                    tmp_path.unlink()
                except OSError:
                    pass

    def verify(self, code: str, enable_execution: bool = True, timeout: int = 10) -> VerificationReport:
        """Run both static AST analysis and optional runtime sandbox verification."""
        syntax_ok, static_issues = self.check_static(code)
        if not syntax_ok or not enable_execution:
            return VerificationReport(
                syntax_ok=syntax_ok,
                static_issues=static_issues,
                executed=False,
                exec_ok=syntax_ok,
            )

        exec_ok, stdout, stderr, elapsed_ms = self.run_sandbox(code, timeout=timeout)
        return VerificationReport(
            syntax_ok=True,
            static_issues=static_issues,
            executed=True,
            exec_ok=exec_ok,
            stdout=stdout,
            stderr=stderr,
            elapsed_ms=elapsed_ms,
        )
