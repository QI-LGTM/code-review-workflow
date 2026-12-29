"""Unit tests for code/JSON parsing utilities and deterministic AST + sandbox verifier."""

from __future__ import annotations

from agents.base_agent import extract_json_payload, extract_python_code
from agents.verifier import CodeVerifier


def test_extract_python_code_strips_markdown_fences():
    raw = "这是生成的代码：\n```python\ndef add(a: int, b: int) -> int:\n    return a + b\n```\n希望有帮助。"
    assert extract_python_code(raw) == "def add(a: int, b: int) -> int:\n    return a + b"
    assert extract_python_code("x = 1\ny = 2") == "x = 1\ny = 2"


def test_extract_json_payload_handles_fences_and_prose():
    raw = '审查结果如下：\n```json\n{"passed": false, "summary": "有隐患", "issues": []}\n```'
    parsed = extract_json_payload(raw)
    assert isinstance(parsed, dict)
    assert parsed["passed"] is False
    assert parsed["summary"] == "有隐患"


def test_verifier_detects_syntax_error():
    verifier = CodeVerifier()
    report = verifier.verify("def bad(:\n    pass", enable_execution=True)
    assert report.syntax_ok is False
    assert report.executed is False
    assert report.has_blocking_errors() is True
    assert any(i.category == "Syntax" and i.severity == "Critical" for i in report.static_issues)


def test_verifier_detects_security_and_static_issues():
    verifier = CodeVerifier()
    code = """
import os
def bad(items=[]):
    try:
        os.system("echo hi")
        return eval("1+1")
    except:
        return items
"""
    report = verifier.verify(code, enable_execution=False)
    assert report.syntax_ok is True
    assert report.has_blocking_errors() is True
    descriptions = " ".join(i.description for i in report.static_issues)
    assert "可变对象作为默认参数" in descriptions
    assert "裸 `except:`" in descriptions
    assert "eval()" in descriptions
    assert "os.system()" in descriptions


def test_verifier_sandbox_execution_success_and_error():
    verifier = CodeVerifier()

    ok_code = '''
def add(a: int, b: int) -> int:
    """Add two integers."""
    return a + b

print("结果:", add(2, 3))
'''
    ok_report = verifier.verify(ok_code, enable_execution=True, timeout=5)
    assert ok_report.syntax_ok is True
    assert ok_report.executed is True
    assert ok_report.exec_ok is True
    assert "结果: 5" in ok_report.stdout
    assert ok_report.has_blocking_errors() is False

    err_report = verifier.verify("print(1 / 0)", enable_execution=True, timeout=5)
    assert err_report.exec_ok is False
    assert "ZeroDivisionError" in err_report.stderr
    assert err_report.has_blocking_errors() is True


def test_verifier_sandbox_timeout():
    verifier = CodeVerifier()
    report = verifier.verify("import time\ntime.sleep(3)", enable_execution=True, timeout=1)
    assert report.exec_ok is False
    assert "超时" in report.stderr
