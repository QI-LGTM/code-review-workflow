"""CoderAgent: generates clean, runnable Python code from natural language requirements."""

from __future__ import annotations

from langchain_core.language_models import BaseChatModel

from agents.base_agent import BaseAgent, extract_python_code


class CoderAgent(BaseAgent):
    """Generates initial Python implementation based on user requirements."""

    def __init__(self, llm: BaseChatModel) -> None:
        super().__init__(name="CoderAgent", llm=llm)

    def run(self, requirement: str) -> str:
        prompt = f"""你是一名资深 Python 工程师。请根据以下需求编写高质量、可直接运行的 Python 代码：

需求描述：
{requirement}

编写要求：
1. 严格遵循 PEP 8 规范，包含完整的类型注解和简洁清晰的文档注释 (docstring)。
2. **所有行内注释、函数/类文档字符串 (docstring) 与运行输出提示必须全部使用简体中文，禁止使用英文注释。**
3. 妥善处理常见边界条件与异常，优先使用 Python 标准库。
4. 在 `if __name__ == "__main__":` 中提供简洁的自测示例（不要阻塞等待标准输入 `input()`）。
5. 只输出纯 Python 代码，不要附带任何额外解释。
"""
        raw = self._invoke_text(prompt)
        return extract_python_code(raw)
