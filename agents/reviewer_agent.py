from agents.base_agent import BaseAgent
from workflow.context import WorkflowContext
import ast


class ReviewerAgent(BaseAgent):
    """审查Agent：检查代码语法错误与规范问题"""

    def __init__(self):
        super().__init__("ReviewerAgent")

    def run(self, context: WorkflowContext) -> WorkflowContext:
        context.add_log(f"{self.name} 开始执行")
        code = context.data.get("source_code", "")
        issues = []

        # 1. 语法合法性检查
        try:
            ast.parse(code)
            context.add_log("语法检查通过")
        except SyntaxError as e:
            issues.append(f"语法错误: {e.msg}，行号: {e.lineno}")

        # 2. 代码规范检查（演示级：检查运算符、逗号空格）
        lines = code.split("\n")
        for i, line in enumerate(lines, 1):
            if "=" in line and " = " not in line and "==" not in line:
                issues.append(f"规范问题 第{i}行: 等号两边缺少空格")
            if "," in line and ", " not in line:
                issues.append(f"规范问题 第{i}行: 逗号后缺少空格")

        # 3. 检查函数文档注释
        if '"""' not in code and "'''" not in code:
            issues.append("规范问题: 函数缺少文档注释")

        # 结果写入上下文
        context.update_data("review_issues", issues)
        context.update_data("review_passed", len(issues) == 0)
        context.add_log(f"{self.name} 审查完成，发现 {len(issues)} 个问题")
        return context
