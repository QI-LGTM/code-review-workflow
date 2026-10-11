from agents.base_agent import BaseAgent
from workflow.context import WorkflowContext


class FixerAgent(BaseAgent):
    """修复Agent：根据审查意见自动修正代码"""

    def __init__(self):
        super().__init__("FixerAgent")

    def run(self, context: WorkflowContext) -> WorkflowContext:
        context.add_log(f"{self.name} 开始执行")
        code = context.data.get("source_code", "")
        fixed_code = code

        # 修复1：赋值语句等号补空格
        lines = fixed_code.split("\n")
        new_lines = []
        for line in lines:
            if "=" in line and " = " not in line and "==" not in line and "def " not in line:
                line = line.replace("=", " = ")
            # 修复2：函数参数逗号补空格
            if "def " in line and "," in line and ", " not in line:
                line = line.replace(",", ", ")
            new_lines.append(line)
        fixed_code = "\n".join(new_lines)

        # 修复3：添加函数文档注释
        if '"""' not in fixed_code:
            lines = fixed_code.split("\n")
            insert_idx = None
            for i, line in enumerate(lines):
                if line.strip().startswith("def "):
                    insert_idx = i + 1
                    break
            if insert_idx is not None:
                lines.insert(insert_idx, '    """计算两个数字之和"""')
            fixed_code = "\n".join(lines)

        # 结果写入上下文
        context.update_data("fixed_code", fixed_code)
        context.add_log(f"{self.name} 执行完成，已修复代码问题")
        return context
