from agents.base_agent import BaseAgent
from workflow.context import WorkflowContext


class CoderAgent(BaseAgent):
    """编码Agent：根据需求生成初始Python代码"""

    def __init__(self):
        super().__init__("CoderAgent")

    def run(self, context: WorkflowContext) -> WorkflowContext:
        context.add_log(f"{self.name} 开始执行")

        # 从上下文获取需求，没有则用默认值
        requirement = context.data.get("requirement", "实现计算两数之和的函数")

        # 生成代码（故意保留规范问题：逗号/等号无空格、缺少文档注释）
        code = f"""
# 功能：{requirement}
def add(a,b):
    # 计算和
    result=a+b
    return result
"""
        # 结果写入上下文
        context.update_data("source_code", code)
        context.add_log(f"{self.name} 执行完成，已生成代码")
        return context
