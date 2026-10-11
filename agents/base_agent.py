from abc import ABC, abstractmethod
from workflow.context import WorkflowContext

class BaseAgent(ABC):
    """Agent基类：定义统一执行接口，所有业务Agent必须继承"""
    def __init__(self, name: str):
        self.name = name

    @abstractmethod
    def run(self, context: WorkflowContext) -> WorkflowContext:
        """
        Agent核心执行方法
        接收上下文，处理业务逻辑后，返回更新后的上下文
        """
        pass
