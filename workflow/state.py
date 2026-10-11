from typing import TypedDict, List, Annotated
import operator

class CodeReviewState(TypedDict):
    """代码审查工作流状态定义"""
    # 输入：代码需求
    requirement: str
    # 输出：初始代码
    source_code: str
    # 输出：审查问题列表
    review_issues: List[str]
    # 输出：审查是否通过
    review_passed: bool
    # 输出：修复后代码
    fixed_code: str
    # 执行日志（追加模式）
    logs: Annotated[List[str], operator.add]
