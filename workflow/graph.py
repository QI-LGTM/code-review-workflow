from langgraph.graph import StateGraph, END
from workflow.state import CodeReviewState
from workflow.nodes import coder_node, reviewer_node, fixer_node, should_fix


def build_workflow():
    """构建代码审查工作流有向图"""
    # 1. 创建状态图
    workflow = StateGraph(CodeReviewState)

    # 2. 添加三个业务节点
    workflow.add_node("coder", coder_node)
    workflow.add_node("reviewer", reviewer_node)
    workflow.add_node("fixer", fixer_node)

    # 3. 设置流程入口
    workflow.set_entry_point("coder")

    # 4. 顺序边：编码 → 审查
    workflow.add_edge("coder", "reviewer")

    # 5. 条件分支：审查 → 判断 → 修复/结束
    workflow.add_conditional_edges(
        "reviewer",
        should_fix,
        {
            "fix": "fixer",
            "end": END
        }
    )

    # 6. 修复后结束流程
    workflow.add_edge("fixer", END)

    # 7. 编译工作流
    return workflow.compile()
