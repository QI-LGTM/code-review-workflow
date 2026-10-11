from langchain_openai import ChatOpenAI
from workflow.state import CodeReviewState
import os
from dotenv import load_dotenv

# 加载环境变量
load_dotenv()


def get_llm():
    """获取大模型实例，读取环境变量配置"""
    return ChatOpenAI(
        api_key=os.getenv("LLM_API_KEY"),
        base_url=os.getenv("LLM_BASE_URL"),
        model=os.getenv("LLM_MODEL"),
        temperature=0.3
    )


def coder_node(state: CodeReviewState) -> CodeReviewState:
    """【编码Agent】根据需求生成Python代码"""
    llm = get_llm()
    requirement = state["requirement"]

    prompt = f"""根据以下需求生成Python代码，只输出纯代码，不要任何解释、说明、markdown标记。
需求：{requirement}
"""
    response = llm.invoke(prompt)
    code = response.content.strip()

    return {
        "source_code": code,
        "logs": ["[编码Agent] 执行完成，已生成代码"]
    }


def reviewer_node(state: CodeReviewState) -> CodeReviewState:
    """【审查Agent】语法+规范+逻辑全面审查"""
    llm = get_llm()
    code = state["source_code"]

    prompt = f"""审查以下Python代码，列出所有问题（语法错误、代码规范、逻辑漏洞）。
每行一个问题，用-开头，只输出问题列表，不要其他内容。
如果完全没有问题，只输出三个字：无问题。

代码：
{code}
"""
    response = llm.invoke(prompt)
    result = response.content.strip()

    if "无问题" in result or result == "":
        issues = []
        passed = True
    else:
        issues = [line.strip("- ").strip() for line in result.split("\n") if line.strip()]
        passed = False

    return {
        "review_issues": issues,
        "review_passed": passed,
        "logs": [f"[审查Agent] 审查完成，发现 {len(issues)} 个问题"]
    }


def fixer_node(state: CodeReviewState) -> CodeReviewState:
    """【修复Agent】根据审查意见自动修复代码"""
    llm = get_llm()
    code = state["source_code"]
    issues = state["review_issues"]

    issues_text = "\n".join([f"- {i}" for i in issues])
    prompt = f"""根据问题列表修复Python代码，只输出修复后的完整代码，不要任何解释、说明、markdown标记。

原始代码：
{code}

问题列表：
{issues_text}
"""
    response = llm.invoke(prompt)
    fixed_code = response.content.strip()

    return {
        "fixed_code": fixed_code,
        "logs": ["[修复Agent] 执行完成，已修复代码问题"]
    }


def should_fix(state: CodeReviewState) -> str:
    """【条件判断节点】审查通过则结束，否则进入修复"""
    if state["review_passed"]:
        return "end"
    else:
        return "fix"
