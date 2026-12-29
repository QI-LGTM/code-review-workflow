"""Streamlit Visual Workbench for the Iterative Multi-Agent Code Review Workflow."""

from __future__ import annotations

from typing import Any, Dict, List

import streamlit as st

from workflow.config import WorkflowConfig
from workflow.graph import build_workflow
from workflow.nodes import compute_unified_diff, render_markdown_report

st.set_page_config(
    page_title="多 Agent 代码审查与修复工作流",
    page_icon="🔄",
    layout="wide",
)

DEMO_REQUIREMENTS = {
    "自定义需求": "实现一个带类型注解和异常处理的二分查找函数，并编写多组边界测试（空列表、单元素、目标不存在）。",
    "LRU 缓存实现": "使用 Python 标准库实现一个定容 LRU 缓存类，支持 get/put 操作，并附上自测断言。",
    "文本统计工具": "编写一个统计英文段落中 Top-N 高频词的函数，忽略大小写和标点，并包含边界测试用例。",
}

DEMO_BUGGY_CODE = {
    "安全隐患 + 可变默认参数 + 裸 except": '''def collect_and_eval(expr, items=[]):
    try:
        val = eval(expr)
        items.append(val)
        return items
    except:
        return items

print(collect_and_eval("1 + 2"))
print(collect_and_eval("3 + 4"))
''',
    "除零异常与边界缺陷": '''def average(nums):
    total = 0
    for i in range(len(nums) + 1):
        total += nums[i]
    return total / len(nums)

print(average([10, 20, 30]))
''',
}

NODE_LABELS = {
    "coder": "💻 CoderAgent 生成初始代码",
    "verifier": "🧪 CodeVerifier 静态分析与沙箱验证",
    "reviewer": "🔍 ReviewerAgent 结构化代码审查",
    "fixer": "🛠️ FixerAgent 自动修复代码",
}


def _init_state() -> None:
    if "env_config" not in st.session_state:
        st.session_state.env_config = WorkflowConfig.from_env()
    if "workflow_result" not in st.session_state:
        st.session_state.workflow_result = None
    if "workflow_error" not in st.session_state:
        st.session_state.workflow_error = ""


def _render_issues(issues: List[Dict[str, Any]]) -> None:
    if not issues:
        st.success("🎉 未发现任何代码问题！")
        return

    severities = st.multiselect(
        "按严重级别筛选",
        options=["Critical", "Warning", "Info"],
        default=["Critical", "Warning", "Info"],
    )
    filtered = [i for i in issues if i.get("severity") in severities]

    badge_map = {
        "Critical": "🔴 Critical",
        "Warning": "🟠 Warning",
        "Info": "🔵 Info",
    }
    source_map = {
        "static": "AST 静态规则",
        "runtime": "沙箱运行",
        "llm": "LLM 语义审查",
    }

    for idx, issue in enumerate(filtered, 1):
        sev = badge_map.get(issue.get("severity", "Warning"), issue.get("severity", ""))
        cat = issue.get("category", "Logic")
        src = source_map.get(issue.get("source", "llm"), issue.get("source", ""))
        loc = f"第 {issue['line']} 行" if issue.get("line") else "全局"
        st.markdown(f"**{idx}. {sev} · `{cat}` · {loc} · 来源：{src}**")
        st.write(issue.get("description", ""))
        if issue.get("suggestion"):
            st.caption(f"💡 修复建议：{issue['suggestion']}")
        st.divider()


_init_state()
env_cfg: WorkflowConfig = st.session_state.env_config

# -------------------------- 侧边栏：闭环流程图 + 参数配置 --------------------------
with st.sidebar:
    st.subheader("🗺️ 闭环工作流拓扑")
    st.graphviz_chart(
        """
        digraph {
            rankdir=TB;
            node [shape=box, style="rounded,filled", fontname="Microsoft YaHei", color="#4e79a7", fillcolor="#e6f0f9"];
            Start [label="输入需求 / 已有代码", fillcolor="#f28e2b", color="#f28e2b", fontcolor="white"];
            Coder [label="CoderAgent\\n生成初始代码"];
            Verifier [label="CodeVerifier\\nAST静态检查 + 沙箱运行"];
            Reviewer [label="ReviewerAgent\\n结构化审查报告"];
            Judge [shape=diamond, label="通过或达上限?", fillcolor="#fff2cc", color="#d6b656"];
            Fixer [label="FixerAgent\\n按问题精准修复"];
            End [label="输出最终代码与Diff", fillcolor="#59a14f", color="#59a14f", fontcolor="white"];

            Start -> Coder [label="生成模式"];
            Start -> Verifier [label="直审模式"];
            Coder -> Verifier -> Reviewer -> Judge;
            Judge -> Fixer [label="未通过"];
            Fixer -> Verifier [label="复审闭环"];
            Judge -> End [label="通过/达上限"];
        }
        """,
        use_container_width=True,
    )

    st.divider()
    st.subheader("🔑 大模型配置")
    api_key = st.text_input("LLM API Key", value=env_cfg.llm_api_key, type="password")
    base_url = st.text_input("LLM Base URL", value=env_cfg.llm_base_url)
    model_name = st.text_input("模型名称", value=env_cfg.llm_model)
    temperature = st.slider("Temperature", 0.0, 1.0, float(env_cfg.temperature), 0.05)

    st.divider()
    st.subheader("⚙️ 闭环策略配置")
    max_iterations = st.slider("最大审查修复轮次", 1, 5, int(env_cfg.max_iterations), 1)
    enable_exec = st.checkbox("启用沙箱试运行验证", value=env_cfg.enable_execution_check)
    exec_timeout = st.number_input("沙箱执行超时(秒)", min_value=1, max_value=30, value=int(env_cfg.execution_timeout))

    runtime_config = WorkflowConfig(
        llm_api_key=api_key.strip(),
        llm_base_url=base_url.strip(),
        llm_model=model_name.strip(),
        temperature=temperature,
        max_retry=env_cfg.max_retry,
        request_timeout=env_cfg.request_timeout,
        max_iterations=int(max_iterations),
        enable_execution_check=enable_exec,
        execution_timeout=int(exec_timeout),
    )

# -------------------------- 主区域：双模式输入 + 实时状态 --------------------------
st.title("🔄 多 Agent 闭环代码审查与修复工作流")
st.caption("LangGraph 状态图编排 | AST 静态检查 + 沙箱运行验证 + 多轮审查修复闭环")
st.divider()

col_input, col_status = st.columns([3, 2])

with col_input:
    mode_label = st.radio(
        "选择工作模式",
        options=["需求生成 + 审查修复闭环", "已有代码直接审查与修复"],
        horizontal=True,
    )
    is_review_only = mode_label == "已有代码直接审查与修复"

    if not is_review_only:
        preset = st.selectbox("内置需求示例", list(DEMO_REQUIREMENTS.keys()))
        requirement_text = st.text_area(
            "功能需求描述",
            value=DEMO_REQUIREMENTS[preset],
            height=150,
        )
        pasted_code = ""
    else:
        preset_bug = st.selectbox("内置缺陷代码案例", list(DEMO_BUGGY_CODE.keys()))
        pasted_code = st.text_area(
            "粘贴待审查的 Python 代码",
            value=DEMO_BUGGY_CODE[preset_bug],
            height=180,
        )
        requirement_text = st.text_input("补充背景需求（可选）", value="")

    btn1, btn2 = st.columns(2)
    with btn1:
        run_clicked = st.button("🚀 启动闭环工作流", type="primary", use_container_width=True)
    with btn2:
        reset_clicked = st.button("🔄 重置结果", use_container_width=True)

with col_status:
    st.subheader("📊 运行概览")
    if st.session_state.workflow_error:
        st.error(st.session_state.workflow_error)
    elif st.session_state.workflow_result is None:
        st.info("👈 请在左侧输入需求或待审代码，点击「启动闭环工作流」")
    else:
        res = st.session_state.workflow_result
        passed = res.get("review_passed", False)
        if passed:
            st.success(f"✅ 审查通过：{res.get('review_summary', '')}")
        else:
            st.warning(f"⚠️ 达到最大轮次：{res.get('review_summary', '')}")

        m1, m2, m3 = st.columns(3)
        m1.metric("审查轮次", f"{res.get('iteration', 0)}/{res.get('max_iterations', 3)}")
        m2.metric("最终问题数", len(res.get("review_issues", [])))
        ver = res.get("verification") or {}
        exec_status = "通过" if (ver.get("executed") and ver.get("exec_ok")) else ("未执行" if not ver.get("executed") else "失败")
        m3.metric("沙箱运行", exec_status)

if reset_clicked:
    st.session_state.workflow_result = None
    st.session_state.workflow_error = ""
    st.rerun()

# -------------------------- 执行流式闭环工作流 --------------------------
if run_clicked:
    st.session_state.workflow_error = ""
    validation_err = runtime_config.validate()
    if validation_err:
        st.error(validation_err)
    elif not is_review_only and not requirement_text.strip():
        st.error("请输入代码功能需求。")
    elif is_review_only and not pasted_code.strip():
        st.error("请粘贴待审查的 Python 代码。")
    else:
        initial_state: Dict[str, Any] = {
            "mode": "review_only" if is_review_only else "generate",
            "requirement": requirement_text.strip(),
            "initial_code": pasted_code.strip() if is_review_only else "",
            "current_code": pasted_code.strip() if is_review_only else "",
            "iteration": 0,
            "max_iterations": runtime_config.max_iterations,
            "iteration_history": [],
            "logs": ["[System] 启动多 Agent 代码审查闭环工作流"],
        }

        accumulated: Dict[str, Any] = dict(initial_state)
        try:
            workflow = build_workflow(runtime_config)
            with st.status("正在执行多 Agent 闭环工作流...", expanded=True) as status_box:
                for step_update in workflow.stream(initial_state, stream_mode="updates"):
                    for node_name, delta in step_update.items():
                        st.write(NODE_LABELS.get(node_name, f"执行节点：{node_name}"))
                        if isinstance(delta, dict):
                            for key, val in delta.items():
                                if key in {"logs", "iteration_history"} and isinstance(val, list):
                                    accumulated[key] = list(accumulated.get(key, [])) + val
                                else:
                                    accumulated[key] = val
                            for log_msg in delta.get("logs", []):
                                st.caption(log_msg)

                status_box.update(label="✅ 工作流执行完成", state="complete")

            st.session_state.workflow_result = accumulated
            st.rerun()
        except Exception as exc:
            st.session_state.workflow_error = f"工作流执行失败：{exc}"
            st.rerun()

# -------------------------- 结果详情面板 --------------------------
if st.session_state.workflow_result is not None:
    st.divider()
    res = st.session_state.workflow_result
    tabs = st.tabs([
        "💻 最终代码与验证",
        "🔍 结构化审查报告",
        "🔀 代码 Diff 对比",
        "📈 多轮迭代演进",
        "📜 执行日志与导出",
    ])

    with tabs[0]:
        final_code = res.get("current_code", "")
        st.code(final_code, language="python", line_numbers=True)
        st.download_button(
            "⬇️ 下载最终 Python 代码",
            data=final_code,
            file_name="reviewed_code.py",
            mime="text/x-python",
        )
        ver = res.get("verification") or {}
        if ver.get("executed"):
            st.markdown("**沙箱试运行结果**")
            if ver.get("exec_ok"):
                st.success(f"退出码 0（耗时 {ver.get('elapsed_ms', 0)} ms）")
            else:
                st.error(f"运行失败（耗时 {ver.get('elapsed_ms', 0)} ms）")
            if ver.get("stdout"):
                st.code(ver["stdout"], language="text")
            if ver.get("stderr"):
                st.code(ver["stderr"], language="text")

    with tabs[1]:
        _render_issues(res.get("review_issues", []))

    with tabs[2]:
        init_code = res.get("initial_code", "")
        final_code = res.get("current_code", "")
        diff_text = compute_unified_diff(init_code, final_code)
        if not diff_text:
            st.info("初始代码与最终代码完全一致，未发生修改。")
        else:
            st.markdown("**Unified Diff**")
            st.code(diff_text, language="diff")
            c1, c2 = st.columns(2)
            with c1:
                st.markdown("**初始代码**")
                st.code(init_code, language="python", line_numbers=True)
            with c2:
                st.markdown("**修复后最终代码**")
                st.code(final_code, language="python", line_numbers=True)

    with tabs[3]:
        history = res.get("iteration_history", [])
        if not history:
            st.info("暂无迭代记录。")
        else:
            for item in history:
                it_num = item.get("iteration", 0)
                it_pass = "✅ 通过" if item.get("passed") else "❌ 未通过"
                issue_cnt = len(item.get("issues", []))
                with st.expander(f"第 {it_num} 轮审查 | {it_pass} | 发现 {issue_cnt} 项问题 | 耗时 {item.get('elapsed_ms', 0)} ms"):
                    st.write(item.get("summary", ""))
                    st.code(item.get("code", ""), language="python", line_numbers=True)
                    if item.get("issues"):
                        for i_idx, iss in enumerate(item["issues"], 1):
                            st.caption(f"{i_idx}. [{iss.get('severity')}/{iss.get('category')}] {iss.get('description')}")

    with tabs[4]:
        for log_line in res.get("logs", []):
            st.text(log_line)
        report_md = render_markdown_report(res)
        st.download_button(
            "📥 导出完整 Markdown 审查报告",
            data=report_md,
            file_name="code_review_report.md",
            mime="text/markdown",
        )
