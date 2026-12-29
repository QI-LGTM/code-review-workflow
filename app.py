"""Modern Studio Workbench for the Parallel Multi-Specialist Code Review & Closed-Loop Repair Workflow."""

from __future__ import annotations

from typing import Any, Dict, List

import streamlit as st

from workflow.config import PROVIDER_PRESETS, WorkflowConfig, detect_provider_preset, test_llm_connection
from workflow.graph import build_workflow
from workflow.nodes import compute_unified_diff, render_markdown_report

st.set_page_config(
    page_title="ReviewMatrix AI · 多专家并行代码审查与闭环修复",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)

CUSTOM_CSS = """
<style>
.stApp {
    background: radial-gradient(circle at top left, #171f3a 0%, #0b1020 52%, #070a14 100%);
    color: #e8eefc;
}
section[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #0f1629 0%, #0a0f1d 100%);
    border-right: 1px solid rgba(99, 132, 255, 0.18);
}
.hero-banner {
    background: linear-gradient(135deg, rgba(16, 185, 129, 0.16) 0%, rgba(59, 130, 246, 0.18) 50%, rgba(168, 85, 247, 0.18) 100%);
    border: 1px solid rgba(96, 165, 250, 0.35);
    border-radius: 16px;
    padding: 20px 24px;
    margin-bottom: 18px;
    box-shadow: 0 10px 30px rgba(0, 0, 0, 0.35);
}
.hero-title {
    font-size: 1.75rem;
    font-weight: 800;
    background: linear-gradient(90deg, #34d399, #60a5fa, #c084fc);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    margin: 0 0 6px 0;
}
.hero-subtitle {
    color: #b7c4e0;
    font-size: 0.94rem;
    margin: 0 0 12px 0;
}
.pill-row {
    display: flex;
    flex-wrap: wrap;
    gap: 8px;
}
.pill {
    display: inline-block;
    padding: 3px 10px;
    border-radius: 999px;
    font-size: 0.78rem;
    font-weight: 600;
    background: rgba(59, 130, 246, 0.2);
    border: 1px solid rgba(96, 165, 250, 0.45);
    color: #dbeafe;
}
.pill-purple {
    background: rgba(168, 85, 247, 0.2);
    border-color: rgba(192, 132, 252, 0.45);
    color: #f3e8ff;
}
.pill-green {
    background: rgba(16, 185, 129, 0.2);
    border-color: rgba(52, 211, 153, 0.45);
    color: #a7f3d0;
}
.score-card {
    background: rgba(17, 24, 39, 0.8);
    border: 1px solid rgba(99, 102, 241, 0.35);
    border-radius: 14px;
    padding: 16px;
    text-align: center;
    margin-bottom: 10px;
}
.score-value {
    font-size: 2.5rem;
    font-weight: 800;
    line-height: 1.1;
}
.issue-card {
    background: rgba(17, 24, 39, 0.75);
    border-left: 4px solid #60a5fa;
    border-radius: 10px;
    padding: 12px 14px;
    margin-bottom: 10px;
}
.issue-critical { border-left-color: #ef4444; }
.issue-warning { border-left-color: #f59e0b; }
.issue-info { border-left-color: #38bdf8; }
</style>
"""

st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

DEMO_REQUIREMENTS = {
    "LRU 缓存（含边界与异常）": "使用 Python 标准库实现一个定容 LRU 缓存类，支持 get/put 操作和容量非法校验，并附上自测示例。",
    "二分查找（多边界校验）": "实现一个带类型注解和异常处理的二分查找函数，支持空列表、单元素和目标不存在场景，并附上自测示例。",
    "高频词统计分析器": "编写一个统计英文段落中 Top-N 高频词的函数，忽略大小写和标点，处理 N<=0 或空文本等边界条件。",
}

DEMO_BUGGY_CODE = {
    "高危综合案例（eval 注入 + 可变默认参数 + 裸 except）": '''def collect_and_eval(expr, items=[]):
    try:
        val = eval(expr)
        items.append(val)
        return items
    except:
        return items

print(collect_and_eval("1 + 2"))
print(collect_and_eval("3 + 4"))
''',
    "越界 + 除零双逻辑缺陷": '''def average(nums):
    total = 0
    for i in range(len(nums) + 1):
        total += nums[i]
    return total / len(nums)

print(average([10, 20, 30]))
''',
}

NODE_LABELS = {
    "coder": "💻 CoderAgent · 生成初始代码",
    "verifier": "🧪 CodeVerifier · AST 静态扫描 + 沙箱运行",
    "tester": "🎯 TesterAgent · 生成对抗性 pytest 并执行",
    "security_reviewer": "🛡️ SecurityAuditor · 并行安全审计",
    "logic_reviewer": "🧠 LogicEdgeReviewer · 并行逻辑与边界审查",
    "style_reviewer": "✨ StyleMaintainability · 并行规范与可维护性审查",
    "arbitrator": "⚖️ ReviewArbitrator · 汇总裁决与 0-100 质量评分",
    "fixer": "🛠️ FixerAgent · 综合修复并送回复审闭环",
}


def _init_state() -> None:
    if "env_config" not in st.session_state:
        st.session_state.env_config = WorkflowConfig.from_env()
    if "provider_name" not in st.session_state:
        st.session_state.provider_name = detect_provider_preset(st.session_state.env_config.llm_base_url)
    if "base_url_val" not in st.session_state:
        st.session_state.base_url_val = st.session_state.env_config.llm_base_url
    if "model_val" not in st.session_state:
        st.session_state.model_val = st.session_state.env_config.llm_model
    if "workflow_result" not in st.session_state:
        st.session_state.workflow_result = None
    if "workflow_error" not in st.session_state:
        st.session_state.workflow_error = ""


def _on_provider_change() -> None:
    chosen = st.session_state.provider_select
    st.session_state.provider_name = chosen
    preset_url, preset_models = PROVIDER_PRESETS[chosen]
    if preset_url:
        st.session_state.base_url_val = preset_url
    if preset_models:
        st.session_state.model_val = preset_models[0]


def _render_issues(issues: List[Dict[str, Any]]) -> None:
    if not issues:
        st.success("🎉 多专家评审零问题通过！")
        return

    c_f1, c_f2 = st.columns(2)
    with c_f1:
        severities = st.multiselect(
            "按严重级别筛选",
            options=["Critical", "Warning", "Info"],
            default=["Critical", "Warning", "Info"],
        )
    all_sources = sorted({i.get("source", "llm") for i in issues})
    with c_f2:
        chosen_sources = st.multiselect("按审查专家/引擎筛选", options=all_sources, default=all_sources)

    filtered = [
        i for i in issues
        if i.get("severity") in severities and i.get("source", "llm") in chosen_sources
    ]

    badge_map = {"Critical": "🔴 Critical", "Warning": "🟠 Warning", "Info": "🔵 Info"}
    source_map = {
        "static": "⚙️ AST 静态引擎",
        "runtime": "▶️ 沙箱运行",
        "tester": "🎯 TesterAgent",
        "security": "🛡️ SecurityAuditor",
        "logic": "🧠 LogicEdgeReviewer",
        "style": "✨ StyleMaintainability",
    }
    css_map = {"Critical": "issue-critical", "Warning": "issue-warning", "Info": "issue-info"}

    for idx, issue in enumerate(filtered, 1):
        sev = issue.get("severity", "Warning")
        sev_label = badge_map.get(sev, sev)
        cat = issue.get("category", "Logic")
        src = source_map.get(issue.get("source", "llm"), issue.get("source", ""))
        loc = f"第 {issue['line']} 行" if issue.get("line") else "全局"
        suggestion_html = (
            f"<div style='color:#93c5fd;font-size:0.86rem;margin-top:6px;'>💡 建议：{issue['suggestion']}</div>"
            if issue.get("suggestion")
            else ""
        )
        st.markdown(
            f"""
            <div class="issue-card {css_map.get(sev, '')}">
                <div style="font-weight:700;margin-bottom:4px;">{idx}. {sev_label} · <code>{cat}</code> · {loc} · {src}</div>
                <div style="color:#e2e8f0;">{issue.get('description', '')}</div>
                {suggestion_html}
            </div>
            """,
            unsafe_allow_html=True,
        )


_init_state()
env_cfg: WorkflowConfig = st.session_state.env_config

# -------------------------- 侧边栏：多厂商中心 + Fan-Out/Fan-In 流程图 --------------------------
with st.sidebar:
    st.markdown("### 🔌 多厂商模型中心")
    provider_list = list(PROVIDER_PRESETS.keys())
    default_idx = provider_list.index(st.session_state.provider_name) if st.session_state.provider_name in provider_list else 0
    st.selectbox(
        "选择模型厂商（一键填充地址与模型）",
        options=provider_list,
        index=default_idx,
        key="provider_select",
        on_change=_on_provider_change,
    )

    api_key = st.text_input("LLM API Key", value=env_cfg.llm_api_key, type="password", placeholder="sk-...")
    base_url = st.text_input("LLM Base URL", key="base_url_val")

    _, recommended_models = PROVIDER_PRESETS[st.session_state.provider_name]
    if recommended_models:
        quick_model = st.selectbox(
            "推荐模型快捷选择",
            options=recommended_models + ["自定义输入"],
            index=recommended_models.index(st.session_state.model_val)
            if st.session_state.model_val in recommended_models
            else len(recommended_models),
        )
        if quick_model != "自定义输入":
            st.session_state.model_val = quick_model

    model_name = st.text_input("当前模型名称", key="model_val")
    temperature = st.slider("Temperature", 0.0, 1.0, float(env_cfg.temperature), 0.05)

    st.divider()
    st.markdown("### ⚙️ 闭环策略配置")
    max_iterations = st.slider("最大审查修复轮次", 1, 5, int(env_cfg.max_iterations), 1)
    enable_exec = st.checkbox("启用沙箱试运行验证", value=env_cfg.enable_execution_check)
    enable_tester = st.checkbox("启用 TesterAgent 对抗性 pytest", value=env_cfg.enable_tester_agent)
    exec_timeout = st.number_input("沙箱超时(秒)", min_value=1, max_value=30, value=int(env_cfg.execution_timeout))

    runtime_config = WorkflowConfig(
        llm_api_key=api_key.strip(),
        llm_base_url=base_url.strip(),
        llm_model=model_name.strip(),
        temperature=temperature,
        max_retry=env_cfg.max_retry,
        request_timeout=env_cfg.request_timeout,
        max_iterations=int(max_iterations),
        enable_execution_check=enable_exec,
        enable_tester_agent=enable_tester,
        execution_timeout=int(exec_timeout),
    )

    if st.button("🩺 测试 API 连通性", use_container_width=True):
        with st.spinner("正在检测接口连通性..."):
            ok, msg = test_llm_connection(runtime_config)
            if ok:
                st.success(msg)
            else:
                st.error(msg)

    st.divider()
    st.markdown("### 🗺️ Fan-Out / Fan-In 拓扑")
    st.graphviz_chart(
        """
        digraph {
            bgcolor="transparent";
            rankdir=TB;
            node [shape=box, style="rounded,filled", fontname="Microsoft YaHei", fontsize=10, color="#60a5fa", fillcolor="#1e293b", fontcolor="#f1f5f9"];
            edge [color="#94a3b8", fontcolor="#cbd5e1", fontsize=9];

            Start [label="需求 / 已有代码", fillcolor="#d97706", color="#f59e0b"];
            Coder [label="CoderAgent"];
            Verifier [label="CodeVerifier\\nAST + 沙箱"];
            Tester [label="TesterAgent\\n自动 pytest"];
            Sec [label="Security\\nAuditor", fillcolor="#3b1d2e", color="#f43f5e"];
            Log [label="Logic\\nReviewer", fillcolor="#1e2a4a", color="#3b82f6"];
            Sty [label="Style\\nReviewer", fillcolor="#2d1f4b", color="#a855f7"];
            Arb [label="ReviewArbitrator\\n汇总裁决 (0-100分)", fillcolor="#0f3d3e", color="#10b981"];
            Fixer [label="FixerAgent\\n综合修复", fillcolor="#3b2f13", color="#f59e0b"];
            End [label="最终报告 & Diff", fillcolor="#065f46", color="#34d399"];

            Start -> Coder [label="生成"];
            Start -> Verifier [label="直审"];
            Coder -> Verifier -> Tester;
            Tester -> Sec;
            Tester -> Log;
            Tester -> Sty;
            Sec -> Arb;
            Log -> Arb;
            Sty -> Arb;
            Arb -> Fixer [label="未通过"];
            Fixer -> Verifier [label="复审闭环"];
            Arb -> End [label="通过/上限"];
        }
        """,
        use_container_width=True,
    )

# -------------------------- 主页面 Hero Banner --------------------------
st.markdown(
    f"""
    <div class="hero-banner">
        <div class="hero-title">🛡️ ReviewMatrix AI · 多专家并行代码审查与闭环修复工作台</div>
        <div class="hero-subtitle">LangGraph Fan-Out / Fan-In 并行状态图 · 3 大评审专家协同 · TesterAgent 对抗性 pytest · 0-100 质量评分演进</div>
        <div class="pill-row">
            <span class="pill">🔌 厂商：{st.session_state.provider_name}</span>
            <span class="pill">🤖 模型：{runtime_config.llm_model or '未设置'}</span>
            <span class="pill pill-purple">👥 3 专家并行审查</span>
            <span class="pill pill-green">🎯 自动 pytest 倒逼修复</span>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

col_input, col_status = st.columns([3, 2])

with col_input:
    mode_label = st.radio(
        "选择工作模式",
        options=["需求生成 + 多专家闭环审查", "已有代码 / 文件上传直接审查修复"],
        horizontal=True,
    )
    is_review_only = mode_label == "已有代码 / 文件上传直接审查修复"

    if not is_review_only:
        preset = st.selectbox("内置高阶需求模板", list(DEMO_REQUIREMENTS.keys()))
        requirement_text = st.text_area("功能需求描述", value=DEMO_REQUIREMENTS[preset], height=140)
        pasted_code = ""
    else:
        uploaded = st.file_uploader("可选：直接上传本地 `.py` 文件", type=["py"])
        if uploaded is not None:
            default_code = uploaded.read().decode("utf-8", errors="replace")
        else:
            preset_bug = st.selectbox("或选择内置高危缺陷案例", list(DEMO_BUGGY_CODE.keys()))
            default_code = DEMO_BUGGY_CODE[preset_bug]
        pasted_code = st.text_area("待审查的 Python 代码", value=default_code, height=180)
        requirement_text = st.text_input("补充业务需求（可选）", value="")

    b1, b2 = st.columns(2)
    with b1:
        run_clicked = st.button("🚀 启动多专家闭环工作流", type="primary", use_container_width=True)
    with b2:
        reset_clicked = st.button("🔄 重置结果", use_container_width=True)

with col_status:
    st.markdown("### 📊 质量裁决总览")
    if st.session_state.workflow_error:
        st.error(st.session_state.workflow_error)
    elif st.session_state.workflow_result is None:
        st.info("👈 输入需求或上传/粘贴待审代码，点击「启动多专家闭环工作流」体验 3 专家并行审查与自动修复。")
    else:
        res = st.session_state.workflow_result
        score = int(res.get("quality_score", 0))
        score_color = "#34d399" if score >= 85 else ("#fbbf24" if score >= 60 else "#f87171")
        status_badge = "✅ 审查通过" if res.get("review_passed") else "⚠️ 已达最大轮次"
        st.markdown(
            f"""
            <div class="score-card">
                <div style="color:#94a3b8;font-size:0.85rem;">综合代码质量评分</div>
                <div class="score-value" style="color:{score_color};">{score} <span style="font-size:1.1rem;color:#94a3b8;">/ 100</span></div>
                <div style="margin-top:6px;font-weight:600;">{status_badge}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        m1, m2, m3 = st.columns(3)
        m1.metric("审查轮次", f"{res.get('iteration', 0)}/{res.get('max_iterations', 3)}")
        m2.metric("遗留问题", len(res.get("review_issues", [])))
        tr = res.get("test_report") or {}
        if tr.get("enabled"):
            m3.metric("pytest", f"{tr.get('passed_count', 0)}✅ / {tr.get('failed_count', 0)}❌")
        else:
            m3.metric("pytest", "未启用")

if reset_clicked:
    st.session_state.workflow_result = None
    st.session_state.workflow_error = ""
    st.rerun()

# -------------------------- 执行流式 Fan-Out/Fan-In 工作流 --------------------------
if run_clicked:
    st.session_state.workflow_error = ""
    validation_err = runtime_config.validate()
    if validation_err:
        st.error(validation_err)
    elif not is_review_only and not requirement_text.strip():
        st.error("请输入代码功能需求。")
    elif is_review_only and not pasted_code.strip():
        st.error("请粘贴或上传待审查的 Python 代码。")
    else:
        initial_state: Dict[str, Any] = {
            "mode": "review_only" if is_review_only else "generate",
            "requirement": requirement_text.strip(),
            "initial_code": pasted_code.strip() if is_review_only else "",
            "current_code": pasted_code.strip() if is_review_only else "",
            "iteration": 0,
            "max_iterations": runtime_config.max_iterations,
            "iteration_history": [],
            "logs": ["[System] 启动多专家并行审查闭环工作流"],
        }

        accumulated: Dict[str, Any] = dict(initial_state)
        try:
            workflow = build_workflow(runtime_config)
            with st.status("⚡ 正在执行多专家并行审查与闭环修复...", expanded=True) as status_box:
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

                status_box.update(label="✅ 多专家闭环工作流执行完成", state="complete")

            st.session_state.workflow_result = accumulated
            st.rerun()
        except Exception as exc:
            st.session_state.workflow_error = f"工作流执行失败：{exc}"
            st.rerun()

# -------------------------- 6 标签页结果详情面板 --------------------------
if st.session_state.workflow_result is not None:
    st.divider()
    res = st.session_state.workflow_result
    tabs = st.tabs([
        "💻 最终代码与沙箱",
        "🛡️ 多专家审查报告",
        "🎯 TesterAgent 测试",
        "🔀 代码 Diff 对比",
        "📈 评分演进趋势",
        "📜 日志与报告导出",
    ])

    with tabs[0]:
        final_code = res.get("current_code", "")
        st.code(final_code, language="python", line_numbers=True)
        st.download_button(
            "⬇️ 下载修复后的 Python 代码",
            data=final_code,
            file_name="reviewed_code.py",
            mime="text/x-python",
        )
        ver = res.get("verification") or {}
        if ver.get("executed"):
            st.markdown("**沙箱试运行输出**")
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
        tr = res.get("test_report") or {}
        if not tr.get("enabled"):
            st.info("本次运行未启用 TesterAgent 或语法未通过跳过。")
        else:
            if tr.get("passed"):
                st.success(f"pytest 全部通过（passed={tr.get('passed_count', 0)}，耗时 {tr.get('elapsed_ms', 0)} ms）")
            else:
                st.error(f"pytest 存在失败（passed={tr.get('passed_count', 0)}, failed={tr.get('failed_count', 0)}）")
            if tr.get("generated_test_code"):
                st.markdown("**TesterAgent 自动生成的边界测试代码 (`test_target.py`)**")
                st.code(tr["generated_test_code"], language="python", line_numbers=True)
            if tr.get("output"):
                st.markdown("**pytest 执行输出**")
                st.code(tr["output"], language="text")

    with tabs[3]:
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

    with tabs[4]:
        history = res.get("iteration_history", [])
        if not history:
            st.info("暂无迭代数据。")
        else:
            chart_data = {
                "综合质量评分 (0-100)": [int(h.get("quality_score", 0)) for h in history],
                "问题总数": [len(h.get("issues", [])) for h in history],
            }
            st.markdown("**各轮审查质量演进曲线**")
            st.line_chart(chart_data)

            for item in history:
                it_num = item.get("iteration", 0)
                it_score = item.get("quality_score", 0)
                it_pass = "✅ 通过" if item.get("passed") else "❌ 未通过"
                with st.expander(f"第 {it_num} 轮 | 质量分 {it_score}/100 | {it_pass} | 发现 {len(item.get('issues', []))} 项问题"):
                    st.write(item.get("summary", ""))
                    st.code(item.get("code", ""), language="python", line_numbers=True)

    with tabs[5]:
        for log_line in res.get("logs", []):
            st.text(log_line)
        report_md = render_markdown_report(res)
        st.download_button(
            "📥 导出完整 Markdown 审查报告",
            data=report_md,
            file_name="reviewmatrix_report.md",
            mime="text/markdown",
        )
