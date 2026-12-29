"""Modern Studio Workbench for ReviewMatrix AI: Interrupt & Supplement, Rollback/Retry, Full-Width Previews."""

from __future__ import annotations

import datetime
from typing import Any, Dict, List

import streamlit as st

from workflow.config import PROVIDER_PRESETS, WorkflowConfig, detect_provider_preset, test_llm_connection
from workflow.nodes import compute_unified_diff, render_markdown_report
from workflow.runner import WorkflowTaskRunner, build_rollback_state_from_iteration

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
    padding: 18px 24px;
    margin-bottom: 16px;
    box-shadow: 0 10px 30px rgba(0, 0, 0, 0.35);
}
.hero-title {
    font-size: 1.7rem;
    font-weight: 800;
    background: linear-gradient(90deg, #34d399, #60a5fa, #c084fc);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    margin: 0 0 6px 0;
}
.hero-subtitle { color: #b7c4e0; font-size: 0.94rem; margin: 0 0 10px 0; }
.pill-row { display: flex; flex-wrap: wrap; gap: 8px; }
.pill {
    display: inline-block; padding: 3px 10px; border-radius: 999px;
    font-size: 0.78rem; font-weight: 600;
    background: rgba(59, 130, 246, 0.2); border: 1px solid rgba(96, 165, 250, 0.45); color: #dbeafe;
}
.pill-purple { background: rgba(168, 85, 247, 0.2); border-color: rgba(192, 132, 252, 0.45); color: #f3e8ff; }
.pill-green { background: rgba(16, 185, 129, 0.2); border-color: rgba(52, 211, 153, 0.45); color: #a7f3d0; }
.pill-amber { background: rgba(245, 158, 11, 0.2); border-color: rgba(251, 191, 36, 0.45); color: #fde68a; }
.score-card {
    background: rgba(17, 24, 39, 0.8);
    border: 1px solid rgba(99, 102, 241, 0.35);
    border-radius: 14px;
    padding: 16px;
    text-align: center;
    margin-bottom: 10px;
}
.score-value { font-size: 2.5rem; font-weight: 800; line-height: 1.1; }
.live-banner {
    background: rgba(59, 130, 246, 0.14);
    border: 1px solid rgba(96, 165, 250, 0.45);
    border-radius: 14px;
    padding: 14px 18px;
    margin: 10px 0;
}
.interrupt-banner {
    background: rgba(245, 158, 11, 0.14);
    border: 1px solid rgba(251, 191, 36, 0.48);
    border-radius: 14px;
    padding: 14px 18px;
    margin: 10px 0;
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
pre, code {
    font-size: 0.94rem !important;
    line-height: 1.58 !important;
}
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
    if "active_runner" not in st.session_state:
        st.session_state.active_runner = None
    if "interrupted_snapshot" not in st.session_state:
        st.session_state.interrupted_snapshot = None
    if "interrupted_runner" not in st.session_state:
        st.session_state.interrupted_runner = None
    if "last_initial_state" not in st.session_state:
        st.session_state.last_initial_state = None
    if "run_history" not in st.session_state:
        st.session_state.run_history = []
    if "input_req_val" not in st.session_state:
        st.session_state.input_req_val = DEMO_REQUIREMENTS["LRU 缓存（含边界与异常）"]
    if "input_code_val" not in st.session_state:
        st.session_state.input_code_val = DEMO_BUGGY_CODE["高危综合案例（eval 注入 + 可变默认参数 + 裸 except）"]
    if "mode_choice" not in st.session_state:
        st.session_state.mode_choice = "需求生成 + 多专家闭环审查"


def _on_provider_change() -> None:
    chosen = st.session_state.provider_select
    st.session_state.provider_name = chosen
    preset_url, preset_models = PROVIDER_PRESETS[chosen]
    if preset_url:
        st.session_state.base_url_val = preset_url
    if preset_models:
        st.session_state.model_val = preset_models[0]


def _launch_workflow(initial_state: Dict[str, Any], runtime_config: WorkflowConfig) -> None:
    st.session_state.workflow_error = ""
    st.session_state.interrupted_snapshot = None
    st.session_state.interrupted_runner = None
    st.session_state.last_initial_state = dict(initial_state)
    runner = WorkflowTaskRunner(config=runtime_config, initial_state=initial_state).start()
    st.session_state.active_runner = runner


def _record_history(initial_state: Dict[str, Any], status: str, score: int | None = None) -> None:
    ts = datetime.datetime.now().strftime("%H:%M:%S")
    label = (initial_state.get("requirement") or initial_state.get("initial_code") or "未命名任务").splitlines()[0][:36]
    st.session_state.run_history.insert(
        0,
        {
            "time": ts,
            "label": label,
            "status": status,
            "score": score,
            "initial_state": dict(initial_state),
        },
    )
    st.session_state.run_history = st.session_state.run_history[:10]


@st.dialog("🔍 全屏大屏代码与 Diff 预览", width="large")
def _open_fullscreen_code_dialog(title: str, code: str, language: str = "python") -> None:
    st.subheader(title)
    st.caption(f"共 {len(code.splitlines())} 行")
    st.code(code, language=language, line_numbers=True)
    st.download_button(
        "⬇️ 下载当前内容",
        data=code,
        file_name="code_preview.diff" if language == "diff" else "reviewed_code.py",
    )


def _render_graphviz_topology(completed_nodes: List[str]) -> str:
    done = set(completed_nodes)

    def _node_style(nid: str, default_fill: str, default_border: str) -> str:
        if nid in done:
            return 'fillcolor="#065f46", color="#34d399", penwidth=2.5'
        return f'fillcolor="{default_fill}", color="{default_border}"'

    return f"""
    digraph {{
        bgcolor="transparent";
        rankdir=LR;
        nodesep=0.45;
        ranksep=0.55;
        node [shape=box, style="rounded,filled", fontname="Microsoft YaHei", fontsize=12, fontcolor="#f8fafc", margin="0.18,0.12"];
        edge [color="#94a3b8", fontcolor="#cbd5e1", fontsize=10, penwidth=1.4];

        Start [label="需求 / 已有代码", fillcolor="#d97706", color="#f59e0b"];
        Coder [label="CoderAgent\\n生成代码", {_node_style("coder", "#1e293b", "#60a5fa")}];
        Verifier [label="CodeVerifier\\nAST 静态 + 沙箱", {_node_style("verifier", "#1e293b", "#60a5fa")}];
        Tester [label="TesterAgent\\n对抗性 pytest", {_node_style("tester", "#1e293b", "#38bdf8")}];
        Sec [label="SecurityAuditor\\n安全审计", {_node_style("security_reviewer", "#3b1d2e", "#f43f5e")}];
        Log [label="LogicEdgeReviewer\\n逻辑与边界", {_node_style("logic_reviewer", "#1e2a4a", "#3b82f6")}];
        Sty [label="StyleMaintainability\\n规范与复杂度", {_node_style("style_reviewer", "#2d1f4b", "#a855f7")}];
        Arb [label="ReviewArbitrator\\n汇总裁决 (0-100分)", {_node_style("arbitrator", "#0f3d3e", "#10b981")}];
        Fixer [label="FixerAgent\\n综合修复", {_node_style("fixer", "#3b2f13", "#f59e0b")}];
        End [label="最终报告 & Diff", fillcolor="#065f46", color="#34d399"];

        Start -> Coder [label="生成模式"];
        Start -> Verifier [label="直审模式"];
        Coder -> Verifier -> Tester;
        Tester -> Sec;
        Tester -> Log;
        Tester -> Sty;
        Sec -> Arb;
        Log -> Arb;
        Sty -> Arb;
        Arb -> Fixer [label="未通过"];
        Fixer -> Verifier [label="闭环复审", style=dashed, color="#fbbf24"];
        Arb -> End [label="通过 / 达上限"];
    }}
    """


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
            f"<div style='color:#93c5fd;font-size:0.88rem;margin-top:6px;'>💡 建议：{issue['suggestion']}</div>"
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

# -------------------------- 侧边栏：多厂商中心 + 策略 + 历史任务回滚 --------------------------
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
    st.markdown("### ⏪ 历史指令回滚栈")
    if not st.session_state.run_history:
        st.caption("暂无历史任务记录")
    else:
        for h_idx, h_item in enumerate(st.session_state.run_history):
            score_tag = f" · {h_item['score']}分" if h_item.get("score") is not None else ""
            btn_text = f"[{h_item['time']}] {h_item['status']}{score_tag} | {h_item['label']}"
            if st.button(btn_text, key=f"hist_restore_{h_idx}", use_container_width=True):
                st_init = h_item["initial_state"]
                if st_init.get("mode") == "review_only":
                    st.session_state.mode_choice = "已有代码 / 文件上传直接审查修复"
                    st.session_state.input_code_val = st_init.get("initial_code", "")
                    st.session_state.input_req_val = st_init.get("requirement", "")
                else:
                    st.session_state.mode_choice = "需求生成 + 多专家闭环审查"
                    st.session_state.input_req_val = st_init.get("requirement", "")
                st.rerun()

# -------------------------- 主页面 Hero Banner --------------------------
st.markdown(
    f"""
    <div class="hero-banner">
        <div class="hero-title">🛡️ ReviewMatrix AI · 多专家并行代码审查与闭环修复工作台</div>
        <div class="hero-subtitle">支持运行中随时中断补充评审要求 · 失败一键重试与任意轮次代码回滚 · 大屏全宽拓扑图与代码 Diff 预览</div>
        <div class="pill-row">
            <span class="pill">🔌 厂商：{st.session_state.provider_name}</span>
            <span class="pill">🤖 模型：{runtime_config.llm_model or '未设置'}</span>
            <span class="pill pill-purple">👥 3 专家并行审查</span>
            <span class="pill pill-amber">⏹️ 可中断补充 / ⏪ 历史回滚</span>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

# -------------------------- 输入与状态区 --------------------------
is_running = st.session_state.active_runner is not None
col_input, col_status = st.columns([3, 2])

with col_input:
    mode_label = st.radio(
        "选择工作模式",
        options=["需求生成 + 多专家闭环审查", "已有代码 / 文件上传直接审查修复"],
        horizontal=True,
        key="mode_choice",
        disabled=is_running,
    )
    is_review_only = mode_label == "已有代码 / 文件上传直接审查修复"

    if not is_review_only:
        preset_col1, preset_col2 = st.columns([3, 1.2])
        with preset_col1:
            preset = st.selectbox("内置高阶需求模板", list(DEMO_REQUIREMENTS.keys()), disabled=is_running)
        with preset_col2:
            if st.button("📋 填入模板", use_container_width=True, disabled=is_running):
                st.session_state.input_req_val = DEMO_REQUIREMENTS[preset]
                st.rerun()
        requirement_text = st.text_area("功能需求描述", key="input_req_val", height=150, disabled=is_running)
        pasted_code = ""
    else:
        uploaded = st.file_uploader("可选：直接上传本地 `.py` 文件", type=["py"], disabled=is_running)
        if uploaded is not None:
            st.session_state.input_code_val = uploaded.read().decode("utf-8", errors="replace")
        else:
            p_col1, p_col2 = st.columns([3, 1.2])
            with p_col1:
                preset_bug = st.selectbox("内置高危缺陷案例", list(DEMO_BUGGY_CODE.keys()), disabled=is_running)
            with p_col2:
                if st.button("📋 填入案例", use_container_width=True, disabled=is_running):
                    st.session_state.input_code_val = DEMO_BUGGY_CODE[preset_bug]
                    st.rerun()
        pasted_code = st.text_area("待审查的 Python 代码", key="input_code_val", height=190, disabled=is_running)
        requirement_text = st.text_input("补充业务需求（可选）", key="input_req_val", disabled=is_running)

    b1, b2, b3 = st.columns(3)
    with b1:
        run_clicked = st.button("🚀 启动闭环工作流", type="primary", use_container_width=True, disabled=is_running)
    with b2:
        retry_clicked = st.button(
            "🔄 一键重试上次任务",
            use_container_width=True,
            disabled=is_running or st.session_state.last_initial_state is None,
        )
    with b3:
        reset_clicked = st.button("🧹 清空结果", use_container_width=True, disabled=is_running)

with col_status:
    st.markdown("### 📊 质量裁决总览")
    if st.session_state.workflow_error:
        st.error(st.session_state.workflow_error)
        if st.session_state.last_initial_state is not None and not is_running:
            if st.button("🔄 任务失败 · 一键直接重试（免复制）", type="primary", use_container_width=True):
                _launch_workflow(st.session_state.last_initial_state, runtime_config)
                st.rerun()
    elif st.session_state.workflow_result is None:
        st.info("👈 输入需求或上传/粘贴待审代码，点击「启动闭环工作流」。运行中可随时中断并补充意见。")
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
    st.session_state.interrupted_snapshot = None
    st.session_state.interrupted_runner = None
    st.rerun()

if retry_clicked and st.session_state.last_initial_state is not None:
    validation_err = runtime_config.validate()
    if validation_err:
        st.error(validation_err)
    else:
        _launch_workflow(st.session_state.last_initial_state, runtime_config)
        st.rerun()

if run_clicked:
    validation_err = runtime_config.validate()
    if validation_err:
        st.error(validation_err)
    elif not is_review_only and not requirement_text.strip():
        st.error("请输入代码功能需求。")
    elif is_review_only and not pasted_code.strip():
        st.error("请粘贴或上传待审查的 Python 代码。")
    else:
        init_state: Dict[str, Any] = {
            "mode": "review_only" if is_review_only else "generate",
            "requirement": requirement_text.strip(),
            "initial_code": pasted_code.strip() if is_review_only else "",
            "current_code": pasted_code.strip() if is_review_only else "",
            "iteration": 0,
            "max_iterations": runtime_config.max_iterations,
            "iteration_history": [],
            "logs": ["[System] 启动多专家并行审查闭环工作流"],
        }
        _launch_workflow(init_state, runtime_config)
        st.rerun()

# -------------------------- 实时后台执行监控 + 随时中断按钮 --------------------------
if st.session_state.active_runner is not None:

    @st.fragment(run_every=0.5)
    def _live_workflow_monitor() -> None:
        runner: WorkflowTaskRunner | None = st.session_state.active_runner
        if runner is None:
            return
        snap = runner.snapshot()
        status = snap["status"]

        if status == "running":
            nodes_done = snap["completed_nodes"]
            st.markdown(
                f"""
                <div class="live-banner">
                    <b>⚡ 多专家闭环工作流正在运行</b>（已耗时 {snap['elapsed_ms'] / 1000:.1f}s · 已完成 {len(nodes_done)} 个节点）
                    <div style="font-size:0.84rem;color:#cbd5e1;margin-top:4px;">可随时点击下方按钮中断，保留当前已生成的阶段代码并补充新的评审/修改意见。</div>
                </div>
                """,
                unsafe_allow_html=True,
            )
            if st.button("⏹️ 立即中断并补充评审/修改要求", type="primary", use_container_width=True):
                runner.request_cancel()
                st.session_state.interrupted_snapshot = runner.snapshot()
                st.session_state.interrupted_runner = runner
                st.session_state.active_runner = None
                _record_history(snap["initial_state"], "⏸️ 已中断")
                st.rerun(scope="app")

            for n_name in nodes_done[-8:]:
                st.write(NODE_LABELS.get(n_name, f"完成节点：{n_name}"))
            for log_line in snap["state"].get("logs", [])[-5:]:
                st.caption(log_line)
            return

        # Finished -> commit to session_state
        st.session_state.active_runner = None
        if status == "completed":
            st.session_state.workflow_result = snap["state"]
            _record_history(snap["initial_state"], "✅ 完成", score=int(snap["state"].get("quality_score", 0)))
        elif status == "error":
            st.session_state.workflow_error = snap["error_message"] or "执行出错"
            _record_history(snap["initial_state"], "❌ 失败")
        elif status == "cancelled":
            st.session_state.interrupted_snapshot = snap
            st.session_state.interrupted_runner = runner
            _record_history(snap["initial_state"], "⏸️ 已中断")
        st.rerun(scope="app")

    _live_workflow_monitor()

# -------------------------- 中断后「补充信息并继续」交互面板 --------------------------
if st.session_state.interrupted_snapshot is not None and st.session_state.active_runner is None:
    isnap = st.session_state.interrupted_snapshot
    irunner: WorkflowTaskRunner | None = st.session_state.interrupted_runner
    partial_code = (isnap["state"].get("current_code") or "").strip()

    st.markdown(
        """
        <div class="interrupt-banner">
            <b>⏸️ 工作流已中断 · 你可以补充额外要求后基于当前进度继续</b>
            <div style="font-size:0.86rem;color:#fef3c7;margin-top:4px;">已完整保留原需求与中断前产出的阶段代码/日志，无需复制粘贴。</div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    if partial_code:
        with st.expander("👀 查看中断前已产出的阶段代码", expanded=True):
            st.code(partial_code, language="python", line_numbers=True)

    sup_text = st.text_area(
        "补充信息 / 评审约束（例如：不要修改函数签名、改用 numpy 实现、必须处理空输入异常）",
        height=90,
        key="wf_supplement_box",
    )
    sc1, sc2, sc3 = st.columns(3)
    with sc1:
        if st.button("▶️ 带着补充要求继续审查修复", type="primary", use_container_width=True):
            if not sup_text.strip():
                st.warning("请先填写要补充的要求，或点击「直接重试原任务」。")
            else:
                resumed_state = (
                    irunner.build_resume_state(sup_text, max_iterations=runtime_config.max_iterations)
                    if irunner is not None
                    else isnap["initial_state"]
                )
                _launch_workflow(resumed_state, runtime_config)
                st.rerun()
    with sc2:
        if st.button("🔄 直接重试原任务", use_container_width=True):
            _launch_workflow(isnap["initial_state"], runtime_config)
            st.rerun()
    with sc3:
        if st.button("✖️ 关闭中断面板", use_container_width=True):
            st.session_state.interrupted_snapshot = None
            st.session_state.interrupted_runner = None
            st.rerun()

# -------------------------- 全宽 7 标签页结果与大屏预览面板 --------------------------
st.divider()
res = st.session_state.workflow_result
completed_for_graph = (
    st.session_state.active_runner.snapshot()["completed_nodes"]
    if st.session_state.active_runner is not None
    else (["coder", "verifier", "tester", "security_reviewer", "logic_reviewer", "style_reviewer", "arbitrator"] if res else [])
)

tabs = st.tabs([
    "💻 最终代码与沙箱",
    "🛡️ 多专家审查报告",
    "🎯 TesterAgent 测试",
    "🔀 大屏 Diff 对比",
    "📈 评分演进与轮次回滚",
    "🗺️ 大屏架构拓扑图",
    "📜 日志与报告导出",
])

with tabs[0]:
    if res is None:
        st.info("运行完成后在此大屏展示最终代码与沙箱运行输出。")
    else:
        final_code = res.get("current_code", "")
        c_act1, c_act2, _ = st.columns([1.4, 1.4, 4])
        with c_act1:
            if st.button("🔍 全屏放大查看代码", use_container_width=True):
                _open_fullscreen_code_dialog("最终修复后代码", final_code, language="python")
        with c_act2:
            st.download_button(
                "⬇️ 下载 Python 代码",
                data=final_code,
                file_name="reviewed_code.py",
                mime="text/x-python",
                use_container_width=True,
            )
        st.code(final_code, language="python", line_numbers=True)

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
    if res is None:
        st.info("运行完成后在此展示 3 位并行专家 + AST/沙箱/pytest 的结构化审查报告。")
    else:
        _render_issues(res.get("review_issues", []))

with tabs[2]:
    if res is None:
        st.info("运行完成后在此展示 TesterAgent 自动生成的 pytest 测试代码与执行结果。")
    else:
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
    if res is None:
        st.info("运行完成后在此全宽展示初始代码与修复后代码的 Unified Diff 与左右双栏对比。")
    else:
        init_code = res.get("initial_code", "")
        final_code = res.get("current_code", "")
        diff_text = compute_unified_diff(init_code, final_code)
        if not diff_text:
            st.info("初始代码与最终代码完全一致，未发生修改。")
        else:
            if st.button("🔍 全屏放大查看 Diff", key="btn_full_diff"):
                _open_fullscreen_code_dialog("Unified Diff 全屏对比", diff_text, language="diff")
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
    if res is None or not res.get("iteration_history"):
        st.info("运行完成后在此展示每轮质量评分上升曲线，并支持一键回滚到任意轮次的代码快照。")
    else:
        history = res["iteration_history"]
        round_labels = [f"第 {h.get('iteration', i + 1)} 轮" for i, h in enumerate(history)]
        scores = [int(h.get("quality_score", 0)) for h in history]
        issue_counts = [len(h.get("issues", [])) for h in history]

        table_rows = [
            {
                "审查轮次": lbl,
                "综合质量评分 (0-100)": sc,
                "问题总数": ic,
                "裁决结果": "✅ 通过" if h.get("passed") else "❌ 未通过",
            }
            for lbl, sc, ic, h in zip(round_labels, scores, issue_counts, history)
        ]

        st.markdown("**各轮审查质量演进**")
        if len(history) == 1:
            st.info(
                f"🎉 当前任务在第 1 轮即完成审查（质量分 **{scores[0]}/100**，问题数 **{issue_counts[0]}** 项），"
                "单轮数据无法连成折线，已自动切换为柱状图与明细表展示（当触发 2 轮及以上闭环修复时将自动绘制上升折线图）。"
            )
            st.bar_chart(
                {
                    "指标": ["综合质量评分 (0-100)", "问题总数"],
                    "数值": [scores[0], issue_counts[0]],
                },
                x="指标",
                y="数值",
            )
        else:
            st.line_chart(
                {
                    "审查轮次": round_labels,
                    "综合质量评分 (0-100)": scores,
                    "问题总数": issue_counts,
                },
                x="审查轮次",
                y=["综合质量评分 (0-100)", "问题总数"],
            )

        st.dataframe(table_rows, use_container_width=True, hide_index=True)

        for idx, item in enumerate(history):
            it_num = item.get("iteration", idx + 1)
            it_score = item.get("quality_score", 0)
            it_pass = "✅ 通过" if item.get("passed") else "❌ 未通过"
            with st.expander(f"第 {it_num} 轮 | 质量分 {it_score}/100 | {it_pass} | 发现 {len(item.get('issues', []))} 项问题"):
                st.write(item.get("summary", ""))
                st.code(item.get("code", ""), language="python", line_numbers=True)
                rb_sup = st.text_input(
                    "回滚到此轮并补充新要求（可选）",
                    key=f"rb_sup_{idx}",
                    placeholder="例如：保留此轮实现思路，但修复除零与类型注解问题",
                )
                if st.button(f"⏪ 回滚到第 {it_num} 轮代码并继续审查修复", key=f"rb_btn_{idx}", disabled=is_running):
                    rb_state = build_rollback_state_from_iteration(
                        res, idx, rb_sup, max_iterations=runtime_config.max_iterations
                    )
                    _launch_workflow(rb_state, runtime_config)
                    st.rerun()

with tabs[5]:
    st.markdown("**LangGraph Fan-Out / Fan-In 多专家并行闭环架构图（大屏高清视图，绿色高亮为已执行节点）**")
    st.graphviz_chart(_render_graphviz_topology(completed_for_graph), use_container_width=True)

with tabs[6]:
    if res is None:
        st.info("暂无执行日志。")
    else:
        for log_line in res.get("logs", []):
            st.text(log_line)
        report_md = render_markdown_report(res)
        st.download_button(
            "📥 导出完整 Markdown 审查报告",
            data=report_md,
            file_name="reviewmatrix_report.md",
            mime="text/markdown",
        )
