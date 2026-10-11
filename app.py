import streamlit as st
import os
from dotenv import load_dotenv
from workflow.graph import build_workflow

# 加载环境变量
load_dotenv()

# -------------------------- 页面基础配置 --------------------------
st.set_page_config(
    page_title="多Agent代码审查工作流",
    page_icon="🔄",
    layout="wide"
)

# 初始化会话状态
if "result" not in st.session_state:
    st.session_state.result = None

# -------------------------- 页面标题 --------------------------
st.title("🔄 多Agent代码审查工作流系统")
st.caption("基于LangGraph编排 | 智谱大模型驱动 | 自动代码审查与修复")
st.divider()

# -------------------------- 左侧：流程图 + 配置项 --------------------------
with st.sidebar:
    st.subheader("📋 工作流流程图")
    st.graphviz_chart("""
    digraph {
        rankdir=TB;
        node [shape=box, style="rounded,filled", color="#4e79a7", fillcolor="#e6f0f9"];
        需求输入 [fillcolor="#f28e2b", color="#f28e2b"];
        编码Agent [label="编码Agent\n生成代码"];
        审查Agent [label="审查Agent\n语法+规范检查"];
        判断节点 [shape=diamond, label="有问题?", fillcolor="#fff2cc", color="#d6b656"];
        修复Agent [label="修复Agent\n自动修正代码"];
        流程结束 [fillcolor="#59a14f", color="#59a14f"];

        需求输入 -> 编码Agent -> 审查Agent -> 判断节点;
        判断节点 -> 是 [label="是"];
        判断节点 -> 流程结束 [label="否"];
        是 -> 修复Agent -> 流程结束;
    }
    """, use_container_width=True)

    st.divider()
    st.subheader("🔑 大模型配置")
    default_api_key = os.getenv("LLM_API_KEY", "")
    default_base_url = os.getenv("LLM_BASE_URL", "https://open.bigmodel.cn/api/paas/v4/")
    default_model = os.getenv("LLM_MODEL", "glm-4-flash")

    api_key = st.text_input("API密钥", value=default_api_key, type="password")
    base_url = st.text_input("API地址", value=default_base_url)
    model_name = st.text_input("模型名称", value=default_model)

    st.divider()
    st.subheader("⚙️ 高级配置")
    enable_log = st.checkbox("显示详细执行日志", value=True)
    st.divider()
    st.caption("💡 所有操作均在网页完成，无需命令行")

# -------------------------- 主区域：输入 + 启动 + 状态 --------------------------
col_input, col_status = st.columns([3, 2])

with col_input:
    st.subheader("✏️ 输入代码需求")
    user_requirement = st.text_area(
        "描述你想要生成的代码功能",
        value="实现一个计算两个数字之和的函数",
        height=120,
        label_visibility="collapsed"
    )
    btn_col1, btn_col2 = st.columns([1, 1])
    with btn_col1:
        run_clicked = st.button("🚀 启动工作流", type="primary", use_container_width=True)
    with btn_col2:
        reset_clicked = st.button("🔄 重置结果", use_container_width=True)

with col_status:
    st.subheader("📊 执行状态")
    if st.session_state.result is None:
        st.info("👈 请输入需求后点击启动")
    else:
        res = st.session_state.result
        # 修复：严格使用Streamlit允许的3种状态枚举值
        status_map = {
            "completed": ("complete", "✅ 执行完成"),
            "running": ("running", "⏳ 执行中"),
            "failed": ("error", "❌ 执行失败")
        }
        status_type, status_text = status_map.get(res["status"], ("running", res["status"]))
        st.status(status_text, state=status_type)
        st.metric("执行节点数", res["node_count"])
        st.write(f"**代码生成：** {'是' if res.get('source_code') else '否'}")
        st.write(f"**审查通过：** {'是' if res.get('review_passed') else '否'}")
        st.write(f"**代码修复：** {'是' if res.get('fixed_code') else '否'}")

# -------------------------- 重置逻辑 --------------------------
if reset_clicked:
    st.session_state.result = None
    st.rerun()

# -------------------------- 工作流执行逻辑 --------------------------
if run_clicked:
    if not user_requirement.strip():
        st.error("请输入代码需求")
    elif not api_key.strip():
        st.error("请输入大模型API密钥")
    else:
        with st.spinner("工作流正在执行中..."):
            try:
                # 动态更新环境变量，覆盖默认配置
                os.environ["LLM_API_KEY"] = api_key
                os.environ["LLM_BASE_URL"] = base_url
                os.environ["LLM_MODEL"] = model_name

                # 构建并执行工作流
                workflow = build_workflow()
                initial_state = {
                    "requirement": user_requirement.strip(),
                    "logs": ["[系统] 工作流启动"]
                }

                final_state = workflow.invoke(initial_state)

                # 整理结果
                result = {
                    "status": "completed",
                    "source_code": final_state.get("source_code", ""),
                    "review_issues": final_state.get("review_issues", []),
                    "review_passed": final_state.get("review_passed", True),
                    "fixed_code": final_state.get("fixed_code", ""),
                    "logs": final_state.get("logs", []),
                    "node_count": 2 + (0 if final_state.get("review_passed") else 1)
                }

                st.session_state.result = result
                st.rerun()

            except Exception as e:
                st.session_state.result = {
                    "status": "failed",
                    "logs": [f"执行错误：{str(e)}"]
                }
                st.rerun()

# -------------------------- 结果展示区 --------------------------
if st.session_state.result is not None:
    st.divider()
    st.subheader("📑 执行结果详情")

    res = st.session_state.result

    if res["status"] == "failed":
        st.error("工作流执行失败，错误信息：")
        for log in res["logs"]:
            st.text(log)
    else:
        tab1, tab2, tab3, tab4 = st.tabs([
            "💻 生成的初始代码",
            "🔍 审查问题清单",
            "🛠 修复后最终代码",
            "📜 全流程执行日志"
        ])

        with tab1:
            st.code(res["source_code"], language="python", line_numbers=True)

        with tab2:
            issues = res["review_issues"]
            if not issues:
                st.success("🎉 代码完美，未发现任何问题！")
            else:
                st.warning(f"共发现 **{len(issues)}** 个问题：")
                for idx, issue in enumerate(issues, 1):
                    st.write(f"{idx}. {issue}")

        with tab3:
            fixed_code = res.get("fixed_code")
            if fixed_code:
                st.code(fixed_code, language="python", line_numbers=True)
            else:
                st.info("代码无需修复，未执行修复环节")

        with tab4:
            if enable_log:
                for log in res["logs"]:
                    st.text(log)
            else:
                st.info("已关闭详细日志显示")
