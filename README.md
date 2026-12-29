# 多 Agent 闭环代码审查与修复工作流 (`code-review-workflow`)

基于 **LangGraph + LangChain + Pydantic + Streamlit** 构建的多 Agent 自动化代码生成、静态与运行验证、结构化审查与闭环修复系统。

## 核心特性

- **双工作模式**：
  - **需求生成 + 审查修复闭环**：输入自然语言需求，由 `CoderAgent` 生成初始代码后自动进入验证与多轮审查修复闭环。
  - **已有代码直接审查修复**：直接粘贴待审查的 Python 代码（内置常见缺陷案例），跳过编码节点直接进入分析与自动修复。
- **确定性验证 + LLM 语义审查双引擎**：
  - `CodeVerifier` 基于 Python `ast` 执行语法、安全（`eval`/`exec`/`os.system`）、常见陷阱（可变默认参数、裸 `except:`）静态检查，并在独立 UTF-8 子进程中试运行验证。
  - `ReviewerAgent` 结合客观验证报告输出结构化 JSON 审查结论（按 `Critical` / `Warning` / `Info` 分级与行号定位），且确定性语法/运行/安全阻塞错误不可被模型误判放行。
- **真正的多轮闭环迭代**：`FixerAgent` 修复代码后自动回流至 `CodeVerifier -> ReviewerAgent` 复审，直至审查通过或达到可配置的 `max_iterations` 上限。
- **实时流式可视化工作台**：基于 `workflow.stream(..., stream_mode="updates")` 实时追踪各节点执行进度，提供 **Unified Diff 对比视图**、**分级审查看板**、**多轮演进历史**与 **Markdown 审查报告导出**。

## 项目结构

```text
code-review-workflow/
├── app.py                             # Streamlit 可视化工作台入口
├── agents/
│   ├── __init__.py
│   ├── base_agent.py                  # BaseAgent 基类与代码/JSON 安全提取器
│   ├── coder_agent.py                 # 编码 Agent（需求 -> Python 代码）
│   ├── verifier.py                    # AST 静态规则检查 + UTF-8 子进程沙箱验证
│   ├── reviewer_agent.py              # 结构化审查 Agent（融合客观验证报告）
│   └── fixer_agent.py                 # 修复 Agent（按结构化问题与报错修复）
├── workflow/
│   ├── __init__.py
│   ├── config.py                      # WorkflowConfig 配置加载与校验
│   ├── state.py                       # Pydantic 模型与 LangGraph 全局状态定义
│   ├── nodes.py                       # 节点适配器、条件路由、Diff 与报告生成
│   └── graph.py                       # LangGraph StateGraph 闭环编排图
├── tests/
│   ├── test_verifier_and_parsing.py   # 解析器、AST 静态分析与沙箱执行单元测试
│   └── test_workflow.py               # 多轮闭环路由与 Mock LLM 端到端测试
├── .env.example                       # 脱敏环境变量模板
├── requirements.txt                   # 依赖清单
├── Design.md                          # 系统技术设计文档
└── README.md                          # 项目说明文档
```

## 快速开始

### 1. 安装依赖

```bash
pip install -r requirements.txt
```

### 2. 配置环境变量

```bash
cp .env.example .env
```

编辑 `.env` 填入兼容 OpenAI 协议的 API Key、Base URL 与模型名称（或启动后在网页左侧边栏填写）。

### 3. 启动 Web 工作台

```bash
streamlit run app.py
```

### 4. 运行自动化测试

```bash
pytest -v
```
