# 多 Agent 闭环代码审查工作流技术设计文档

## 1. 架构设计

系统采用 **「状态图编排层 + 领域 Agent 层 + 确定性验证层」** 的分层架构，统一将面向对象封装的 `agents/` 领域组件接入 `workflow/` 的 LangGraph `StateGraph` 编排引擎。

```mermaid
flowchart LR
    Start["START (入口路由)"] -->|"generate"| Coder["CoderAgent: 生成初始代码"]
    Start -->|"review_only"| Verifier["CodeVerifier: AST静态检查 + 沙箱试运行"]
    Coder --> Verifier
    Verifier --> Reviewer["ReviewerAgent: 结构化审查"]
    Reviewer --> Decide{"review_passed 或 iteration >= max_iterations?"}
    Decide -->|"fix"| Fixer["FixerAgent: 精准修复代码"]
    Fixer -->|"闭环复审"| Verifier
    Decide -->|"end"| End["END (输出最终代码 / Diff / 报告)"]
```

### 核心设计原则

1. **职责单一与分层解耦**：`agents/` 专注各自领域任务（编码、验证、审查、修复），不直接耦合图编排细节；`workflow/nodes.py` 仅作为轻量适配器完成状态读写与日志记录。
2. **客观证据优先（Ground-Truth Guard）**：不单纯依赖大模型的自由文本主观判断，而是先由 `CodeVerifier` 产出确定性的 AST 静态分析与子进程运行结果；当存在语法错误、运行异常或 Critical 安全缺陷时，`ReviewerAgent` 强制拦截通过。
3. **有限闭环迭代**：`FixerAgent` 修复后必须经过 `CodeVerifier -> ReviewerAgent` 重新检验，同时通过 `max_iterations` 防止模型反复修改陷入死循环。

---

## 2. 核心模块说明

### 2.1 状态与数据模型 (`workflow/state.py`)

- `ReviewIssue`（Pydantic）：统一约束每条审查意见的 `severity`（`Critical` / `Warning` / `Info`）、`category`、`line`、`description`、`suggestion` 与 `source`（`static` / `runtime` / `llm`）。
- `VerificationReport`（Pydantic）：记录 `syntax_ok`、`static_issues`、`executed`、`exec_ok`、`stdout`、`stderr` 与 `elapsed_ms`。
- `CodeReviewState`（TypedDict）：驱动 LangGraph 流转的全局共享状态，其中 `iteration_history` 与 `logs` 采用 `Annotated[List[...], operator.add]` 增量追加，完整保留每一轮审查与修复演进快照。

### 2.2 确定性验证模块 (`agents/verifier.py`)

- **静态 AST 扫描**：检查语法错误、可变默认参数、裸 `except:`、`eval()`/`exec()`/`os.system()` 等安全隐患、过长函数及缺失文档注释。
- **UTF-8 子进程沙箱**：使用 `sys.executable` 在独立临时文件中执行代码，配置 `timeout` 超时终止与输出截断保护。

### 2.3 领域 Agent 与容错解析 (`agents/`)

- `extract_python_code()`：兼容模型输出带 ```` ```python ```` 围栏或纯文本代码的情况，稳定提取纯净源码。
- `extract_json_payload()`：兼容 Markdown JSON 围栏与附带说明文字的容错 JSON 提取，配合降级兜底策略避免解析崩溃。
- `CoderAgent` / `ReviewerAgent` / `FixerAgent` 均继承自 `BaseAgent`，支持依赖注入任意 `BaseChatModel` 实例（便于离线单元测试与多厂商模型切换）。

### 2.4 状态图编排与辅助能力 (`workflow/graph.py`, `workflow/nodes.py`)

- `route_entry`：根据 `mode` 字段决定从 `coder`（生成模式）还是 `verifier`（已有代码直审模式）切入。
- `should_continue_fixing`：根据 `review_passed` 与 `iteration < max_iterations` 控制继续修复或终止流程。
- `compute_unified_diff` 与 `render_markdown_report`：自动生成标准 Unified Diff 与可归档的 Markdown 审查报告。

---

## 3. 测试与质量保障

- `tests/test_verifier_and_parsing.py`：验证代码围栏提取、容错 JSON 解析、AST 语法/安全/规范检测、沙箱运行成功/异常与超时终止。
- `tests/test_workflow.py`：使用 `_SequenceMockLLM` 在离线状态下验证：
  - 确定性运行失败时强制阻止审查通过；
  - `generate` 模式下“第 1 轮失败 → `FixerAgent` 修复 → 第 2 轮复审通过”的完整闭环；
  - `review_only` 模式下的最大迭代次数终止保护；
  - Diff 与 Markdown 报告导出正确性。
