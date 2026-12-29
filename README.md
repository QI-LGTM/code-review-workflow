# ReviewMatrix AI · 多专家并行代码审查与闭环修复工作流 (`code-review-workflow`)

基于 **LangGraph Fan-Out / Fan-In 并行状态图 + LangChain + Pydantic + Streamlit** 构建的多专家协同代码生成、静态与运行验证、对抗性 `pytest` 自动测试与闭环修复系统。

## 核心特性

- **多厂商模型中心**：支持 **DeepSeek、智谱 GLM、通义千问 (DashScope)、Moonshot (Kimi)、硅基流动 (SiliconFlow)、OpenAI** 及自定义 OpenAI 兼容接口一键预设，并提供「测试 API 连通性」功能（内置 `Accept-Encoding: gzip, deflate` 防 `httpx`/`brotli` 解压冲突）。
- **LangGraph Fan-Out / Fan-In 3 专家并行审查**：
  - `SecurityAuditorAgent`：专项审计代码注入、路径穿越与安全隐患；
  - `LogicEdgeReviewerAgent`：专项审计算法逻辑、越界/空值边界与运行/测试失败根因；
  - `StyleMaintainabilityAgent`：专项审计 PEP 8、类型注解与可维护性；
  - `ReviewArbitrator`：汇聚去重、计算 **0–100 综合质量评分**，并用客观语法/运行/测试结果强制兜底裁决。
- **对抗性 `TesterAgent`**：针对当前代码自动生成边界 `pytest` 测试用例并在隔离沙箱运行，用真实失败堆栈倒逼 `FixerAgent` 修复隐藏逻辑 Bug。
- **双模式与现代暗色工作台**：支持「需求生成 + 闭环审查」与「粘贴代码 / 上传 `.py` 文件直接审查修复」，实时流式展示各节点进度，提供 **0–100 评分演进曲线**、**Unified Diff 对比**与 **Markdown 报告导出**。
- **运行中中断补充 & 失败一键重试 & 轮次回滚**：基于后台 `WorkflowTaskRunner` 实现协作式随时中断，保留已生成阶段代码并支持携带用户补充要求续跑；内置历史指令回滚栈、失败一键免复制重试以及任意审查轮次代码回滚。
- **大屏全宽架构拓扑图与全屏代码预览**：将 Fan-Out / Fan-In 架构拓扑图升级至主区域全宽高清展示（高亮已执行节点），并支持代码与 Diff 弹窗全屏放大查看。

## 快速开始

```bash
pip install -r requirements.txt
cp .env.example .env   # 或直接在网页左侧栏选择厂商并填入 API Key
streamlit run app.py
```

运行离线自动化测试：

```bash
pytest -v
```
