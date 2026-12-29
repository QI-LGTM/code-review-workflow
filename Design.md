# ReviewMatrix AI 技术设计文档

## 1. Fan-Out / Fan-In 多专家并行闭环架构

```mermaid
flowchart LR
    Start["START"] -->|"generate"| Coder["CoderAgent"]
    Start -->|"review_only"| Verifier["CodeVerifier: AST + 沙箱"]
    Coder --> Verifier
    Verifier --> Tester["TesterAgent: 对抗性 pytest"]
    Tester --> Sec["SecurityAuditorAgent"]
    Tester --> Log["LogicEdgeReviewerAgent"]
    Tester --> Sty["StyleMaintainabilityAgent"]
    Sec --> Arb["ReviewArbitrator: 去重 + 0-100 评分"]
    Log --> Arb
    Sty --> Arb
    Arb -->|"未通过且轮次未满"| Fixer["FixerAgent: 综合修复"]
    Fixer -->|"闭环复审"| Verifier
    Arb -->|"通过或达上限"| End["END"]
```

## 2. 核心设计亮点

1. **无写冲突的并行状态设计 (`workflow/state.py`)**：3 位并行专家节点分别写入独立状态键 `security_issues`、`logic_issues`、`style_issues`（日志通过 `operator.add` 归约追加），在 `arbitrator` 节点统一 Fan-In 汇聚，完全符合 LangGraph 并发状态更新规范。
2. **对抗性测试驱动修复 (`agents/tester_agent.py`)**：`TesterAgent` 在隔离 `TemporaryDirectory` 中生成并执行 `pytest`，任何失败断言均作为 Critical 客观证据进入 `ReviewArbitrator` 与 `FixerAgent`。
3. **客观质量评分与强制拦截 (`ReviewArbitrator`)**：按 `100 - 25*Critical - 10*Warning - 2*Info` 计算 0–100 综合分，记录每轮 `iteration_history` 并在前端绘制质量上升曲线；只要语法、沙箱或 `pytest` 失败即强制阻止通过。
4. **多厂商兼容与网络健壮性 (`workflow/config.py`)**：通过 `PROVIDER_PRESETS` 支持主流厂商一键切换，并显式设置 `Accept-Encoding: gzip, deflate` 解决部分环境下 `httpx` 与 `brotli` 解压不兼容问题。
5. **人机协同中断续跑与轮次回滚 (`workflow/runner.py`)**：`WorkflowTaskRunner` 在后台线程中以协作式取消方式执行状态图，用户随时中断后保留阶段代码并通过 `build_resume_state()` 切换至 `review_only` 携带补充意见续跑；`build_rollback_state_from_iteration()` 支持回滚至任意历史迭代轮次重新优化。
