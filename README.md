```
# 多Agent代码审查工作流 MVP

## 项目概述
本项目是 SE2026 课程 Homework2 实践作业，实现了一个基于多Agent协作的自动化代码审查工作流。通过Workflow编排引擎，驱动编码、审查、修复三个Agent顺序协作，支持条件分支、循环执行、错误重试等高级流程控制，并提供可视化Web交互界面。

## 核心功能
- ✅ 3个Agent端到端协作完成完整代码审查流程
- ✅ Agent间通过上下文实现消息传递与状态共享
- ✅ 支持顺序执行、条件分支、循环执行等流程控制
- ✅ 内置错误重试机制与全流程执行日志
- ✅ Streamlit可视化Web界面，支持动态编排工作流
- ✅ 插件化架构，新增Agent无需修改核心引擎

## 技术栈
- Python 3.9+
- Streamlit（Web可视化界面）
- 仅使用Python标准库实现核心引擎，无重型依赖

## 目录结构
```

code-review-workflow/ ├── agents/                 # 业务 Agent 实现 │   ├── base_agent.py       # Agent 抽象基类 │   ├── coder_agent.py      # 编码 Agent │   ├── reviewer_agent.py   # 审查 Agent │   └── fixer_agent.py      # 修复 Agent ├── workflow/               # 工作流核心引擎 │   ├── context.py          # 全局上下文与状态管理 │   └── workflow.py         # 工作流编排器 ├── app.py                  # Web 界面入口 ├── requirements.txt        # 依赖清单 ├── README.md               # 项目说明 └── Design.md               # 详细设计文档

```
## 快速开始
### 环境准备
​```bash
pip install -r requirements.txt
```

```
streamlit run app.py
```

## 提交物清单

1. 源代码：完整项目工程文件
2. 文档：README.md + Design.md
3. 演示：本地启动后可通过 Web 界面演示全流程