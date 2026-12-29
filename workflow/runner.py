"""Interruptible background workflow runner supporting mid-flight cancellation, rollback, and resume."""

from __future__ import annotations

import threading
import time
from typing import Any, Dict, List, Optional

from langchain_core.language_models import BaseChatModel

from workflow.config import WorkflowConfig
from workflow.graph import build_workflow


class WorkflowTaskRunner:
    """Runs the LangGraph StateGraph in a background thread with cooperative cancellation and state snapshots."""

    def __init__(
        self,
        config: WorkflowConfig,
        initial_state: Dict[str, Any],
        llm_override: Optional[BaseChatModel] = None,
    ) -> None:
        self.config = config
        self.initial_state = dict(initial_state)
        self.llm_override = llm_override
        self.cancel_event = threading.Event()
        self._lock = threading.Lock()
        self._status: str = "running"  # "running" | "completed" | "cancelled" | "error"
        self._state: Dict[str, Any] = dict(initial_state)
        self._completed_nodes: List[str] = []
        self._error_message: str = ""
        self._started_at: float = time.perf_counter()
        self._thread = threading.Thread(target=self._run_worker, daemon=True)

    def start(self) -> "WorkflowTaskRunner":
        self._thread.start()
        return self

    def request_cancel(self) -> None:
        """Signal cooperative cancellation and immediately mark UI status as cancelled."""
        self.cancel_event.set()
        with self._lock:
            if self._status == "running":
                self._status = "cancelled"
                logs = list(self._state.get("logs", []))
                logs.append("[System] 任务已由用户中断，保留当前阶段代码与审查进度。")
                self._state["logs"] = logs

    def join(self, timeout: Optional[float] = None) -> None:
        self._thread.join(timeout=timeout)

    def snapshot(self) -> Dict[str, Any]:
        """Return a thread-safe snapshot of current workflow progress and accumulated state."""
        with self._lock:
            elapsed_ms = int((time.perf_counter() - self._started_at) * 1000)
            return {
                "status": self._status,
                "state": dict(self._state),
                "completed_nodes": list(self._completed_nodes),
                "error_message": self._error_message,
                "elapsed_ms": elapsed_ms,
                "initial_state": dict(self.initial_state),
            }

    def build_resume_state(self, supplement: str, max_iterations: Optional[int] = None) -> Dict[str, Any]:
        """Build a new initial_state resuming from partial code with the user's supplemental instructions."""
        snap = self.snapshot()
        st_data = snap["state"]
        base_req = (st_data.get("requirement") or "").strip()
        sup = supplement.strip()
        merged_req = f"{base_req}\n\n【用户中断后补充要求】\n{sup}".strip() if base_req else sup

        partial_code = (st_data.get("current_code") or "").strip()
        init_code = (st_data.get("initial_code") or partial_code).strip()
        iters = max_iterations if max_iterations is not None else int(st_data.get("max_iterations", self.config.max_iterations))

        if partial_code:
            # Already generated or partially fixed code -> resume directly into Verifier/Tester/Specialists!
            return {
                "mode": "review_only",
                "requirement": merged_req,
                "initial_code": init_code,
                "current_code": partial_code,
                "iteration": 0,
                "max_iterations": iters,
                "iteration_history": [],
                "logs": ["[System] 基于中断前的阶段代码，携带用户补充要求继续闭环审查与修复"],
            }

        return {
            "mode": st_data.get("mode", "generate"),
            "requirement": merged_req,
            "initial_code": "",
            "current_code": "",
            "iteration": 0,
            "max_iterations": iters,
            "iteration_history": [],
            "logs": ["[System] 携带用户补充要求重新启动工作流"],
        }

    def _run_worker(self) -> None:
        try:
            workflow = build_workflow(self.config, llm_override=self.llm_override)
            for step_update in workflow.stream(self.initial_state, stream_mode="updates"):
                if self.cancel_event.is_set():
                    with self._lock:
                        self._status = "cancelled"
                    return

                with self._lock:
                    if self._status == "cancelled":
                        return
                    for node_name, delta in step_update.items():
                        self._completed_nodes.append(node_name)
                        if isinstance(delta, dict):
                            for key, val in delta.items():
                                if key in {"logs", "iteration_history"} and isinstance(val, list):
                                    self._state[key] = list(self._state.get(key, [])) + val
                                else:
                                    self._state[key] = val

            with self._lock:
                if self._status == "running":
                    self._status = "completed"
        except Exception as exc:
            with self._lock:
                if self._status != "cancelled":
                    self._error_message = f"工作流执行失败：{exc}"
                    self._status = "error"


def build_rollback_state_from_iteration(
    result_state: Dict[str, Any],
    iteration_idx: int,
    supplement: str,
    max_iterations: int,
) -> Dict[str, Any]:
    """Create a resume state rolled back to a specific historical iteration's code snapshot."""
    history = result_state.get("iteration_history", [])
    if 0 <= iteration_idx < len(history):
        code_snapshot = history[iteration_idx].get("code", "")
        round_label = f"第 {history[iteration_idx].get('iteration', iteration_idx + 1)} 轮"
    else:
        code_snapshot = result_state.get("initial_code", "")
        round_label = "初始版本"

    base_req = (result_state.get("requirement") or "").strip()
    sup = supplement.strip()
    merged_req = f"{base_req}\n\n【回滚至{round_label}后补充要求】\n{sup}".strip() if sup else base_req

    return {
        "mode": "review_only",
        "requirement": merged_req,
        "initial_code": code_snapshot,
        "current_code": code_snapshot,
        "iteration": 0,
        "max_iterations": max_iterations,
        "iteration_history": [],
        "logs": [f"[System] 已回滚至{round_label}代码并重新启动审查修复闭环"],
    }
