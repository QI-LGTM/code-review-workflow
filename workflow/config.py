"""Configuration management for the Multi-Agent Code Review Workflow."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

from dotenv import load_dotenv
from langchain_openai import ChatOpenAI


def _parse_int(name: str, default: int, minimum: int = 1, maximum: int = 100) -> int:
    raw = os.getenv(name, "").strip()
    if not raw:
        return default
    try:
        return min(maximum, max(minimum, int(raw)))
    except ValueError:
        return default


def _parse_float(name: str, default: float, minimum: float = 0.0, maximum: float = 2.0) -> float:
    raw = os.getenv(name, "").strip()
    if not raw:
        return default
    try:
        return min(maximum, max(minimum, float(raw)))
    except ValueError:
        return default


@dataclass(frozen=True)
class WorkflowConfig:
    """Immutable configuration for LLM and workflow execution."""

    llm_api_key: str = ""
    llm_base_url: str = "https://open.bigmodel.cn/api/paas/v4/"
    llm_model: str = "glm-4-flash"
    temperature: float = 0.2
    max_retry: int = 3
    request_timeout: int = 60
    max_iterations: int = 3
    enable_execution_check: bool = True
    execution_timeout: int = 10

    @classmethod
    def from_env(cls, env_path: Optional[Path] = None) -> "WorkflowConfig":
        load_dotenv(dotenv_path=env_path, override=False)
        return cls(
            llm_api_key=os.getenv("LLM_API_KEY", "").strip(),
            llm_base_url=os.getenv("LLM_BASE_URL", "https://open.bigmodel.cn/api/paas/v4/").strip(),
            llm_model=os.getenv("LLM_MODEL", "glm-4-flash").strip(),
            temperature=_parse_float("LLM_TEMPERATURE", 0.2),
            max_retry=_parse_int("LLM_MAX_RETRY", 3, minimum=0, maximum=10),
            request_timeout=_parse_int("LLM_REQUEST_TIMEOUT", 60, minimum=5, maximum=300),
            max_iterations=_parse_int("MAX_REVIEW_ITERATIONS", 3, minimum=1, maximum=5),
            enable_execution_check=os.getenv("ENABLE_EXECUTION_CHECK", "true").strip().lower() != "false",
            execution_timeout=_parse_int("EXECUTION_TIMEOUT", 10, minimum=1, maximum=60),
        )

    def validate(self) -> Optional[str]:
        if not self.llm_api_key or self.llm_api_key == "your_api_key_here":
            return "未配置有效的 LLM_API_KEY，请在左侧栏输入 API 密钥或在 .env 中配置。"
        if not self.llm_base_url:
            return "未配置 LLM_BASE_URL。"
        if not self.llm_model:
            return "未配置 LLM_MODEL。"
        return None


def create_llm(config: WorkflowConfig) -> ChatOpenAI:
    """Create a ChatOpenAI client from WorkflowConfig."""
    return ChatOpenAI(
        api_key=config.llm_api_key,
        base_url=config.llm_base_url,
        model=config.llm_model,
        temperature=config.temperature,
        timeout=config.request_timeout,
        max_retries=config.max_retry,
    )
