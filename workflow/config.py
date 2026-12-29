"""Configuration management and multi-provider presets for the Multi-Agent Code Review Workflow."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from dotenv import load_dotenv
from langchain_openai import ChatOpenAI

SAFE_HTTP_HEADERS = {"Accept-Encoding": "gzip, deflate"}

PROVIDER_PRESETS: Dict[str, Tuple[str, List[str]]] = {
    "DeepSeek": ("https://api.deepseek.com", ["deepseek-chat", "deepseek-reasoner"]),
    "智谱 GLM": ("https://open.bigmodel.cn/api/paas/v4/", ["glm-4-flash", "glm-4-plus", "glm-4-air"]),
    "通义千问 (DashScope)": ("https://dashscope.aliyuncs.com/compatible-mode/v1", ["qwen-plus", "qwen-max", "qwen-turbo"]),
    "Moonshot (Kimi)": ("https://api.moonshot.cn/v1", ["moonshot-v1-8k", "moonshot-v1-32k"]),
    "硅基流动 (SiliconFlow)": ("https://api.siliconflow.cn/v1", ["deepseek-ai/DeepSeek-V3", "Qwen/Qwen2.5-Coder-32B-Instruct"]),
    "OpenAI": ("https://api.openai.com/v1", ["gpt-4o-mini", "gpt-4o"]),
    "自定义 (OpenAI 兼容)": ("", []),
}


def detect_provider_preset(base_url: str) -> str:
    url = (base_url or "").strip().lower()
    if "deepseek.com" in url:
        return "DeepSeek"
    if "bigmodel.cn" in url:
        return "智谱 GLM"
    if "dashscope.aliyuncs.com" in url:
        return "通义千问 (DashScope)"
    if "moonshot.cn" in url:
        return "Moonshot (Kimi)"
    if "siliconflow.cn" in url:
        return "硅基流动 (SiliconFlow)"
    if "api.openai.com" in url:
        return "OpenAI"
    return "自定义 (OpenAI 兼容)"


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
    """Immutable configuration for LLM providers and closed-loop workflow execution."""

    llm_api_key: str = ""
    llm_base_url: str = "https://api.deepseek.com"
    llm_model: str = "deepseek-chat"
    temperature: float = 0.2
    max_retry: int = 3
    request_timeout: int = 60
    max_iterations: int = 3
    enable_execution_check: bool = True
    enable_tester_agent: bool = True
    execution_timeout: int = 10

    @classmethod
    def from_env(cls, env_path: Optional[Path] = None) -> "WorkflowConfig":
        load_dotenv(dotenv_path=env_path, override=False)
        return cls(
            llm_api_key=os.getenv("LLM_API_KEY", "").strip(),
            llm_base_url=os.getenv("LLM_BASE_URL", "https://api.deepseek.com").strip(),
            llm_model=os.getenv("LLM_MODEL", "deepseek-chat").strip(),
            temperature=_parse_float("LLM_TEMPERATURE", 0.2),
            max_retry=_parse_int("LLM_MAX_RETRY", 3, minimum=0, maximum=10),
            request_timeout=_parse_int("LLM_REQUEST_TIMEOUT", 60, minimum=5, maximum=300),
            max_iterations=_parse_int("MAX_REVIEW_ITERATIONS", 3, minimum=1, maximum=5),
            enable_execution_check=os.getenv("ENABLE_EXECUTION_CHECK", "true").strip().lower() != "false",
            enable_tester_agent=os.getenv("ENABLE_TESTER_AGENT", "true").strip().lower() != "false",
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
    """Create a ChatOpenAI client with safe HTTP headers avoiding brotli/zstd conflicts."""
    return ChatOpenAI(
        api_key=config.llm_api_key,
        base_url=config.llm_base_url,
        model=config.llm_model,
        temperature=config.temperature,
        timeout=config.request_timeout,
        max_retries=config.max_retry,
        default_headers=SAFE_HTTP_HEADERS,
    )


def test_llm_connection(config: WorkflowConfig) -> Tuple[bool, str]:
    """Ping the configured LLM endpoint to verify connectivity and credentials."""
    err = config.validate()
    if err:
        return False, err
    try:
        llm = create_llm(config)
        resp = llm.invoke("请只回复 OK")
        text = resp.content if isinstance(resp.content, str) else str(resp.content)
        return True, f"连接成功！模型 `{config.llm_model}` 响应：{text.strip()[:40]}"
    except Exception as exc:
        return False, f"连接失败：{exc}"
