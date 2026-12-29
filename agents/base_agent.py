"""Abstract base agent and shared parsing utilities for LLM-backed domain agents."""

from __future__ import annotations

import json
import re
from abc import ABC, abstractmethod
from typing import Any, Optional

from langchain_core.language_models import BaseChatModel

_FENCED_CODE_RE = re.compile(r"```(?:python|py)?\s*\n(.*?)```", re.DOTALL | re.IGNORECASE)
_FENCED_JSON_RE = re.compile(r"```(?:json)?\s*\n(.*?)```", re.DOTALL | re.IGNORECASE)


def extract_python_code(raw_text: str) -> str:
    """Extract clean Python source code from an LLM response, stripping Markdown fences."""
    text = (raw_text or "").strip()
    if not text:
        return ""

    matches = _FENCED_CODE_RE.findall(text)
    if matches:
        # Prefer the longest fenced block when an LLM includes explanatory snippets.
        return max(matches, key=len).strip()

    # Fallback: strip bare leading/trailing triple backticks if present.
    if text.startswith("```"):
        lines = text.splitlines()
        if len(lines) >= 2 and lines[-1].strip().startswith("```"):
            return "\n".join(lines[1:-1]).strip()

    return text


def extract_json_payload(raw_text: str) -> Optional[Any]:
    """Parse JSON from raw LLM output, tolerating Markdown code fences and surrounding prose."""
    text = (raw_text or "").strip()
    if not text:
        return None

    candidates = []
    fenced = _FENCED_JSON_RE.findall(text)
    if fenced:
        candidates.extend(fenced)
    candidates.append(text)

    # Also attempt slicing between the outermost { ... }
    first_brace = text.find("{")
    last_brace = text.rfind("}")
    if first_brace != -1 and last_brace > first_brace:
        candidates.append(text[first_brace : last_brace + 1])

    for candidate in candidates:
        try:
            return json.loads(candidate.strip())
        except json.JSONDecodeError:
            continue
    return None


class BaseAgent(ABC):
    """Base class for all LLM-powered domain agents in the review workflow."""

    def __init__(self, name: str, llm: BaseChatModel) -> None:
        self.name = name
        self.llm = llm

    def _invoke_text(self, prompt: str) -> str:
        """Invoke the bound LLM and normalize its text content."""
        response = self.llm.invoke(prompt)
        content = getattr(response, "content", response)
        return content if isinstance(content, str) else str(content)

    @abstractmethod
    def run(self, *args: Any, **kwargs: Any) -> Any:
        """Execute this agent's core domain responsibility."""
