"""Alibaba Cloud Bailian (DashScope) Qwen4-Max Agent Adapter.

Supports:
- `qwen4-max` with `enable_thinking: true` (or `false`)
- Captures both `reasoning_content` (native thinking chain) and `content` (ReAct + JSON action)
- Exponential backoff retry on 429 rate-limits, 5xx gateway errors, and transient disconnects
- Per-call latency and token accounting (`prompt_tokens`, `completion_tokens`, `reasoning_tokens`)
"""

from __future__ import annotations

from dataclasses import dataclass
import logging
import os
import time
from typing import Any

from openai import OpenAI

logger = logging.getLogger(__name__)


@dataclass
class BailianQwenConfig:
    model: str = "qwen4-max"
    base_url: str = "https://dashscope.aliyuncs.com/compatible-mode/v1"
    api_key: str | None = None
    api_key_env: str = "DASHSCOPE_API_KEY"
    temperature: float = 0.7
    max_tokens: int = 4096
    enable_thinking: bool = True
    thinking_budget: int | None = 1024
    request_timeout: float = 180.0
    max_retries: int = 5

    def resolve_api_key(self) -> str:
        key = self.api_key or os.environ.get(self.api_key_env, "")
        if not key:
            raise ValueError(
                f"Bailian API key missing: pass api_key or set {self.api_key_env}"
            )
        return key


class BailianQwenAgent:
    """Thread-safe OpenAI-compatible client for Bailian Qwen models."""

    def __init__(self, config: BailianQwenConfig):
        self.config = config
        self._client = OpenAI(
            api_key=config.resolve_api_key(),
            base_url=config.base_url,
            timeout=config.request_timeout,
            max_retries=0,  # handled explicitly in generate() with backoff
        )

    @staticmethod
    def _is_retryable(exc: Exception) -> bool:
        msg = str(exc).lower()
        retry_markers = (
            "429",
            "rate",
            "throttl",
            "500",
            "502",
            "503",
            "504",
            "timeout",
            "timed out",
            "connection",
            "reset by peer",
            "remotedisconnected",
            "sslerror",
            "expecting value",
            "unexpected end",
        )
        return any(m in msg for m in retry_markers)

    def generate(self, messages: list[dict[str, Any]]) -> dict[str, Any]:
        """Generate one assistant turn and return structured content + reasoning + token usage."""
        extra_body: dict[str, Any] = {
            "enable_thinking": self.config.enable_thinking,
        }
        if "127.0.0.1" in self.config.base_url or "localhost" in self.config.base_url:
            extra_body = {"chat_template_kwargs": {"enable_thinking": self.config.enable_thinking}}
        if self.config.enable_thinking and self.config.thinking_budget is not None:
            extra_body["thinking_budget"] = self.config.thinking_budget

        kwargs: dict[str, Any] = {
            "model": self.config.model,
            "messages": messages,
            "temperature": self.config.temperature,
            "max_tokens": self.config.max_tokens,
            "extra_body": extra_body,
        }

        delay = 2.0
        t0 = time.monotonic()
        last_err = ""

        for attempt in range(self.config.max_retries + 1):
            try:
                resp = self._client.chat.completions.create(**kwargs)
                latency_ms = round((time.monotonic() - t0) * 1000.0, 1)
                if not getattr(resp, "choices", None):
                    last_err = "empty choices in Bailian API response"
                    if attempt < self.config.max_retries:
                        time.sleep(delay)
                        delay = min(delay * 2.0, 60.0)
                        continue
                    return {"error": last_err, "latency_ms": latency_ms}

                msg = resp.choices[0].message
                content = getattr(msg, "content", None) or ""
                reasoning = getattr(msg, "reasoning_content", None) or getattr(msg, "reasoning", None) or ""
                if not reasoning and hasattr(msg, "model_dump"):
                    dumped = msg.model_dump()
                    if isinstance(dumped, dict):
                        reasoning = dumped.get("reasoning_content") or dumped.get("reasoning") or ""

                usage_dict: dict[str, int] = {
                    "prompt_tokens": 0,
                    "completion_tokens": 0,
                    "reasoning_tokens": 0,
                    "total_tokens": 0,
                }
                if resp.usage:
                    usage_dict["prompt_tokens"] = int(resp.usage.prompt_tokens or 0)
                    usage_dict["completion_tokens"] = int(resp.usage.completion_tokens or 0)
                    usage_dict["total_tokens"] = int(resp.usage.total_tokens or 0)
                    details = getattr(resp.usage, "completion_tokens_details", None)
                    if details is not None and getattr(details, "reasoning_tokens", None) is not None:
                        usage_dict["reasoning_tokens"] = int(details.reasoning_tokens)

                return {
                    "content": str(content),
                    "reasoning_content": str(reasoning),
                    "token_usage": usage_dict,
                    "latency_ms": latency_ms,
                    "model": getattr(resp, "model", self.config.model),
                    "error": None,
                }
            except Exception as exc:
                err_str = str(exc)
                # Fallback if thinking_budget param is rejected by a specific model endpoint
                if "thinking_budget" in err_str and "thinking_budget" in kwargs.get("extra_body", {}):
                    kwargs["extra_body"] = {"enable_thinking": self.config.enable_thinking}
                    continue

                last_err = err_str
                if self._is_retryable(exc) and attempt < self.config.max_retries:
                    logger.warning(
                        "[BailianQwenAgent] Transient error (%d/%d), sleeping %.1fs: %s",
                        attempt + 1,
                        self.config.max_retries,
                        delay,
                        err_str[:160],
                    )
                    time.sleep(delay)
                    delay = min(delay * 2.0, 60.0)
                    continue
                break

        return {
            "content": "",
            "reasoning_content": "",
            "token_usage": {},
            "latency_ms": round((time.monotonic() - t0) * 1000.0, 1),
            "error": last_err or "unknown API failure",
        }
