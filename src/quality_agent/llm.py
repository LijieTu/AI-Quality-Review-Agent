from __future__ import annotations

import json
import os
import tempfile
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from typing import Any, Dict, Optional, Protocol


DEFAULT_LLM_BASE_URL = "https://api.openai.com/v1"
OPENAI_COMPATIBLE_SYSTEM_MESSAGE = (
    "You are the optional llm_judge reviewer inside Quality Agent. "
    "Return only JSON matching the requested schema."
)
OPENAI_COMPATIBLE_REQUEST_VERSION = "openai-compatible-json-v1"


class LLMError(RuntimeError):
    pass


class LLMClient(Protocol):
    def complete_json(self, prompt: str, schema_hint: Dict[str, Any]) -> Dict[str, Any]:
        ...


@dataclass(frozen=True)
class LLMOptions:
    enabled: bool = False
    model: Optional[str] = None
    api_key: Optional[str] = None
    base_url: str = DEFAULT_LLM_BASE_URL
    policy: str = "borderline"
    temperature: float = 0.0
    timeout_seconds: float = 30.0
    max_retries: int = 1
    max_evidence_chars: int = 30000
    max_output_tokens: int = 1200
    cache_enabled: bool = True
    cache_dir: Optional[str] = None

    @classmethod
    def from_env(cls) -> "LLMOptions":
        return cls(
            enabled=_env_flag("QUALITY_AGENT_ENABLE_LLM"),
            model=os.environ.get("QUALITY_AGENT_LLM_MODEL") or None,
            api_key=os.environ.get("QUALITY_AGENT_LLM_API_KEY") or None,
            base_url=os.environ.get("QUALITY_AGENT_LLM_BASE_URL") or DEFAULT_LLM_BASE_URL,
            policy=os.environ.get("QUALITY_AGENT_LLM_POLICY") or "borderline",
            timeout_seconds=_env_float("QUALITY_AGENT_LLM_TIMEOUT_SECONDS", 30.0),
            max_retries=_env_int("QUALITY_AGENT_LLM_MAX_RETRIES", 1),
            max_evidence_chars=_env_int("QUALITY_AGENT_LLM_MAX_EVIDENCE_CHARS", 30000),
            max_output_tokens=_env_int("QUALITY_AGENT_LLM_MAX_OUTPUT_TOKENS", 1200),
            cache_enabled=not _env_flag("QUALITY_AGENT_LLM_DISABLE_CACHE"),
            cache_dir=os.environ.get("QUALITY_AGENT_LLM_CACHE_DIR") or None,
        )

    def resolved_cache_dir(self) -> str:
        if self.cache_dir:
            return self.cache_dir
        return os.path.join(tempfile.gettempdir(), "quality_agent", "llm_cache")


class DisabledLLMClient:
    def complete_json(self, prompt: str, schema_hint: Dict[str, Any]) -> Dict[str, Any]:
        raise LLMError("LLM client is disabled.")


class OpenAICompatibleClient:
    def __init__(self, options: LLMOptions) -> None:
        self.options = options

    def complete_json(self, prompt: str, schema_hint: Dict[str, Any]) -> Dict[str, Any]:
        if not self.options.model:
            raise LLMError("QUALITY_AGENT_LLM_MODEL or --llm-model is required when LLM review is enabled.")
        if not self.options.api_key:
            raise LLMError("QUALITY_AGENT_LLM_API_KEY is required when LLM review is enabled.")

        payload = {
            "model": self.options.model,
            "temperature": self.options.temperature,
            "max_tokens": self.options.max_output_tokens,
            "response_format": {"type": "json_object"},
            "messages": [
                {
                    "role": "system",
                    "content": OPENAI_COMPATIBLE_SYSTEM_MESSAGE,
                },
                {
                    "role": "user",
                    "content": prompt + "\n\nSchema hint:\n" + json.dumps(schema_hint, indent=2, sort_keys=True),
                },
            ],
        }

        url = self.options.base_url.rstrip("/") + "/chat/completions"
        last_error: Optional[Exception] = None
        for attempt in range(self.options.max_retries + 1):
            try:
                response = self._post_json(url, payload)
                content = response["choices"][0]["message"]["content"]
                parsed = json.loads(content)
                if not isinstance(parsed, dict):
                    raise LLMError("LLM response JSON root must be an object.")
                return parsed
            except (KeyError, IndexError, TypeError, json.JSONDecodeError, LLMError, urllib.error.URLError) as exc:
                last_error = exc
                if attempt >= self.options.max_retries:
                    break
                time.sleep(0.5 * (attempt + 1))
        raise LLMError(f"LLM request failed: {last_error}")

    def _post_json(self, url: str, payload: Dict[str, Any]) -> Dict[str, Any]:
        request = urllib.request.Request(
            url,
            data=json.dumps(payload).encode("utf-8"),
            headers={
                "Authorization": f"Bearer {self.options.api_key}",
                "Content-Type": "application/json",
            },
            method="POST",
        )
        with urllib.request.urlopen(request, timeout=self.options.timeout_seconds) as response:
            body = response.read().decode("utf-8", errors="replace")
        parsed = json.loads(body)
        if not isinstance(parsed, dict):
            raise LLMError("Provider response JSON root must be an object.")
        return parsed


def _env_flag(name: str) -> bool:
    value = os.environ.get(name, "")
    return value.strip().lower() in {"1", "true", "yes", "on"}


def _env_int(name: str, default: int) -> int:
    value = os.environ.get(name)
    if not value:
        return default
    try:
        return int(value)
    except ValueError:
        return default


def _env_float(name: str, default: float) -> float:
    value = os.environ.get(name)
    if not value:
        return default
    try:
        return float(value)
    except ValueError:
        return default
