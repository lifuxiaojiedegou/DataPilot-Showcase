"""Shared request and per-call accounting for the live providers."""

import json
from threading import local

from agent_app.budget import UsageSource

from .client import (
    LlmClientError,
    OpenAICompatibleClient,
    contains_secret,
    extract_json_object,
)
from .config import LlmSettings


class _Provider:
    def __init__(self, client: OpenAICompatibleClient, settings: LlmSettings) -> None:
        self.client = client
        self.settings = settings
        self._usage = local()

    def consume_last_usage(self) -> tuple[int | None, int | None, UsageSource]:
        usage = getattr(self._usage, "last", None)
        self._usage.last = None
        if usage is not None and usage.is_observed:
            return usage.prompt_tokens, usage.completion_tokens, "provider"
        return None, None, "estimated"

    def _redact(self, text: str) -> str:
        secret = self.settings.api_key
        return text.replace(secret, "[REDACTED]") if secret else text

    @staticmethod
    def _build_chat_messages(system: str, data: dict) -> list[dict[str, str]]:
        content = json.dumps(data, ensure_ascii=False, separators=(",", ":"))
        return [{"role": "system", "content": system}, {"role": "user", "content": content}]

    @staticmethod
    def _serialize_messages(messages: list[dict[str, str]]) -> str:
        return json.dumps(messages, ensure_ascii=False, separators=(",", ":"))

    def _chat_json_messages(self, messages: list[dict[str, str]], *, model: str) -> dict:
        self._usage.last = None
        response = self.client.chat(
            messages,
            model=model,
            max_tokens=self.settings.max_output_tokens,
            json_mode=True,
        )
        self._usage.last = response.usage
        if contains_secret(response.content, self.settings.api_key):
            raise LlmClientError("LLM response contained credentials")
        payload = extract_json_object(response.content)
        normalized = json.dumps(payload, ensure_ascii=False)
        if contains_secret(normalized, self.settings.api_key):
            raise LlmClientError("LLM response contained credentials")
        return payload

    def _chat_json(self, system: str, data: dict, *, model: str) -> dict:
        return self._chat_json_messages(self._build_chat_messages(system, data), model=model)
