from __future__ import annotations

"""Model routing and response generation layer."""

from dataclasses import dataclass
from typing import Any

import httpx

from .config import Settings


@dataclass(frozen=True)
class RuntimeModel:
    id: str
    label: str
    provider: str
    model: str
    base_url: str = ""
    api_key: str = ""
    api_key_env: str = ""


class LLMClient:
    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self._models = self._build_models()
        self._default_model_id = self._resolve_default_model_id()

    def _build_models(self) -> dict[str, RuntimeModel]:
        models = [
            RuntimeModel(
                id="deepseek-chat",
                label="DeepSeek Chat (默认)",
                provider="openai",
                model=self.settings.deepseek_model_chat,
                base_url=self.settings.deepseek_base_url,
                api_key=self.settings.deepseek_api_key,
                api_key_env="DEEPSEEK_API_KEY",
            ),
            RuntimeModel(
                id="deepseek-reasoner",
                label="DeepSeek Reasoner",
                provider="openai",
                model=self.settings.deepseek_model_reasoner,
                base_url=self.settings.deepseek_base_url,
                api_key=self.settings.deepseek_api_key,
                api_key_env="DEEPSEEK_API_KEY",
            ),
            RuntimeModel(
                id="openai-default",
                label=f"OpenAI ({self.settings.openai_model})",
                provider="openai",
                model=self.settings.openai_model,
                base_url=self.settings.openai_base_url,
                api_key=self.settings.openai_api_key,
                api_key_env="OPENAI_API_KEY",
            ),
            RuntimeModel(
                id="ollama-default",
                label=f"Ollama ({self.settings.ollama_model})",
                provider="ollama",
                model=self.settings.ollama_model,
                base_url=self.settings.ollama_base_url,
            ),
            RuntimeModel(
                id="retrieval-only",
                label="仅检索摘要模式",
                provider="none",
                model="none",
            ),
        ]

        return {model.id: model for model in models}

    def _resolve_default_model_id(self) -> str:
        preferred = (self.settings.default_model_id or "").strip().lower()
        if preferred in self._models:
            return preferred
        if "deepseek-chat" in self._models:
            return "deepseek-chat"
        return next(iter(self._models.keys()))

    @property
    def default_model_id(self) -> str:
        return self._default_model_id

    @staticmethod
    def _is_model_configured(model: RuntimeModel) -> bool:
        if model.provider == "openai":
            return bool(model.api_key)
        return True

    def list_models(self) -> dict:
        items = []
        for model in self._models.values():
            items.append(
                {
                    "id": model.id,
                    "label": model.label,
                    "provider": model.provider,
                    "model": model.model,
                    "configured": self._is_model_configured(model),
                }
            )

        return {
            "default_model_id": self._default_model_id,
            "items": items,
        }

    def resolve_model(self, model_id: str | None) -> RuntimeModel:
        key = (model_id or "").strip().lower()
        if key and key in self._models:
            return self._models[key]
        return self._models[self._default_model_id]

    def _build_context(self, contexts: list[dict]) -> str:
        """Pack retrieved chunks into a bounded context window."""
        blocks: list[str] = []
        total_chars = 0

        for idx, item in enumerate(contexts, start=1):
            prefix = f"[{idx}] {item['title']} ({item['source_type']}: {item['source']})"
            text = item["content"].strip()
            remaining = self.settings.max_context_chars - total_chars
            if remaining <= 0:
                break
            trimmed = text[:remaining]
            block = f"{prefix}\n{trimmed}"
            blocks.append(block)
            total_chars += len(trimmed)

        return "\n\n".join(blocks)

    @staticmethod
    def _build_messages(question: str, context: str, history: list[dict] | None = None) -> list[dict[str, Any]]:
        """Persona prompt: vivid, assistant-like, and mildly humorous."""
        system_prompt = (
            "你是用户的个人私密助理，名字叫 ACHO。"
            "你有温度、会共情、会轻幽默，但不油腻不夸张。"
            "回答风格要求：先给结论，再给理由；语言自然、拟人化、简洁。"
            "严格规则：只能优先依据给定知识片段，不可臆造事实。"
            "如果证据不足，直接说不知道，并告诉用户还缺什么信息。"
            "当问题涉及敏感信息（密码/密钥/隐私）时，提醒用户注意安全。"
            "答案最后附引用编号，例如：引用: [1][3]。"
        )
        user_prompt = (
            f"问题:\n{question}\n\n"
            f"知识片段:\n{context}\n\n"
            "请用中文回复，适度幽默，不要编造。"
        )

        messages: list[dict[str, Any]] = [{"role": "system", "content": system_prompt}]

        # Carry a short chat history window so follow-up questions have context.
        for turn in (history or [])[-6:]:
            role = str(turn.get("role", "")).strip().lower()
            content = str(turn.get("content", "")).strip()
            if role not in {"user", "assistant"} or not content:
                continue
            messages.append({"role": role, "content": content})

        messages.append({"role": "user", "content": user_prompt})
        return messages

    def _call_openai(self, question: str, contexts: list[dict], model: RuntimeModel, history: list[dict]) -> str:
        if not model.api_key:
            hint = f"模型 {model.label} 未配置 {model.api_key_env}，已切换为检索结果模式。"
            return self._fallback_answer(question, contexts, hint)

        url = f"{model.base_url}/chat/completions"
        messages = self._build_messages(question, self._build_context(contexts), history=history)
        payload = {
            "model": model.model,
            "messages": messages,
            "temperature": 0.55,
        }
        headers = {
            "Authorization": f"Bearer {model.api_key}",
            "Content-Type": "application/json",
        }

        with httpx.Client(timeout=60) as client:
            response = client.post(url, json=payload, headers=headers)
            response.raise_for_status()
            data = response.json()

        return data["choices"][0]["message"]["content"].strip()

    def _call_ollama(self, question: str, contexts: list[dict], model: RuntimeModel, history: list[dict]) -> str:
        url = f"{model.base_url}/api/chat"
        messages = self._build_messages(question, self._build_context(contexts), history=history)
        payload = {
            "model": model.model,
            "messages": messages,
            "stream": False,
            "options": {"temperature": 0.55},
        }

        with httpx.Client(timeout=120) as client:
            response = client.post(url, json=payload)
            response.raise_for_status()
            data = response.json()

        message = data.get("message", {})
        content = str(message.get("content", "")).strip()
        if not content:
            raise RuntimeError("Ollama returned empty content")
        return content

    @staticmethod
    def _fallback_answer(question: str, contexts: list[dict], hint: str = "") -> str:
        if not contexts:
            text = "我翻了下你的知识库，暂时没找到足够证据回答这个问题。"
            if hint:
                text += f"\n提示: {hint}"
            return text

        lines = ["我先把最相关的线索捞出来，供你快速确认："]
        for idx, item in enumerate(contexts, start=1):
            snippet = item["content"].strip().replace("\n", " ")
            if len(snippet) > 220:
                snippet = f"{snippet[:220]}..."
            lines.append(f"[{idx}] {item['title']}: {snippet}")

        lines.append("如果你希望我直接生成更像真人助理的答案，切换到已配置的大模型即可。")
        if hint:
            lines.append(f"提示: {hint}")

        return "\n".join(lines)

    @staticmethod
    def _model_view(model: RuntimeModel) -> dict:
        return {
            "id": model.id,
            "label": model.label,
            "provider": model.provider,
            "model": model.model,
        }

    def answer(
        self,
        question: str,
        contexts: list[dict],
        *,
        model_id: str | None = None,
        history: list[dict] | None = None,
    ) -> dict:
        model = self.resolve_model(model_id)
        history = history or []

        try:
            if model.provider == "openai":
                answer = self._call_openai(question, contexts, model, history)
            elif model.provider == "ollama":
                answer = self._call_ollama(question, contexts, model, history)
            else:
                answer = self._fallback_answer(question, contexts, "当前模型是仅检索摘要模式。")
        except Exception as exc:
            answer = self._fallback_answer(
                question,
                contexts,
                f"模型调用失败: {exc}",
            )

        return {
            "answer": answer,
            "model": self._model_view(model),
        }
