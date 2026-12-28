"""LLM abstraction. Gemini is the single supported provider.

The manager keeps chain.py behind a stable generate/stream interface and
provides the MockProvider path for CI/offline work — which is refused in
production (see `_init_providers`) so a missing key fails loud instead of
silently serving mock text behind a green /health.
"""

import logging
from collections import Counter
from dataclasses import dataclass

from app.config import get_settings
from app.tracing import joined_text, llm_inputs, record_usage, tag_run, traceable

log = logging.getLogger(__name__)

# Answers completed per provider: shows how often the fallback was needed.
providers_used: Counter[str] = Counter()


@dataclass
class LLMResponse:
    """Normalised response, so vendor payload shapes never leak inward."""

    text: str
    provider: str
    model: str


# ─── Gemini Provider ──────────────────────────────────────────
class GeminiProvider:
    name = "gemini"

    def __init__(self, api_key: str | None = None):
        # Imported lazily so the SDK is only loaded when actually used.
        from google import genai
        from google.genai import types

        settings = get_settings()
        # BYOK: api_key (when given) is scoped to this one throwaway client —
        # never written back to settings or any shared state.
        # The timeout bounds a hung call, so the fallback can still take over.
        self.client = genai.Client(
            api_key=api_key or settings.google_api_key,
            http_options=types.HttpOptions(timeout=settings.llm_timeout_seconds * 1000),
        )
        self.model = settings.gemini_model

    def _config(self, system: str, max_tokens: int):
        from google.genai import types

        # Hidden "thinking" tokens count against max_output_tokens. On
        # gemini-3.6-flash they used 983 of 1,024, cutting answers off
        # mid-sentence. Answering from supplied context does not need them.
        # Pro models are left alone: they reject these values.
        thinking = None
        if "flash" in self.model:
            if self.model.startswith("gemini-2.5"):
                thinking = types.ThinkingConfig(thinking_budget=0)
            elif self.model.startswith("gemini-3"):
                thinking = types.ThinkingConfig(thinking_level="minimal")
        return types.GenerateContentConfig(
            system_instruction=system,
            max_output_tokens=max_tokens,
            thinking_config=thinking,
        )

    def generate(self, system: str, user_message: str, max_tokens: int = 1024) -> LLMResponse:
        resp = self.client.models.generate_content(
            model=self.model,
            contents=user_message,
            config=self._config(system, max_tokens),
        )
        return LLMResponse(
            text=(resp.text or "").strip(),
            provider=self.name,
            model=self.model,
        )

    async def stream(self, system: str, user_message: str, max_tokens: int = 1024):
        # google-genai's sync stream is a blocking generator; the async client
        # yields without occupying the event loop between chunks.
        stream = await self.client.aio.models.generate_content_stream(
            model=self.model,
            contents=user_message,
            config=self._config(system, max_tokens),
        )
        usage = None
        async for chunk in stream:
            usage = getattr(chunk, "usage_metadata", None) or usage
            if chunk.text:
                yield chunk.text
        if usage:
            record_usage(usage.prompt_token_count, usage.candidates_token_count)


# ─── OpenRouter Provider ──────────────────────────────────────
class OpenRouterProvider:
    name = "openrouter"

    def __init__(self, api_key: str | None = None):
        import openai
        settings = get_settings()
        options = {
            "api_key": api_key or settings.openrouter_api_key,
            "base_url": "https://openrouter.ai/api/v1",
            "timeout": settings.llm_timeout_seconds,
            "max_retries": 1,
        }
        self.client = openai.OpenAI(**options)
        self.async_client = openai.AsyncOpenAI(**options)
        self.model = settings.openrouter_model

    def generate(self, system: str, user_message: str, max_tokens: int = 1024) -> LLMResponse:
        resp = self.client.chat.completions.create(
            model=self.model,
            messages=[
                {"role": "system", "content": system},
                {"role": "user", "content": user_message},
            ],
            max_tokens=max_tokens,
        )
        return LLMResponse(
            text=resp.choices[0].message.content or "",
            provider=self.name,
            model=self.model,
        )

    async def stream(self, system: str, user_message: str, max_tokens: int = 1024):
        stream = await self.async_client.chat.completions.create(
            model=self.model,
            messages=[
                {"role": "system", "content": system},
                {"role": "user", "content": user_message},
            ],
            max_tokens=max_tokens,
            stream=True,
            stream_options={"include_usage": True},  # token counts for traces
        )
        async for chunk in stream:
            if usage := getattr(chunk, "usage", None):
                record_usage(usage.prompt_tokens, usage.completion_tokens)
            if chunk.choices and chunk.choices[0].delta.content:
                yield chunk.choices[0].delta.content


# ─── Mock Provider (no API key — CI / offline only) ───────────
class MockProvider:
    name = "mock"

    def __init__(self):
        self.model = "mock-model"

    def generate(self, system: str, user_message: str, max_tokens: int = 1024) -> LLMResponse:
        return LLMResponse(
            text="Mock response (testing mode)",
            provider=self.name,
            model=self.model,
        )

    async def stream(self, system: str, user_message: str, max_tokens: int = 1024):
        yield "Mock response (testing mode)"


# ─── Traced calls: one LLM run per provider tried ─────────────
# `provider` holds the API client, so `llm_inputs` never records it.
@traceable(
    name="llm_generate",
    run_type="llm",
    process_inputs=llm_inputs,
    process_outputs=lambda r: {"role": "assistant", "content": r.text},
)
def _generate(provider, system: str, user_message: str, max_tokens: int) -> LLMResponse:
    tag_run(ls_provider=provider.name, ls_model_name=provider.model)
    return provider.generate(system, user_message, max_tokens)


@traceable(name="llm_stream", run_type="llm", process_inputs=llm_inputs, reduce_fn=joined_text)
async def _stream(provider, system: str, user_message: str, max_tokens: int):
    tag_run(ls_provider=provider.name, ls_model_name=provider.model)
    async for token in provider.stream(system, user_message, max_tokens):
        yield token


# ─── Manager ─────────────────────────────────────────────────
class LLMManager:
    """Holds the provider chain and applies fallback semantics."""

    def __init__(self):
        self.providers = []
        self._init_providers()
        log.info("LLM providers initialised: %s", " → ".join(p.name for p in self.providers))

    def _init_providers(self):
        settings = get_settings()
        if settings.google_api_key:
            try:
                self.providers.append(GeminiProvider())
                log.info("Gemini provider ready (%s)", settings.gemini_model)
            except Exception as e:
                log.warning("Gemini provider failed to init: %s", e)

        if settings.openrouter_api_key:
            try:
                self.providers.append(OpenRouterProvider())
                log.info("OpenRouter provider ready (%s)", settings.openrouter_model)
            except Exception as e:
                log.warning("OpenRouter provider failed to init: %s", e)

        if self.providers:
            if settings.is_production and len(self.providers) == 1:
                log.warning(
                    "Production has a single LLM provider (%s). Set OPENROUTER_API_KEY "
                    "so a Gemini outage or quota error falls back instead of failing.",
                    self.providers[0].name,
                )
            return

        # Fail closed: a typo'd GOOGLE_API_KEY in production must not degrade
        # into serving mock text with a 200 and a green /health.
        if settings.is_production:
            raise RuntimeError(
                "No LLM provider available: GOOGLE_API_KEY is unset or the Gemini "
                "client failed to initialise, and APP_ENV=production forbids the "
                "mock provider. Refusing to start."
            )
        log.warning("No GOOGLE_API_KEY set — using MockProvider for offline/CI testing.")
        self.providers.append(MockProvider())

    @property
    def active_provider(self) -> str:
        return self.providers[0].name if self.providers else "none"

    def provider_names(self) -> list[str]:
        return [p.name for p in self.providers]

    def _byok_provider(self, api_key: str) -> GeminiProvider:
        """One-off Gemini provider bound to the caller's own key. A separate
        method so tests can monkeypatch just this construction step."""
        return GeminiProvider(api_key=api_key)

    def generate(
        self, system: str, user_message: str, max_tokens: int = 1024, api_key: str | None = None
    ) -> LLMResponse:
        """`api_key` (BYOK): if given, use only a per-request Gemini client
        built from that key — no fallback chain."""
        if api_key:
            provider = self._byok_provider(api_key)
            result = _generate(provider, system, user_message, max_tokens)
            providers_used[provider.name] += 1
            log.info("LLM response from %s (BYOK)", provider.name)
            return result

        errors = []
        for provider in self.providers:
            try:
                result = _generate(provider, system, user_message, max_tokens)
                providers_used[provider.name] += 1
                log.info("LLM response from %s (%s)", provider.name, result.model)
                return result
            except Exception as e:
                log.warning("Provider %s failed: %s — trying next", provider.name, e)
                errors.append((provider.name, str(e)))

        raise RuntimeError(
            "All LLM providers failed. Errors: "
            + "; ".join(f"{name}: {err}" for name, err in errors)
        )

    async def stream(
        self, system: str, user_message: str, max_tokens: int = 1024, api_key: str | None = None
    ):
        """Async streaming with fallback — but only *before* the first token.
        The `yielded` guard stops a mid-stream failure from restarting on
        another provider and duplicating already-sent output.

        `api_key` (BYOK): if given, stream only from a per-request Gemini
        client built from that key — no fallback chain.
        """
        if api_key:
            provider = self._byok_provider(api_key)
            async for token in _stream(provider, system, user_message, max_tokens):
                yield token
            providers_used[provider.name] += 1
            return

        errors = []
        yielded = False
        for provider in self.providers:
            try:
                async for token in _stream(provider, system, user_message, max_tokens):
                    yielded = True
                    yield token
                providers_used[provider.name] += 1
                return  # success
            except Exception as e:
                log.warning("Provider %s stream failed: %s", provider.name, e)
                errors.append((provider.name, str(e)))
                if yielded:
                    raise RuntimeError(
                        f"Stream interrupted after partial output ({provider.name}: {e})"
                    ) from e

        raise RuntimeError(
            "All LLM providers failed. Errors: "
            + "; ".join(f"{name}: {err}" for name, err in errors)
        )


# ── Singleton ─────────────────────────────────────────────────
llm_manager = LLMManager()
