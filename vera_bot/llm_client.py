"""Multi-provider LLM router with Groq primary + Gemini (AI Studio & Vertex Express) backup + circuit breaker.

Zero vendor SDKs required. Always runs at temperature=0.0 for determinism.
"""

from __future__ import annotations

import os
import time
from pathlib import Path
from typing import Optional

import httpx


DEFAULT_MODELS = {
    "groq": "openai/gpt-oss-120b",
    "gemini": "gemini-2.5-flash",
    "openai": "gpt-4o-mini",
    "anthropic": "claude-3-5-sonnet-latest",
    "deepseek": "deepseek-chat",
    "openrouter": "google/gemini-2.5-flash",
    "ollama": "llama3",
}


def load_local_dotenv(env_path: str = ".env") -> None:
    """Load key=value pairs from .env into os.environ if not already set."""
    p = Path(env_path)
    if not p.is_file():
        return
    for raw_line in p.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        k = k.strip()
        v = v.strip().strip('"').strip("'")
        if k and v and k not in os.environ:
            os.environ[k] = v


class SingleProvider:
    """Single HTTP LLM backend with its own simple circuit breaker."""

    def __init__(self, provider: str, api_key: str, model: str, timeout: float = 10.0) -> None:
        self.provider = provider
        self.api_key = api_key
        self.model = model
        self.timeout = timeout
        self.ollama_url = os.getenv("OLLAMA_URL", "http://localhost:11434").rstrip("/")
        self._consecutive_failures = 0
        self._circuit_open_until = 0.0

    def is_available(self) -> bool:
        if self.provider != "ollama" and not self.api_key:
            return False
        return time.time() >= self._circuit_open_until

    def _record_success(self) -> None:
        self._consecutive_failures = 0
        self._circuit_open_until = 0.0

    def _record_failure(self) -> None:
        self._consecutive_failures += 1
        if self._consecutive_failures >= 3:
            self._circuit_open_until = time.time() + 60.0

    def _build_request(self, system: str, prompt: str, max_tokens: int) -> tuple[str, dict, dict]:
        if self.provider == "gemini":
            # Auto-detect Vertex AI Express keys (AQ.*) vs Google AI Studio keys (AIza*)
            if self.api_key.startswith("AQ."):
                url = (
                    f"https://aiplatform.googleapis.com/v1/publishers/google/models/"
                    f"{self.model}:generateContent?key={self.api_key}"
                )
            else:
                url = (
                    f"https://generativelanguage.googleapis.com/v1beta/models/"
                    f"{self.model}:generateContent?key={self.api_key}"
                )
            headers = {"Content-Type": "application/json"}
            payload = {
                "systemInstruction": {"parts": [{"text": system}]},
                "contents": [{"role": "user", "parts": [{"text": prompt}]}],
                "generationConfig": {
                    "temperature": 0.0,
                    "maxOutputTokens": max_tokens,
                    "responseMimeType": "application/json",
                },
            }
            return url, headers, payload

        if self.provider == "anthropic":
            url = "https://api.anthropic.com/v1/messages"
            headers = {
                "x-api-key": self.api_key,
                "anthropic-version": "2023-06-01",
                "Content-Type": "application/json",
            }
            payload = {
                "model": self.model,
                "system": system,
                "max_tokens": max_tokens,
                "temperature": 0.0,
                "messages": [{"role": "user", "content": prompt}],
            }
            return url, headers, payload

        if self.provider == "ollama":
            url = f"{self.ollama_url}/api/generate"
            headers = {"Content-Type": "application/json"}
            payload = {
                "model": self.model,
                "prompt": f"{system}\n\n{prompt}",
                "stream": False,
                "format": "json",
                "options": {"temperature": 0.0},
            }
            return url, headers, payload

        base_urls = {
            "openai": "https://api.openai.com/v1/chat/completions",
            "groq": "https://api.groq.com/openai/v1/chat/completions",
            "deepseek": "https://api.deepseek.com/v1/chat/completions",
            "openrouter": "https://openrouter.ai/api/v1/chat/completions",
        }
        url = base_urls.get(self.provider, base_urls["openai"])
        headers = {"Authorization": f"Bearer {self.api_key}", "Content-Type": "application/json", "User-Agent": "vera-bot/2.0"}
        if self.provider == "openrouter":
            headers["HTTP-Referer"] = "https://magicpin.in"
        payload = {
            "model": self.model,
            "temperature": 0.0,
            "max_tokens": max_tokens,
            "response_format": {"type": "json_object"},
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": prompt},
            ],
        }
        return url, headers, payload

    def _extract_text(self, data: dict) -> Optional[str]:
        if self.provider == "gemini":
            cands = data.get("candidates") or []
            if cands:
                parts = cands[0].get("content", {}).get("parts", [])
                if parts:
                    return parts[0].get("text")
            return None
        if self.provider == "anthropic":
            content = data.get("content") or []
            return content[0].get("text") if content else None
        if self.provider == "ollama":
            return data.get("response")
        choices = data.get("choices") or []
        return choices[0].get("message", {}).get("content") if choices else None

    async def complete_async(self, system: str, prompt: str, max_tokens: int) -> Optional[str]:
        if not self.is_available():
            return None
        url, headers, payload = self._build_request(system, prompt, max_tokens)
        try:
            async with httpx.AsyncClient(timeout=self.timeout) as client:
                resp = await client.post(url, headers=headers, json=payload)
                resp.raise_for_status()
                text = self._extract_text(resp.json())
                if text:
                    self._record_success()
                    return text
                self._record_failure()
                return None
        except Exception:
            self._record_failure()
            return None

    def complete_sync(self, system: str, prompt: str, max_tokens: int) -> Optional[str]:
        if not self.is_available():
            return None
        url, headers, payload = self._build_request(system, prompt, max_tokens)
        try:
            with httpx.Client(timeout=self.timeout) as client:
                resp = client.post(url, headers=headers, json=payload)
                resp.raise_for_status()
                text = self._extract_text(resp.json())
                if text:
                    self._record_success()
                    return text
                self._record_failure()
                return None
        except Exception:
            self._record_failure()
            return None


class LLMClient:
    """Failover chain: Groq Llama 3.3 70B (fast primary) -> Gemini (AI Studio or Vertex Express) -> None."""

    def __init__(self) -> None:
        load_local_dotenv()
        timeout = float(os.getenv("LLM_TIMEOUT_SECONDS", "10"))
        self.backends: list[SingleProvider] = []

        explicit_provider = os.getenv("LLM_PROVIDER", "").strip().lower()
        explicit_key = os.getenv("LLM_API_KEY", "").strip()
        explicit_model = os.getenv("LLM_MODEL", "").strip()
        if explicit_provider and explicit_provider != "deterministic" and (explicit_key or explicit_provider == "ollama"):
            self.backends.append(
                SingleProvider(
                    explicit_provider,
                    explicit_key,
                    explicit_model or DEFAULT_MODELS.get(explicit_provider, "llama-3.3-70b-versatile"),
                    timeout=timeout,
                )
            )

        # 1. Groq (ultra-fast primary)
        groq_key = os.getenv("GROQ_API_KEY", "").strip()
        if groq_key and not any(b.provider == "groq" for b in self.backends):
            self.backends.append(
                SingleProvider(
                    "groq",
                    groq_key,
                    os.getenv("GROQ_MODEL", DEFAULT_MODELS["groq"]).strip(),
                    timeout=timeout,
                )
            )

        # 2. Gemini (supports both AIza* AI Studio and AQ.* Vertex Express keys)
        gemini_key = os.getenv("GEMINI_API_KEY", "").strip()
        if gemini_key and not any(b.provider == "gemini" for b in self.backends):
            self.backends.append(
                SingleProvider(
                    "gemini",
                    gemini_key,
                    os.getenv("GEMINI_MODEL", DEFAULT_MODELS["gemini"]).strip(),
                    timeout=timeout,
                )
            )

        for p_name, env_var in [
            ("openai", "OPENAI_API_KEY"),
            ("anthropic", "ANTHROPIC_API_KEY"),
            ("deepseek", "DEEPSEEK_API_KEY"),
            ("openrouter", "OPENROUTER_API_KEY"),
        ]:
            val = os.getenv(env_var, "").strip()
            if val and not any(b.provider == p_name for b in self.backends):
                self.backends.append(SingleProvider(p_name, val, DEFAULT_MODELS[p_name], timeout=timeout))

    @property
    def enabled(self) -> bool:
        return len(self.backends) > 0

    @property
    def model_label(self) -> str:
        if not self.backends:
            return "deterministic-context-engine-v2"
        return " -> ".join(f"{b.provider}:{b.model}" for b in self.backends)

    async def complete_async(self, system: str, prompt: str, max_tokens: int = 650) -> Optional[str]:
        for backend in self.backends:
            res = await backend.complete_async(system, prompt, max_tokens)
            if res:
                return res
        return None

    def complete_sync(self, system: str, prompt: str, max_tokens: int = 650) -> Optional[str]:
        for backend in self.backends:
            res = backend.complete_sync(system, prompt, max_tokens)
            if res:
                return res
        return None


_DEFAULT_CLIENT: Optional[LLMClient] = None


def get_llm_client() -> LLMClient:
    global _DEFAULT_CLIENT
    if _DEFAULT_CLIENT is None:
        _DEFAULT_CLIENT = LLMClient()
    return _DEFAULT_CLIENT
