"""Local LLM access.

`LocalLLMInterface` is the seam: every other module talks to this, never to
Ollama directly. Swapping in llama.cpp or a hosted model later means writing
one new subclass and changing one line in `app.py`.
"""

from __future__ import annotations

import logging
from abc import ABC, abstractmethod
from typing import Any, Iterator, Sequence

import ollama

from config import settings

log = logging.getLogger(__name__)

Message = dict[str, str]


class LLMUnavailable(RuntimeError):
    """Ollama is not reachable, or the configured model is not pulled."""


def _chunk_text(chunk: Any) -> str:
    """Pull the text out of one streamed chunk.

    ollama-python >= 0.4 yields pydantic models, older versions yield dicts.
    Handle both so a pip upgrade never breaks the app.
    """
    msg = getattr(chunk, "message", None)
    if msg is None and isinstance(chunk, dict):
        msg = chunk.get("message")
    if msg is None:
        return ""
    content = getattr(msg, "content", None)
    if content is None and isinstance(msg, dict):
        content = msg.get("content")
    return content or ""


class LocalLLMInterface(ABC):
    @abstractmethod
    def stream(self, messages: Sequence[Message], **kw: Any) -> Iterator[str]:
        """Yield the reply token by token."""

    @abstractmethod
    def complete(self, messages: Sequence[Message], **kw: Any) -> str:
        """Return the whole reply at once."""

    @abstractmethod
    def health(self) -> tuple[bool, str]:
        """Return (ok, human-readable status)."""


class OllamaLLM(LocalLLMInterface):
    def __init__(
        self,
        model: str | None = None,
        host: str | None = None,
    ) -> None:
        self.model = model or settings.ollama_model
        self.host = host or settings.ollama_host
        self._client = ollama.Client(host=self.host, timeout=settings.request_timeout)
        self._size: int | None = None

    # -- internals ----------------------------------------------------------

    def size_bytes(self) -> int:
        """On-disk size of this model, or 0 if Ollama will not say.

        Cached per instance: `app.py` builds one `OllamaLLM` per model via a
        Streamlit cache, so this costs one call per model per session.
        """
        if self._size is None:
            self._size = 0
            try:
                for entry in self._client.list().get("models", []):
                    name = entry.get("model") or entry.get("name") or ""
                    if name == self.model:
                        self._size = int(entry.get("size") or 0)
                        break
            except Exception as exc:  # noqa: BLE001 — sizing is an optimisation
                log.warning("Could not read model size: %s", exc)
        return self._size

    def fits_in_vram(self) -> bool:
        """Whether forcing every layer onto the GPU is plausible.

        Unknown size counts as fitting, which keeps the old behaviour for
        anyone whose Ollama does not report sizes.
        """
        size = self.size_bytes()
        if not size:
            return True
        budget = settings.vram_gb * settings.vram_headroom * 1024 ** 3
        return size <= budget

    def _options(self, **kw: Any) -> dict[str, Any]:
        options = {
            "temperature": kw.get("temperature", settings.temperature),
            "repeat_penalty": kw.get("repeat_penalty", settings.repeat_penalty),
            "num_ctx": kw.get("num_ctx", settings.num_ctx),
            "num_predict": kw.get("max_tokens", settings.max_tokens),
        }
        # Only pin every layer to the GPU when the weights can actually live
        # there. Otherwise Ollama's own estimator does a better job of the
        # split than we can, and forcing it just causes paging.
        num_gpu = kw.get("num_gpu", settings.num_gpu if self.fits_in_vram() else None)
        if num_gpu is not None:
            options["num_gpu"] = num_gpu
        return options

    def _call(self, messages: Sequence[Message], stream: bool, **kw: Any) -> Any:
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": list(messages),
            "stream": stream,
            "options": self._options(**kw),
        }
        # format="json" makes Ollama constrain decoding to valid JSON. Vital
        # for quiz/report generation — a small model free-forms its way out of
        # JSON otherwise.
        if kw.get("json"):
            payload["format"] = "json"
        # Hybrid reasoning tags (qwen3:8b, not qwen3:*-instruct) burn hundreds
        # of hidden tokens before the first visible one. Older Ollama builds
        # reject the key, so a failure here falls back to a plain call.
        if settings.disable_thinking:
            payload["think"] = False

        try:
            return self._client.chat(**payload)
        except TypeError:
            payload.pop("think", None)
            return self._client.chat(**payload)
        except Exception as exc:  # noqa: BLE001
            # Forcing every layer onto the GPU is a big win when it fits and a
            # hard failure when it doesn't. Let Ollama decide the split instead
            # of leaving the user with a dead app.
            if self._looks_like_oom(exc) and payload["options"].get("num_gpu"):
                log.warning("num_gpu=%s did not fit; retrying with Ollama's own "
                            "layer split", payload["options"]["num_gpu"])
                payload["options"].pop("num_gpu")
                try:
                    return self._client.chat(**payload)
                except Exception as retry_exc:  # noqa: BLE001
                    exc = retry_exc
            log.exception("Ollama call failed")
            raise LLMUnavailable(self._diagnose(exc)) from exc

    @staticmethod
    def _looks_like_oom(exc: Exception) -> bool:
        text = str(exc).lower()
        return any(
            marker in text
            for marker in ("memory", "vram", "cuda", "alloc", "out of")
        )

    def _diagnose(self, exc: Exception) -> str:
        text = str(exc).lower()
        if "connect" in text or "refused" in text or "max retries" in text:
            return (
                "Ollama chal nahi raha. Terminal me `ollama serve` chalao "
                "(ya Ollama app open karo) aur dobara try karo."
            )
        if "not found" in text or "no such model" in text:
            return (
                f"Model '{self.model}' nahi mila. Chalao: "
                f"`ollama pull {self.model}`"
            )
        if "timeout" in text or "timed out" in text:
            return (
                f"Model ne {settings.request_timeout}s me jawab nahi diya. "
                "Sawal chhota karo, ya config.py me request_timeout badhao."
            )
        return f"LLM error: {exc}"

    # -- public API ---------------------------------------------------------

    def stream(self, messages: Sequence[Message], **kw: Any) -> Iterator[str]:
        for chunk in self._call(messages, stream=True, **kw):
            text = _chunk_text(chunk)
            if text:
                yield text

    def complete(self, messages: Sequence[Message], **kw: Any) -> str:
        response = self._call(messages, stream=False, **kw)
        return _chunk_text(response).strip()

    def list_models(self) -> list[str]:
        """Names of every model pulled locally. Empty list if Ollama is down."""
        try:
            listing = self._client.list()
        except Exception:  # noqa: BLE001 - health() reports the reason
            return []

        models = getattr(listing, "models", None)
        if models is None and isinstance(listing, dict):
            models = listing.get("models", [])
        names = []
        for m in models or []:
            name = getattr(m, "model", None) or getattr(m, "name", None)
            if name is None and isinstance(m, dict):
                name = m.get("model") or m.get("name")
            if name:
                names.append(name)
        return sorted(names)

    def health(self) -> tuple[bool, str]:
        try:
            self._client.list()
        except Exception as exc:  # noqa: BLE001
            return False, self._diagnose(exc)

        names = self.list_models()
        if self.model not in names:
            return False, (
                f"Model '{self.model}' pulled nahi hai. "
                f"Chalao: `ollama pull {self.model}`"
            )
        return True, f"Ready — {self.model}"
