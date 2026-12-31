"""Ollama through its own chat API, set up so a prompt is never cut unnoticed.

Ollama gives cards under 24 GB a 4,096-token window unless told otherwise, and
drops the oldest messages of a longer prompt without saying so. Its
OpenAI-compatible endpoint can neither set the window nor turn that off. The
native ``/api/chat`` takes both: ``num_ctx`` sizes the window, and
``truncate`` and ``shift`` set to false make the server refuse what does not fit.
"""

import json
import os
from typing import Any

import requests
from langchain_ollama import ChatOllama
from pydantic import Field

from .base_client import BaseLLMClient, normalize_content
from .validators import validate_model

DEFAULT_BASE_URL = "http://localhost:11434"
DEFAULT_NUM_CTX = 65_536

# Seconds to connect. Reading has no limit: a model partly in system memory can
# take many minutes over a long prompt before its first token.
_CONNECT_TIMEOUT = 10


class OllamaContextError(RuntimeError):
    """The prompt, or the prompt and the reply, did not fit the context window."""


class OllamaError(RuntimeError):
    """Ollama could not be reached or refused the request."""


def native_url(base_url: str) -> str:
    """The server's root, given that or its OpenAI-compatible ``/v1`` address."""
    return base_url.rstrip("/").removesuffix("/v1").rstrip("/")


def is_cloud_model(model: str) -> bool:
    """Whether Ollama runs the model on its own servers, at the model's full window."""
    return model.endswith((":cloud", "-cloud"))


def _is_overflow(message: str) -> bool:
    text = message.lower()
    return "context" in text and any(word in text for word in ("exceed", "too long", "longer than"))


class GuardedChatOllama(ChatOllama):
    """ChatOllama that asks the server to refuse a prompt it would otherwise cut."""

    server_url: str = Field(default=DEFAULT_BASE_URL)

    def invoke(self, input, config=None, **kwargs):
        return normalize_content(super().invoke(input, config, **kwargs))

    def _too_long(self, detail: str) -> OllamaContextError:
        window = f"the {self.num_ctx:,}-token window" if self.num_ctx else "the model's window"
        return OllamaContextError(
            f"{self.model}: {detail} {window}. Stopped instead of using cut text. "
            "Set TRADINGAGENTS_OLLAMA_NUM_CTX higher and run again; "
            "a run started with --checkpoint resumes where it stopped."
        )

    def _create_chat_stream(self, messages, stop=None, **kwargs):
        params = self._chat_params(messages, stop, **kwargs)
        body = {key: value for key, value in params.items() if value is not None}
        body.update(stream=True, truncate=False, shift=False)
        key = os.environ.get("OLLAMA_API_KEY")
        headers = {"Authorization": f"Bearer {key}"} if key else {}
        try:
            with requests.post(f"{self.server_url}/api/chat", json=body, headers=headers,
                               stream=True, timeout=(_CONNECT_TIMEOUT, None)) as response:
                if not response.ok:
                    raise self._refusal(response.text)
                finished = False
                for line in response.iter_lines():
                    if not line:
                        continue
                    part = json.loads(line)
                    if part.get("error"):
                        raise self._refusal(str(part["error"]))
                    if part.get("done"):
                        finished = True
                        self._check_complete(part)
                    yield part
                if not finished:
                    raise OllamaError(f"Ollama stopped answering partway through a reply from {self.model}.")
        except requests.RequestException as exc:
            raise OllamaError(
                f"No answer from Ollama at {self.server_url} ({type(exc).__name__}). Is it running?"
            ) from exc

    async def _acreate_chat_stream(self, messages, stop=None, **kwargs):
        # The inherited version would send the prompt without the guard.
        raise NotImplementedError("The Ollama client is synchronous.")
        yield  # pragma: no cover - makes this an async generator, as the caller expects

    def _refusal(self, text: str) -> RuntimeError:
        try:
            error = json.loads(text)["error"]
            message = error.get("message", text) if isinstance(error, dict) else str(error)
        except (ValueError, KeyError, TypeError):
            message = text
        if _is_overflow(message):
            return self._too_long("a prompt is longer than")
        return OllamaError(f"Ollama refused the request for {self.model}: {message.strip()}")

    def _check_complete(self, last: dict) -> None:
        """A reply that ends because the window is full is cut too. One that ends
        at the configured output cap is what the person asked for."""
        if last.get("done_reason") != "length":
            return
        if self.num_predict is None or last.get("eval_count", 0) < self.num_predict:
            raise self._too_long("the reply was cut off because prompt and reply together fill")


class OllamaClient(BaseLLMClient):
    """Client for a local or remote Ollama server."""

    provider = "ollama"

    def get_llm(self) -> Any:
        url = native_url(self.base_url or os.environ.get("OLLAMA_BASE_URL") or DEFAULT_BASE_URL)
        llm_kwargs = {"model": self.model, "base_url": url, "server_url": url}
        if not is_cloud_model(self.model):
            llm_kwargs["num_ctx"] = self.kwargs.get("num_ctx") or DEFAULT_NUM_CTX
        for ours, theirs in (("temperature", "temperature"), ("max_tokens", "num_predict"),
                             ("callbacks", "callbacks")):
            if ours in self.kwargs:
                llm_kwargs[theirs] = self.kwargs[ours]
        return GuardedChatOllama(**llm_kwargs)

    def validate_model(self) -> bool:
        return validate_model(self.provider, self.model)
