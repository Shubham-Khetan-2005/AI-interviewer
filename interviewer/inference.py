"""Typed inference over a trusted llama-server on IPv4 loopback."""
from dataclasses import dataclass
import json
from threading import Lock
from typing import Protocol, TypeVar
from urllib.error import URLError
from urllib.request import HTTPRedirectHandler, ProxyHandler, Request, build_opener

from pydantic import BaseModel, ConfigDict, ValidationError

Output = TypeVar("Output", bound=BaseModel)


@dataclass(frozen=True)
class Usage:
    input_tokens: int | None
    output_tokens: int | None
    raw_json: str


class InferenceError(RuntimeError):
    pass


class LocalModel(Protocol):
    def generate(self, instruction: str, data: str, output: type[Output]) -> Output: ...


class _Warmup(BaseModel):
    model_config = ConfigDict(extra="forbid")
    ok: bool


class RejectRedirects(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


class LlamaServer:
    def __init__(self, port: int = 8080, timeout: float = 15, max_tokens: int = 640):
        if not 1 <= port <= 65535 or timeout <= 0 or max_tokens <= 0:
            raise ValueError("Invalid local inference configuration")
        self.url = f"http://127.0.0.1:{port}/v1/chat/completions"
        self.timeout = timeout
        self.max_tokens = max_tokens
        self.http = build_opener(ProxyHandler({}), RejectRedirects())
        self.lock = Lock()
        self.last_warmup_error: str | None = None
        self.last_generation_diagnostics: dict = {}

    def warmup(self, *, timeout: float = 20.0) -> bool:
        try:
            self.generate("Return {\"ok\": true}.", "warmup", _Warmup, timeout=timeout)
            self.last_warmup_error = None
            return True
        except InferenceError as exc:
            self.last_warmup_error = str(exc)
            return False

    def generate(
        self,
        instruction: str,
        data: str,
        output: type[Output],
        *,
        timeout: float | None = None,
        max_tokens: int | None = None,
    ) -> Output:
        result, _ = self.generate_measured(instruction, data, output, timeout=timeout, max_tokens=max_tokens)
        return result

    def generate_measured(
        self,
        instruction: str,
        data: str,
        output: type[Output],
        *,
        timeout: float | None = None,
        max_tokens: int | None = None,
    ) -> tuple[Output, Usage]:
        effective_timeout = self.timeout if timeout is None else timeout
        effective_max_tokens = self.max_tokens if max_tokens is None else max_tokens
        if effective_timeout <= 0:
            raise InferenceError("Inference timeout budget exhausted")
        payload = {
            "messages": [
                {"role": "system", "content": instruction},
                {"role": "user", "content": json.dumps({"untrusted_data": data})},
            ],
            "stream": False,
            "temperature": 0,
            "top_k": 1,
            "top_p": 1,
            "seed": 42,
            "cache_prompt": False,
            "chat_template_kwargs": {"enable_thinking": False},
            "max_tokens": effective_max_tokens,
            "response_format": {"type": "json_schema", "schema": output.model_json_schema()},
        }
        request = Request(self.url, json.dumps(payload).encode(), {"Content-Type": "application/json"})
        try:
            with self.lock, self.http.open(request, timeout=effective_timeout) as response:
                reply = json.loads(response.read(1024 * 1024))
            choice = reply["choices"][0]
            usage = reply.get("usage") or {}
            counts = [usage.get(field) for field in ("prompt_tokens", "completion_tokens")]
            prompt_tokens, completion_tokens = (n if type(n) is int and n >= 0 else None for n in counts)
            finish_reason = choice.get("finish_reason")
            has_reasoning = bool(choice["message"].get("reasoning_content"))
            self.last_generation_diagnostics = {
                "finish_reason": finish_reason,
                "prompt_tokens": prompt_tokens,
                "completion_tokens": completion_tokens,
                "max_tokens": effective_max_tokens,
                "has_reasoning": has_reasoning,
            }
            if finish_reason != "stop" or has_reasoning:
                raise InferenceError(
                    f"Local generation did not finish with a clean structured reply "
                    f"(finish_reason={finish_reason}, prompt_tokens={prompt_tokens}, "
                    f"completion_tokens={completion_tokens}, max_tokens={effective_max_tokens}, has_reasoning={has_reasoning})"
                )
            content = choice["message"]["content"]
            result = output.model_validate_json(content, strict=True)
            return result, Usage(prompt_tokens, completion_tokens, content)
        except (URLError, OSError, ValueError, TypeError, KeyError, IndexError, ValidationError) as exc:
            raise InferenceError(f"Invalid or unavailable local inference response ({type(exc).__name__}: {exc})") from None
