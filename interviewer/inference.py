"""Typed inference over a trusted llama-server on IPv4 loopback."""
import json
from threading import Lock
from typing import Protocol, TypeVar
from urllib.error import URLError
from urllib.request import HTTPRedirectHandler, ProxyHandler, Request, build_opener

from pydantic import BaseModel, ValidationError

Output = TypeVar("Output", bound=BaseModel)


class InferenceError(RuntimeError):
    pass


class LocalModel(Protocol):
    def generate(self, instruction: str, data: str, output: type[Output]) -> Output: ...


class RejectRedirects(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


class LlamaServer:
    def __init__(self, port: int = 8080, timeout: float = 15, max_tokens: int = 256):
        if not 1 <= port <= 65535 or timeout <= 0 or max_tokens <= 0:
            raise ValueError("Invalid local inference configuration")
        self.url = f"http://127.0.0.1:{port}/v1/chat/completions"
        self.timeout = timeout
        self.max_tokens = max_tokens
        self.http = build_opener(ProxyHandler({}), RejectRedirects())
        self.lock = Lock()

    def generate(self, instruction: str, data: str, output: type[Output]) -> Output:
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
            "max_tokens": self.max_tokens,
            "response_format": {"type": "json_schema", "schema": output.model_json_schema()},
        }
        request = Request(self.url, json.dumps(payload).encode(), {"Content-Type": "application/json"})
        try:
            with self.lock, self.http.open(request, timeout=self.timeout) as response:
                reply = json.loads(response.read(1024 * 1024))
            choice = reply["choices"][0]
            if choice["finish_reason"] != "stop" or choice["message"].get("reasoning_content"):
                raise InferenceError("Local generation did not finish with a clean structured reply")
            return output.model_validate_json(choice["message"]["content"], strict=True)
        except (URLError, OSError, ValueError, TypeError, KeyError, IndexError, ValidationError):
            raise InferenceError("Invalid or unavailable local inference response") from None
