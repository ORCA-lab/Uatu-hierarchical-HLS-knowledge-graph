from __future__ import annotations
from dataclasses import dataclass, field
from typing import List, Optional, Sequence, Any, Dict
import json
import os
import urllib.error
import urllib.request

try:
    import httpx  # type: ignore
except ModuleNotFoundError:  # pragma: no cover - environment fallback
    httpx = None

@dataclass
class OllamaClient:
    host: str = "http://localhost:11434"
    last_usage: Optional[Dict[str, Any]] = None
    last_finish_reason: Optional[str] = None
    last_response_meta: Optional[Dict[str, Any]] = None
    call_history: List[Dict[str, Any]] = field(default_factory=list)

    def _url(self, path: str) -> str:
        return self.host.rstrip("/") + path


    def _post_json(self, path: str, payload: Dict[str, Any], timeout: Optional[float]=None, retry_without_format: bool=False) -> Dict[str, Any]:
        if httpx is not None:
            with httpx.Client(timeout=timeout) as client:
                r = client.post(self._url(path), json=payload)
                if r.status_code >= 400 and retry_without_format and "format" in payload:
                    payload = dict(payload)
                    payload.pop("format", None)
                    r = client.post(self._url(path), json=payload)
                r.raise_for_status()
                return r.json()

        body = json.dumps(payload).encode("utf-8")
        req = urllib.request.Request(
            self._url(path),
            data=body,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as e:
            if retry_without_format and "format" in payload:
                payload = dict(payload)
                payload.pop("format", None)
                return self._post_json(path, payload, timeout=timeout, retry_without_format=False)
            raise

    def embed(self, model: str, inputs: Sequence[str], timeout: Optional[float]=None) -> List[List[float]]:
        payload = {"model": model, "input": list(inputs)}
        data = self._post_json("/api/embed", payload, timeout=timeout)
        return data["embeddings"]

    def chat(self, model: str, messages: List[Dict[str, str]], options: Optional[dict]=None, timeout: Optional[float]=None, format: Optional[Any]=None) -> str:
        payload: Dict[str, Any] = {"model": model, "messages": messages, "stream": False}
        options = dict(options or {})
        if "num_ctx" not in options:
            raw_num_ctx = os.environ.get("OLLAMA_NUM_CTX")
            if raw_num_ctx:
                try:
                    options["num_ctx"] = int(raw_num_ctx)
                except ValueError:
                    pass
        if "num_predict" not in options:
            raw_num_predict = os.environ.get("OLLAMA_NUM_PREDICT")
            if raw_num_predict:
                try:
                    options["num_predict"] = int(raw_num_predict)
                except ValueError:
                    pass
        if options:
            payload["options"] = options
        if format is not None:
            payload["format"] = format
        data = self._post_json("/api/chat", payload, timeout=timeout, retry_without_format=format is not None)
        prompt_tokens = data.get("prompt_eval_count")
        completion_tokens = data.get("eval_count")
        usage: Dict[str, Any] = {}
        if isinstance(prompt_tokens, int):
            usage["prompt_tokens"] = prompt_tokens
        if isinstance(completion_tokens, int):
            usage["completion_tokens"] = completion_tokens
        if isinstance(prompt_tokens, int) and isinstance(completion_tokens, int):
            usage["total_tokens"] = prompt_tokens + completion_tokens
        self.last_usage = usage or None
        done_reason = data.get("done_reason")
        if done_reason is None and data.get("done") is True:
            done_reason = "stop"
        self.last_finish_reason = str(done_reason) if done_reason is not None else None
        self.last_response_meta = {
            "model": data.get("model", model),
            "created_at": data.get("created_at"),
            "finish_reason": self.last_finish_reason,
            "usage": self.last_usage,
            "request": {
                "response_format": "json_schema" if isinstance(format, dict) else format,
                "num_predict": options.get("num_predict"),
                "temperature": options.get("temperature"),
                "seed": options.get("seed"),
                "num_ctx": options.get("num_ctx"),
            },
        }
        self.call_history.append(dict(self.last_response_meta))
        return data["message"]["content"]
