from __future__ import annotations

from dataclasses import dataclass, field
import json
import os
from typing import Any, Dict, List, Optional, Sequence
import urllib.error
import urllib.request

try:
    import httpx  # type: ignore
except ModuleNotFoundError:  # pragma: no cover - environment fallback
    httpx = None

from .ollama_client import OllamaClient


def _schema_name(model: str) -> str:
    name = "".join(ch if ch.isalnum() else "_" for ch in str(model or "hls_rag_output").lower())
    return (name.strip("_") or "hls_rag_output")[:64]


def _openai_response_format(fmt: Optional[Any], model: str) -> Optional[Dict[str, Any]]:
    if fmt is None:
        return None
    if fmt == "json":
        return {"type": "json_object"}
    if isinstance(fmt, dict):
        schema_title = str(fmt.get("title") or "")
        strict_schema = schema_title in {
            "hls_rag_portfolio_variants_v1",
            "hls_rag_config_vectors_v1",
            "hls_rag_monotonic_config_vectors_v2",
        } or (
            schema_title.startswith("hls_rag_single_")
            and schema_title.endswith("_config_v1")
        )
        return {
            "type": "json_schema",
            "json_schema": {
                "name": _schema_name(model),
                "schema": fmt,
                "strict": strict_schema,
            },
        }
    return None


def _supports_custom_temperature(model: str) -> bool:
    name = str(model or "").lower()
    # Some newest Chat Completions models only accept the API default
    # temperature. Omitting the field preserves the same request semantics.
    return not name.startswith("gpt-5.5")


@dataclass
class OpenAIClient:
    api_key: Optional[str] = None
    base_url: str = "https://api.openai.com/v1"
    organization: Optional[str] = None
    project: Optional[str] = None
    reasoning_effort: Optional[str] = None
    last_usage: Optional[Dict[str, Any]] = None
    last_finish_reason: Optional[str] = None
    last_response_meta: Optional[Dict[str, Any]] = None
    call_history: List[Dict[str, Any]] = field(default_factory=list)

    def __post_init__(self) -> None:
        if self.api_key is None:
            self.api_key = os.environ.get("OPENAI_API_KEY")
        if not self.api_key:
            raise RuntimeError("OPENAI_API_KEY is required when --llm_provider=openai")

    def _url(self, path: str) -> str:
        return self.base_url.rstrip("/") + path

    def _headers(self) -> Dict[str, str]:
        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {self.api_key}",
        }
        org = self.organization or os.environ.get("OPENAI_ORG_ID")
        project = self.project or os.environ.get("OPENAI_PROJECT")
        if org:
            headers["OpenAI-Organization"] = org
        if project:
            headers["OpenAI-Project"] = project
        return headers

    def _post_json(self, path: str, payload: Dict[str, Any], timeout: Optional[float] = None) -> Dict[str, Any]:
        if httpx is not None:
            with httpx.Client(timeout=timeout) as client:
                r = client.post(self._url(path), json=payload, headers=self._headers())
                r.raise_for_status()
                return r.json()

        body = json.dumps(payload).encode("utf-8")
        req = urllib.request.Request(
            self._url(path),
            data=body,
            headers=self._headers(),
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as e:
            detail = e.read().decode("utf-8", errors="ignore")
            raise RuntimeError(f"OpenAI API error {e.code}: {detail}") from e

    def embed(self, model: str, inputs: Sequence[str], timeout: Optional[float] = None) -> List[List[float]]:
        payload = {"model": model, "input": list(inputs)}
        data = self._post_json("/embeddings", payload, timeout=timeout)
        rows = data.get("data") or []
        rows = sorted(rows, key=lambda r: int(r.get("index", 0)))
        return [list(r["embedding"]) for r in rows]

    def chat(
        self,
        model: str,
        messages: List[Dict[str, str]],
        options: Optional[dict] = None,
        timeout: Optional[float] = None,
        format: Optional[Any] = None,
    ) -> str:
        payload: Dict[str, Any] = {
            "model": model,
            "messages": messages,
        }
        options = dict(options or {})
        reasoning_effort = str(
            self.reasoning_effort or os.environ.get("OPENAI_REASONING_EFFORT") or ""
        ).strip().lower()
        if reasoning_effort:
            if reasoning_effort not in {"none", "low", "medium", "high", "xhigh"}:
                raise ValueError(f"Unsupported OPENAI_REASONING_EFFORT={reasoning_effort!r}")
            if str(model).startswith("gpt-5"):
                payload["reasoning_effort"] = reasoning_effort
        if (
            "temperature" in options
            and _supports_custom_temperature(model)
            and reasoning_effort in {"", "none"}
        ):
            payload["temperature"] = float(options["temperature"])
        if "seed" in options:
            payload["seed"] = int(options["seed"])
        if "num_predict" in options:
            payload["max_completion_tokens" if str(model).startswith("gpt-5") else "max_tokens"] = int(options["num_predict"])
        elif os.environ.get("OPENAI_MAX_COMPLETION_TOKENS"):
            payload["max_completion_tokens" if str(model).startswith("gpt-5") else "max_tokens"] = int(os.environ["OPENAI_MAX_COMPLETION_TOKENS"])
        response_format = _openai_response_format(format, model)
        if response_format is not None:
            payload["response_format"] = response_format
        data = self._post_json("/chat/completions", payload, timeout=timeout)
        self.last_usage = data.get("usage")
        choices = data.get("choices") or []
        choice0 = choices[0] if choices else {}
        finish_reason = choice0.get("finish_reason") if isinstance(choice0, dict) else None
        self.last_finish_reason = str(finish_reason) if finish_reason is not None else None
        self.last_response_meta = {
            "id": data.get("id"),
            "model": data.get("model", model),
            "created": data.get("created"),
            "system_fingerprint": data.get("system_fingerprint"),
            "finish_reason": self.last_finish_reason,
            "usage": self.last_usage,
            "request": {
                "response_format": (response_format or {}).get("type") if isinstance(response_format, dict) else None,
                "max_completion_tokens": payload.get("max_completion_tokens"),
                "max_tokens": payload.get("max_tokens"),
                "temperature": payload.get("temperature"),
                "seed": payload.get("seed"),
                "reasoning_effort": payload.get("reasoning_effort"),
            },
        }
        self.call_history.append(dict(self.last_response_meta))
        if not choices:
            return ""
        msg = choices[0].get("message") or {}
        content = msg.get("content")
        if isinstance(content, str):
            return content
        if isinstance(content, list):
            return "".join(str(x.get("text", "")) for x in content if isinstance(x, dict))
        return ""


def make_llm_client(
    provider: str,
    *,
    ollama_host: str,
    openai_base_url: str = "https://api.openai.com/v1",
    openai_api_key: Optional[str] = None,
) -> Any:
    p = str(provider or "ollama").strip().lower()
    if p == "ollama":
        return OllamaClient(host=ollama_host)
    if p == "openai":
        return OpenAIClient(api_key=openai_api_key, base_url=openai_base_url)
    raise ValueError(f"Unsupported --llm_provider: {provider}")
