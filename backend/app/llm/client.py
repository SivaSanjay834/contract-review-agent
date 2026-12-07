"""
Single approved LLM client (BRD 8: "One approved hosted or local model").

Features
* One configured model (default Groq `llama-3.3-70b-versatile`, temperature 0).
* JSON mode + Pydantic validation of every response (BRD 7: "Model output must be
  schema-validated before storage or display").
* Repair loop: if the JSON is malformed or fails validation, the exact errors are
  sent back to the model, up to `max_repairs` times.
* Transient failures (timeout, rate limit, 5xx, connection) are retried with
  exponential backoff; permanent ones (auth, bad request) fail fast.
* Every failure becomes an `LLMError` subclass with a stable `code`, so the
  LangGraph router can send the run to the controlled manual-review path.
* Secrets never leave the backend: error messages are passed through mask_secrets.
* `set_llm_client()` lets tests inject a fake chat model (no network needed).
"""

from __future__ import annotations

import json
import logging
import re
import time
from dataclasses import dataclass, field
from typing import Any, Generic, TypeVar

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage
from pydantic import BaseModel, ValidationError

from app.config import get_settings
from app.core.logging import mask_secrets

logger = logging.getLogger(__name__)

T = TypeVar("T", bound=BaseModel)

DEFAULT_MAX_TOKENS = 6144
DEFAULT_TRANSIENT_RETRIES = 2
DEFAULT_MAX_REPAIRS = 2
BACKOFF_BASE_SECONDS = 1.5


# ----------------------------------------------------------------------
# Errors (codes are used by graph routing and stored in the audit log)
# ----------------------------------------------------------------------
class LLMError(Exception):
    code = "LLM_ERROR"
    retryable = False

    def __init__(self, message: str, *, attempts: int = 0, prompt_name: str = "") -> None:
        super().__init__(mask_secrets(message))
        self.attempts = attempts
        self.prompt_name = prompt_name

    def to_dict(self) -> dict[str, Any]:
        return {"code": self.code, "message": str(self), "attempts": self.attempts, "prompt": self.prompt_name}


class LLMConfigError(LLMError):
    code = "LLM_CONFIG_ERROR"


class LLMAuthError(LLMError):
    code = "LLM_AUTH_ERROR"


class LLMTimeoutError(LLMError):
    code = "LLM_TIMEOUT"
    retryable = True


class LLMRateLimitError(LLMError):
    code = "LLM_RATE_LIMIT"
    retryable = True


class LLMUnavailableError(LLMError):
    code = "LLM_UNAVAILABLE"
    retryable = True


class LLMRequestError(LLMError):
    code = "LLM_BAD_REQUEST"


class LLMResponseError(LLMError):
    """The model answered, but never produced valid JSON for the schema."""

    code = "LLM_INVALID_OUTPUT"

    def __init__(self, message: str, *, attempts: int = 0, prompt_name: str = "",
                 last_output: str = "", validation_errors: list[str] | None = None) -> None:
        super().__init__(message, attempts=attempts, prompt_name=prompt_name)
        self.last_output = mask_secrets(last_output[:2000])
        self.validation_errors = validation_errors or []

    def to_dict(self) -> dict[str, Any]:
        data = super().to_dict()
        data["validation_errors"] = self.validation_errors[:10]
        return data


def classify_exception(exc: Exception, prompt_name: str = "", attempts: int = 0) -> LLMError:
    """Map provider / network exceptions onto our error types."""
    if isinstance(exc, LLMError):
        return exc
    name = type(exc).__name__
    text = f"{name}: {exc}"
    status = getattr(exc, "status_code", None) or getattr(getattr(exc, "response", None), "status_code", None)
    kwargs = {"attempts": attempts, "prompt_name": prompt_name}

    if name in {"AuthenticationError", "PermissionDeniedError"} or status in (401, 403):
        return LLMAuthError(f"LLM authentication failed - check GROQ_API_KEY. ({name})", **kwargs)
    if name == "RateLimitError" or status == 429:
        return LLMRateLimitError(f"LLM rate limit reached: {text}", **kwargs)
    if name in {"APITimeoutError", "TimeoutError", "ReadTimeout", "ConnectTimeout"} or "timed out" in text.lower():
        return LLMTimeoutError(f"LLM call timed out: {text}", **kwargs)
    if name in {"APIConnectionError", "ConnectionError", "ConnectError", "InternalServerError"} \
            or (isinstance(status, int) and status >= 500):
        return LLMUnavailableError(f"LLM service unavailable: {text}", **kwargs)
    if name in {"BadRequestError", "UnprocessableEntityError", "NotFoundError"} or status in (400, 404, 422):
        return LLMRequestError(f"LLM rejected the request: {text}", **kwargs)
    return LLMError(f"Unexpected LLM error: {text}", **kwargs)


# ----------------------------------------------------------------------
# Result metadata
# ----------------------------------------------------------------------
@dataclass
class LLMCallMeta:
    provider: str
    model: str
    prompt_name: str
    prompt_version: str
    attempts: int = 0
    repairs: int = 0
    transient_retries: int = 0
    latency_ms: int = 0
    input_tokens: int | None = None
    output_tokens: int | None = None
    errors: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "provider": self.provider, "model": self.model, "prompt_name": self.prompt_name,
            "prompt_version": self.prompt_version, "attempts": self.attempts, "repairs": self.repairs,
            "transient_retries": self.transient_retries, "latency_ms": self.latency_ms,
            "input_tokens": self.input_tokens, "output_tokens": self.output_tokens,
            "errors": self.errors[-5:],
        }


@dataclass
class StructuredResult(Generic[T]):
    data: T
    meta: LLMCallMeta
    raw_text: str


# ----------------------------------------------------------------------
# JSON helpers
# ----------------------------------------------------------------------
_FENCE_RE = re.compile(r"^\s*```(?:json)?\s*|\s*```\s*$", re.IGNORECASE)


def extract_json(text: str) -> Any:
    """Parse the first JSON object in `text` (tolerates ```json fences and leading prose)."""
    if not text or not text.strip():
        raise ValueError("Empty model response.")
    cleaned = _FENCE_RE.sub("", text.strip())
    try:
        return json.loads(cleaned)
    except json.JSONDecodeError:
        pass
    start = cleaned.find("{")
    if start < 0:
        raise ValueError("No JSON object found in the model response.")
    depth, in_str, escape = 0, False, False
    for i in range(start, len(cleaned)):
        ch = cleaned[i]
        if in_str:
            if escape:
                escape = False
            elif ch == "\\":
                escape = True
            elif ch == '"':
                in_str = False
        elif ch == '"':
            in_str = True
        elif ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return json.loads(cleaned[start:i + 1])
    raise ValueError("Unbalanced JSON object in the model response.")


def _format_validation_errors(exc: ValidationError) -> list[str]:
    out = []
    for err in exc.errors()[:10]:
        loc = ".".join(str(p) for p in err.get("loc", ())) or "(root)"
        out.append(f"{loc}: {err.get('msg', 'invalid')}")
    return out


def _message_text(message: Any) -> str:
    content = getattr(message, "content", message)
    if isinstance(content, list):  # some providers return content blocks
        return "".join(part.get("text", "") if isinstance(part, dict) else str(part) for part in content)
    return str(content or "")


# ----------------------------------------------------------------------
# Client
# ----------------------------------------------------------------------
class LLMClient:
    def __init__(
        self,
        chat_model: Any | None = None,
        *,
        provider: str | None = None,
        model: str | None = None,
        transient_retries: int = DEFAULT_TRANSIENT_RETRIES,
        max_repairs: int = DEFAULT_MAX_REPAIRS,
        backoff_base: float = BACKOFF_BASE_SECONDS,
    ) -> None:
        settings = get_settings()
        self.provider = provider or settings.llm_provider
        self.model = model or settings.llm_model
        self.transient_retries = transient_retries
        self.max_repairs = max_repairs
        self.backoff_base = backoff_base
        self._chat = chat_model  # injected (tests) or built lazily

    # -- model construction ------------------------------------------------
    def _build_chat_model(self) -> Any:
        settings = get_settings()
        if self.provider == "groq":
            key = settings.groq_api_key.get_secret_value().strip() if settings.groq_api_key else ""
            if not key or key == "replace-with-your-key":
                raise LLMConfigError("GROQ_API_KEY is not set in the backend .env file.")
            try:
                from langchain_groq import ChatGroq
            except ImportError as exc:
                raise LLMConfigError("langchain-groq is not installed.") from exc
            chat = ChatGroq(
                model=self.model,
                api_key=key,
                temperature=settings.llm_temperature,
                timeout=settings.llm_timeout_seconds,
                max_retries=0,              # retries are handled here, with classification
                max_tokens=DEFAULT_MAX_TOKENS,
            )
            return chat.bind(response_format={"type": "json_object"})

        if self.provider == "ollama":
            try:
                from langchain_ollama import ChatOllama
            except ImportError as exc:
                raise LLMConfigError("langchain-ollama is not installed (pip install langchain-ollama).") from exc
            return ChatOllama(model=self.model, temperature=settings.llm_temperature, format="json",
                              num_predict=DEFAULT_MAX_TOKENS, client_kwargs={"timeout": settings.llm_timeout_seconds})

        raise LLMConfigError(f"Unsupported LLM provider '{self.provider}'.")

    @property
    def chat(self) -> Any:
        if self._chat is None:
            self._chat = self._build_chat_model()
        return self._chat

    def describe(self) -> dict[str, Any]:
        settings = get_settings()
        return {"provider": self.provider, "model": self.model, "temperature": settings.llm_temperature,
                "timeout_seconds": settings.llm_timeout_seconds, "json_mode": True}

    # -- low-level call with transient retries --------------------------
    def _invoke(self, messages: list[BaseMessage], meta: LLMCallMeta) -> AIMessage:
        last_error: LLMError | None = None
        for attempt in range(self.transient_retries + 1):
            meta.attempts += 1
            try:
                response = self.chat.invoke(messages)
                usage = getattr(response, "usage_metadata", None) or {}
                if usage:
                    meta.input_tokens = (meta.input_tokens or 0) + int(usage.get("input_tokens", 0))
                    meta.output_tokens = (meta.output_tokens or 0) + int(usage.get("output_tokens", 0))
                return response
            except Exception as exc:  # noqa: BLE001 - classified below
                error = classify_exception(exc, meta.prompt_name, meta.attempts)
                meta.errors.append(f"{error.code}: {error}")
                logger.warning("LLM call failed (%s, attempt %d): %s", error.code, meta.attempts, error)
                if not error.retryable or attempt >= self.transient_retries:
                    raise error from exc
                last_error = error
                meta.transient_retries += 1
                time.sleep(self.backoff_base * (2 ** attempt))
        raise last_error or LLMError("LLM call failed.", attempts=meta.attempts, prompt_name=meta.prompt_name)

    # -- public API ----------------------------------------------------------
    def generate_structured(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        schema: type[T],
        prompt_name: str,
        prompt_version: str = "1.0",
    ) -> StructuredResult[T]:
        """
        Call the model and return an instance of `schema`.
        Raises an LLMError subclass on any failure (never returns unvalidated data).
        """
        meta = LLMCallMeta(provider=self.provider, model=self.model,
                           prompt_name=prompt_name, prompt_version=prompt_version)
        messages: list[BaseMessage] = [SystemMessage(content=system_prompt), HumanMessage(content=user_prompt)]
        started = time.perf_counter()
        raw_text = ""
        problems: list[str] = []

        try:
            for repair in range(self.max_repairs + 1):
                response = self._invoke(messages, meta)
                raw_text = _message_text(response)
                try:
                    payload = extract_json(raw_text)
                    data = schema.model_validate(payload)
                    meta.repairs = repair
                    return StructuredResult(data=data, meta=meta, raw_text=raw_text)
                except (ValueError, ValidationError) as exc:
                    problems = (_format_validation_errors(exc) if isinstance(exc, ValidationError)
                                else [str(exc)])
                    meta.errors.append("INVALID_OUTPUT: " + "; ".join(problems))
                    logger.info("Invalid structured output for %s (repair %d): %s", prompt_name, repair, problems)
                    if repair >= self.max_repairs:
                        break
                    messages = messages + [
                        AIMessage(content=raw_text[:4000]),
                        HumanMessage(content=_repair_instruction(problems)),
                    ]
            raise LLMResponseError(
                f"Model output failed schema validation after {self.max_repairs + 1} attempt(s): "
                + "; ".join(problems[:3]),
                attempts=meta.attempts, prompt_name=prompt_name,
                last_output=raw_text, validation_errors=problems,
            )
        finally:
            meta.latency_ms = int((time.perf_counter() - started) * 1000)


def _repair_instruction(problems: list[str]) -> str:
    bullet = "\n".join(f"- {p}" for p in problems[:10])
    return (
        "Your previous reply was rejected by the schema validator:\n"
        f"{bullet}\n"
        "Return ONE corrected JSON object only, with no commentary or code fences. "
        "Do not add facts that are not in the provided contract text or approved evidence. "
        "If evidence is missing, use the exact phrase 'Insufficient Evidence' as instructed."
    )


# ----------------------------------------------------------------------
# Singleton access
# ----------------------------------------------------------------------
_client: LLMClient | None = None


def get_llm_client() -> LLMClient:
    global _client
    if _client is None:
        _client = LLMClient()
    return _client


def set_llm_client(client: LLMClient | None) -> None:
    """Replace the shared client (tests / demos). Pass None to reset."""
    global _client
    _client = client
