"""LangChain chat adapters. Callers provide only application-generated task inputs."""

import json
import logging
from collections.abc import Mapping
from pathlib import Path
from time import perf_counter
from typing import Protocol, TypeVar

from pydantic import BaseModel

from insurance_poc.config import Settings
from insurance_poc.exceptions import ProviderError
from insurance_poc.guardrails import trusted_source_text
from insurance_poc.provider_metrics import record_provider

T = TypeVar("T", bound=BaseModel)
LOG = logging.getLogger(__name__)
SYSTEM = (Path(__file__).resolve().parents[1] / "prompts" / "task.txt").read_text(encoding="utf-8")


class Capability(BaseModel):
    ready: bool


class LLMProvider(Protocol):
    provider: str
    model_name: str

    def structured(self, task: str, payload: dict, schema: type[T]) -> T: ...
    def text(self, task: str, payload: dict) -> str: ...
    def close(self) -> None: ...


class LangChainLLM:
    def __init__(self, settings: Settings):
        settings.check_llm()
        config = settings.llm
        self.provider, self.model_name = config.provider, config.model
        self.capture_tokens = settings.observability.capture_token_usage
        self.transport_attempts = config.max_retries + 1 if config.provider == "ollama" else 1
        common = {"model": config.model, "temperature": config.temperature, "verbose": False}
        if config.provider == "ollama":
            from langchain_ollama import ChatOllama

            self.client = ChatOllama(
                **common,
                base_url=config.base_url,
                num_predict=config.max_output_tokens,
                client_kwargs={"timeout": config.timeout_seconds},
            )
        elif config.provider == "gemini":
            from langchain_google_genai import ChatGoogleGenerativeAI
            from insurance_poc.providers.gemini_budget import GeminiBudget

            budget = GeminiBudget.configured()
            self.client = ChatGoogleGenerativeAI(
                **common,
                api_key=settings.gemini_api_key,
                max_output_tokens=config.max_output_tokens,
                timeout=config.timeout_seconds,
                max_retries=config.max_retries,
                vertexai=False,
                client_args={"event_hooks": {"request": [budget.consume]}} if budget else None,
            )
        else:
            from langchain_openai import ChatOpenAI

            self.client = ChatOpenAI(
                **common,
                api_key=settings.openai_api_key,
                timeout=config.timeout_seconds,
                max_completion_tokens=config.max_output_tokens,
                max_retries=config.max_retries,
                store=False,
            )

    def _invoke(self, runnable, task, payload):
        from langsmith import tracing_context

        data = {key: value for key, value in payload.items() if key != "deterministic"}
        content = json.dumps({"task": task, "data": data}, ensure_ascii=False)
        if not trusted_source_text(content):
            raise ProviderError("The provider request did not pass the privacy check.")
        start = perf_counter()
        try:
            import httpx

            with tracing_context(enabled=False):
                messages = [("system", SYSTEM), ("human", content)]
                if self.transport_attempts > 1:
                    runnable = runnable.with_retry(
                        retry_if_exception_type=(httpx.TransportError,),
                        stop_after_attempt=self.transport_attempts,
                    )
                result = runnable.invoke(messages)
        except Exception as error:
            record_provider(
                self.provider, self.model_name, (perf_counter() - start) * 1000, failed=True,
                timed_out=isinstance(error, (TimeoutError, httpx.TimeoutException)),
            )
            raise ProviderError("The configured language model request failed.") from None
        raw = result.get("raw") if isinstance(result, dict) else result
        usage = getattr(raw, "usage_metadata", None) if self.capture_tokens else None
        latency = 1000 * (perf_counter() - start)
        record_provider(self.provider, self.model_name, latency, usage)
        LOG.info(
            "language_model provider=%s latency_ms=%.2f tokens=%s",
            self.provider,
            latency,
            usage.get("total_tokens") if isinstance(usage, dict) and type(usage.get("total_tokens")) is int else None,
        )
        return result

    def structured(self, task: str, payload: dict, schema: type[T]) -> T:
        options = {"method": "json_schema"} if self.provider in {"openai", "ollama"} else {}
        try:
            model = self.client.with_structured_output(schema, include_raw=True, **options)
        except (NotImplementedError, TypeError, ValueError):
            schema_task = f"{task} Return only a JSON object conforming to {json.dumps(schema.model_json_schema())}."
            try:
                return schema.model_validate_json(self.text(schema_task, payload))
            except ValueError:
                raise ProviderError(
                    "The language model did not return the required JSON."
                ) from None
        result = self._invoke(model, task, payload)
        if not isinstance(result, Mapping) or not isinstance(result.get("parsed"), schema):
            raise ProviderError("The language model did not return the required schema.")
        return result["parsed"]

    def text(self, task: str, payload: dict) -> str:
        result = self._invoke(self.client, task, payload)
        content = getattr(result, "content", None)
        if not isinstance(content, str) or not trusted_source_text(content):
            raise ProviderError("The language model returned invalid text.")
        return content

    def close(self) -> None:
        if self.provider == "openai":
            root_client = getattr(self.client, "root_client", None)
            if root_client is not None:
                root_client.close()
        elif self.provider == "gemini":
            api = getattr(self.client, "client", None)
            if hasattr(api, "close"):
                api.close()
        self.client = None


class OfflineLLM:
    provider = "offline"
    model_name = "deterministic-fixture-v1"

    def structured(self, task: str, payload: dict, schema: type[T]) -> T:
        return schema.model_validate(payload["deterministic"])

    def text(self, task: str, payload: dict) -> str:
        return str(payload["deterministic"])

    def close(self) -> None:
        pass


def create_llm(settings: Settings, *, verify: bool = True) -> LLMProvider:
    model = None
    try:
        if settings.llm.provider == "maas":
            from insurance_poc.providers.maas import MaaSChat

            settings.check_llm()
            model = MaaSChat(settings)
        else:
            model = LangChainLLM(settings)
        if (
            verify
            and not model.structured(
                "Return ready=true as a structured capability check.",
                {},
                Capability,
            ).ready
        ):
            raise ProviderError("Model capability verification failed.")
        return model
    except Exception as exc:
        if model is not None:
            model.close()
        if settings.llm.provider == "maas" and isinstance(exc, ProviderError):
            raise
        raise ProviderError(
            "Language model initialization failed. Check model and credentials."
        ) from None
