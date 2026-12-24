"""OpenAI-compatible enterprise gateway adapters with external credentials."""

import json
import logging
import math
import os
import ssl
import stat
from threading import Lock
from time import monotonic, perf_counter, sleep

import httpx

from insurance_poc.config import Settings
from insurance_poc.exceptions import ProviderError
from insurance_poc.provider_metrics import record_provider
from insurance_poc.guardrails import trusted_source_text

LOG = logging.getLogger(__name__)


class Credentials:
    def __init__(self, settings: Settings):
        self.path = settings.maas_api_key_file
        self.source = settings.effective_maas_key_source
        self.initial = settings.llm.api_key if settings.training_maas else settings.maas_api_key
        self.endpoint = settings.maas_endpoint
        self.interval = settings.maas_api_key_reload_seconds
        self.ttl = settings.maas_api_key_expected_ttl_seconds
        self.lock = Lock()
        self.key = None
        self.rejected = None
        self.checked = self.changed = float("-inf")
        self.warned = False

    def _read(self) -> str:
        try:
            if self.source in {"env", "yaml"}:
                value = self.initial.get_secret_value() if self.initial else ""
            else:
                if self.path is None or self.path.is_symlink():
                    raise ValueError
                flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0)
                with os.fdopen(os.open(self.path, flags), "rb") as stream:
                    info = os.fstat(stream.fileno())
                    if not stat.S_ISREG(info.st_mode):
                        raise ValueError
                    if os.name == "posix" and (info.st_uid != os.geteuid() or info.st_mode & 0o077):
                        raise ValueError
                    data = stream.read(8193)
                    if len(data) > 8192:
                        raise ValueError
                    value = data.decode("ascii")
            value = value.strip()
            placeholder = value.casefold().replace("-", "_").replace(" ", "_")
            if (
                not value
                or len(value) > 8192
                or any(not 33 <= ord(ch) <= 126 for ch in value)
                or placeholder.startswith(
                    ("replace_", "your_", "placeholder", "changeme", "change_me")
                )
                or placeholder
                in {"api_key", "<api_key>", "<your_api_key>", "example", "none", "null"}
            ):
                raise ValueError
            return value
        except (OSError, ValueError):
            raise ProviderError(
                "MaaS credential is missing, malformed, a placeholder or has unsafe permissions."
            ) from None

    def get(self, *, unauthorized: str | None = None) -> str:
        with self.lock:
            now = monotonic()
            if unauthorized is not None and self.key == unauthorized:
                self.rejected = unauthorized
            if (
                self.key is None
                or now - self.checked >= self.interval
                or (unauthorized is not None and self.key == unauthorized)
            ):
                self.key, prior = None, self.key
                self.key = self._read()
                self.checked = now
                if self.key != prior:
                    self.changed = now
                    self.warned = False
            if self.key == self.rejected:
                raise ProviderError("MaaS rejected the credential. Install a fresh credential.")
            if not self.warned and now - self.changed >= self.ttl:
                LOG.warning("maas_credentials status=expected_lifetime_elapsed")
                self.warned = True
            return self.key


class Transport:
    def __init__(self, settings: Settings, timeout: float, retries: int):
        try:
            settings.check_maas_tls()
        except ValueError as error:
            raise ProviderError(str(error)) from None
        self.credentials = Credentials(settings)
        self.credentials.get()
        self.retries = retries
        self.delay_cap = settings.maas.retry_delay_cap_seconds
        try:
            verify = False
            if settings.maas.verify_ssl:
                verify = ssl.create_default_context()
                if settings.maas.ca_bundle:
                    verify.load_verify_locations(cafile=str(settings.maas.ca_bundle))
            else:
                LOG.warning(
                    "MaaS TLS certificate and hostname verification is disabled in training mode."
                )
            self.client = httpx.Client(
                base_url=self.credentials.endpoint.rstrip("/") + "/",
                timeout=httpx.Timeout(timeout, connect=settings.maas.connect_timeout_seconds),
                verify=verify,
                trust_env=False,
                follow_redirects=False,
            )
        except (ValueError, OSError, ssl.SSLError):
            raise ProviderError(
                "Could not configure MaaS transport. Check the approved CA bundle."
            ) from None
        self.lock = Lock()
        self.active = 0
        self.closed = False

    def post(self, route: str, payload: dict) -> dict:
        with self.lock:
            if self.closed:
                raise ProviderError("MaaS transport is closed.")
            self.active += 1
        try:
            return self._post(route, payload)
        finally:
            with self.lock:
                self.active -= 1
                if self.closed and not self.active:
                    self.client.close()

    def _post(self, route: str, payload: dict) -> dict:
        key = self.credentials.get()
        remaining = self.retries
        reloaded = False
        while True:
            pause = 0.1
            try:
                response = self.client.post(
                    route, json=payload, headers={"Authorization": f"Bearer {key}"}
                )
            except httpx.TimeoutException:
                error = "MaaS request timed out."
            except httpx.ConnectError as exc:
                cause = exc.__cause__
                if "CERTIFICATE_VERIFY_FAILED" in str(exc) or isinstance(cause, ssl.SSLError):
                    raise ProviderError(
                        "MaaS TLS verification failed. Check the approved CA bundle."
                    ) from None
                error = "MaaS connection failed."
            except httpx.HTTPError:
                error = "MaaS transport failed."
            else:
                status = response.status_code
                if status == 401:
                    replacement = self.credentials.get(unauthorized=key)
                    if reloaded:
                        raise ProviderError("MaaS rejected the refreshed credential.")
                    key, reloaded = replacement, True
                    continue
                if status == 403:
                    raise ProviderError("MaaS denied access to the configured operation or model.")
                if status == 429 or status in {500, 502, 503, 504}:
                    delay = response.headers.get("retry-after", "")
                    if delay.isascii() and delay.isdecimal() and len(delay) < 8:
                        pause = min(float(delay), self.delay_cap)
                    error = (
                        "MaaS rate limited the request."
                        if status == 429
                        else "MaaS is temporarily unavailable."
                    )
                elif not response.is_success:
                    raise ProviderError("MaaS returned an unsuccessful response.")
                else:
                    try:
                        body = response.json()
                        if isinstance(body, dict):
                            if key in response.text:
                                raise ProviderError(
                                    "MaaS returned credential material in its response."
                                )
                            return body
                    except ValueError:
                        pass
                    raise ProviderError("MaaS returned an invalid response.")
            if not remaining:
                raise ProviderError(error) from None
            remaining -= 1
            sleep(min(pause, self.delay_cap))

    def close(self) -> None:
        with self.lock:
            if not self.closed:
                self.closed = True
                if not self.active:
                    self.client.close()


class MaaSChat:
    provider = "maas"

    def __init__(self, settings: Settings):
        self.model_name = settings.llm.model
        self.config = settings.llm
        self.maas = settings.maas
        self.capture_tokens = settings.observability.capture_token_usage
        self.transport = Transport(settings, self.config.timeout_seconds, self.config.max_retries)

    def _complete(self, task, payload, schema=None) -> str:
        from insurance_poc.providers.llm import SYSTEM

        data = {key: value for key, value in payload.items() if key != "deterministic"}
        content = json.dumps({"task": task, "data": data}, ensure_ascii=False)
        if not trusted_source_text(content):
            raise ProviderError("The MaaS request did not pass the privacy check.")
        system = SYSTEM
        if schema:
            system += "\nReturn only a JSON object matching this schema:\n"
            system += json.dumps(schema.model_json_schema(), ensure_ascii=False)
        body = {
            "model": self.model_name,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": content},
            ],
            self.maas.chat_token_parameter: self.config.max_output_tokens,
        }
        if self.maas.send_temperature:
            body["temperature"] = self.config.temperature
        if schema and self.maas.json_mode:
            body["response_format"] = {"type": "json_object"}
        start = perf_counter()
        try:
            response = self.transport.post("chat/completions", body)
        except ProviderError:
            record_provider("maas", self.model_name, (perf_counter() - start) * 1000, failed=True)
            raise
        usage = response.get("usage")
        counts = {
            key: usage[key]
            for key in ("prompt_tokens", "completion_tokens", "total_tokens")
            if isinstance(usage, dict) and type(usage.get(key)) is int
        }
        latency = (perf_counter() - start) * 1000
        record_provider("maas", self.model_name, latency, counts if self.capture_tokens else None)
        LOG.info(
            "language_model provider=maas latency_ms=%.2f tokens=%s",
            latency,
            counts if self.capture_tokens else None,
        )
        try:
            content = response["choices"][0]["message"]["content"]
        except (TypeError, KeyError, IndexError):
            content = None
        if not isinstance(content, str):
            raise ProviderError("MaaS did not return chat text.")
        return content

    def structured(self, task, payload, schema):
        try:
            return schema.model_validate_json(self._complete(task, payload, schema))
        except ValueError:
            raise ProviderError("MaaS did not return the expected structured result.") from None

    def text(self, task, payload):
        content = self._complete(task, payload)
        if not trusted_source_text(content):
            raise ProviderError("MaaS did not return safe chat text.")
        return content

    def close(self) -> None:
        self.transport.close()


class MaaSEmbedding:
    provider = "maas"

    def __init__(self, settings: Settings):
        self.model = settings.embedding.model
        self.batch_size = settings.embedding.batch_size
        self.transport = Transport(
            settings, settings.embedding.timeout_seconds, settings.maas.embedding_max_retries
        )

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        if not all(trusted_source_text(text) for text in texts):
            raise ProviderError("The MaaS embedding input did not pass the privacy check.")
        vectors = []
        for offset in range(0, len(texts), self.batch_size):
            batch = texts[offset : offset + self.batch_size]
            response = self.transport.post("embeddings", {"model": self.model, "input": batch})
            rows = response.get("data")
            if not isinstance(rows, list) or len(rows) != len(batch):
                raise ProviderError("MaaS returned an incomplete embedding batch.")
            indexed = {}
            for row in rows:
                index = row.get("index") if isinstance(row, dict) else None
                if type(index) is not int or not 0 <= index < len(batch) or index in indexed:
                    raise ProviderError("MaaS returned invalid embedding indexes.")
                vector = row.get("embedding")
                if (
                    not isinstance(vector, list)
                    or not vector
                    or not all(
                        type(value) in {int, float} and math.isfinite(value) for value in vector
                    )
                ):
                    raise ProviderError("MaaS returned an invalid embedding vector.")
                indexed[index] = vector
            vectors.extend(indexed[index] for index in range(len(batch)))
        return vectors

    def embed_query(self, text: str) -> list[float]:
        return self.embed_documents([text])[0]

    def close(self) -> None:
        self.transport.close()
