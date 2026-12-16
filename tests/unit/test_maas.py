import os
from concurrent.futures import ThreadPoolExecutor
from threading import Event

import httpx
import pytest
from pydantic import ValidationError

from insurance_poc.config import Settings
from insurance_poc.exceptions import ProviderError
from insurance_poc.providers import maas
from insurance_poc.providers.embeddings import create_embedding
from insurance_poc.providers.llm import Capability, create_llm


@pytest.fixture
def config():
    return Settings(
        application={"environment": "development"},
        maas={"verify_ssl": True},
        llm={"provider": "maas", "model": "test-chat", "max_retries": 1},
        embedding={"provider": "maas", "model": "test-vector", "batch_size": 2},
        maas_api_key_source="env",
        maas_api_key="synthetic-first",
    )


@pytest.fixture
def mock_http(monkeypatch):
    client = httpx.Client

    def install(handler):
        def connect(**kwargs):
            assert kwargs["verify"].check_hostname and not kwargs["follow_redirects"]
            return client(**kwargs, transport=httpx.MockTransport(handler))

        monkeypatch.setattr(maas.httpx, "Client", connect)
        monkeypatch.setattr(maas, "sleep", lambda _: None)

    return install


def replace(path, key):
    replacement = path.with_suffix(".new")
    replacement.write_text(key + "\n", encoding="ascii")
    replacement.chmod(0o600)
    replacement.replace(path)


def test_dynamic_rotation_with_both_adapters(config, tmp_path, mock_http):
    path = tmp_path / "key"
    replace(path, "synthetic-first")
    config.maas_api_key_source = "file"
    config.maas_api_key_file = path
    requests = []

    def reply(request):
        import json

        body = json.loads(request.content)
        auth = request.headers["authorization"]
        requests.append((request.url.path, auth))
        if auth.endswith("synthetic-first") and path.read_text().strip() == "synthetic-second":
            return httpx.Response(401, text="untrusted upstream error")
        if request.url.path.endswith("/embeddings"):
            assert body["model"] == "test-vector"
            return httpx.Response(
                200,
                json={
                    "data": [
                        {"index": i, "embedding": [float(i + 1), 1.0]}
                        for i in reversed(range(len(body["input"])))
                    ]
                },
            )
        assert body["model"] == "test-chat"
        return httpx.Response(200, json={"choices": [{"message": {"content": '{"ready":true}'}}]})

    mock_http(reply)
    chat = create_llm(config)
    embedding = create_embedding(config.embedding, settings=config)
    try:
        assert embedding.embed_documents(["one", "two", "three"]) == [[1, 1], [2, 1], [1, 1]]
        replace(path, "synthetic-second")
        assert chat.structured("Check", {}, Capability).ready
        assert embedding.embed_query("insurance policy") == [1, 1]
        assert requests[-4:] == [
            ("/v1/chat/completions", "Bearer synthetic-first"),
            ("/v1/chat/completions", "Bearer synthetic-second"),
            ("/v1/embeddings", "Bearer synthetic-first"),
            ("/v1/embeddings", "Bearer synthetic-second"),
        ]
    finally:
        chat.close()
        embedding.close()


@pytest.mark.parametrize(
    ("status", "attempts", "message"),
    [
        (401, 1, "rejected"),
        (403, 1, "denied"),
        (429, 2, "rate limited"),
        (503, 2, "unavailable"),
        (302, 1, "unsuccessful"),
    ],
)
def test_bounded_http_failures(config, mock_http, caplog, status, attempts, message):
    seen = []

    def reply(request):
        seen.append(request.url)
        return httpx.Response(status, text="upstream sensitive body", headers={"retry-after": "1"})

    mock_http(reply)
    transport = maas.Transport(config, 1, 1)
    try:
        with pytest.raises(ProviderError, match=message) as caught:
            transport.post("embeddings", {})
        assert len(seen) == attempts
        assert "upstream sensitive body" not in str(caught.value)
        assert "synthetic-first" not in caplog.text
    finally:
        transport.close()


def test_timeout_and_malformed_response(config, mock_http):
    def timed_out(request):
        raise httpx.ReadTimeout("upstream sensitive detail", request=request)

    mock_http(timed_out)
    with pytest.raises(ProviderError, match="timed out"):
        create_llm(config)

    mock_http(lambda _: httpx.Response(200, json={"data": [{"index": 0, "embedding": [True]}]}))
    embedding = create_embedding(config.embedding, settings=config)
    try:
        with pytest.raises(ProviderError, match="invalid embedding vector"):
            embedding.embed_query("insurance policy")
    finally:
        embedding.close()


def test_concurrent_refresh_and_in_flight_close(config, tmp_path, mock_http):
    path = tmp_path / "key"
    replace(path, "synthetic-first")
    config.maas_api_key_source = "file"
    config.maas_api_key_file = path
    entered, deliver = Event(), Event()

    def reply(request):
        if request.headers["authorization"] == "Bearer synthetic-first":
            entered.set()
            assert deliver.wait(5)
            return httpx.Response(401)
        return httpx.Response(200, json={"ok": True})

    mock_http(reply)
    transport = maas.Transport(config, 1, 0)
    with ThreadPoolExecutor() as pool:
        pending = pool.submit(transport.post, "embeddings", {})
        assert entered.wait(5)
        replace(path, "synthetic-second")
        assert (
            list(
                pool.map(
                    lambda _: transport.credentials.get(unauthorized="synthetic-first"), range(12)
                )
            )
            == ["synthetic-second"] * 12
        )
        transport.close()
        deliver.set()
        assert pending.result() == {"ok": True}
    assert transport.client.is_closed


@pytest.mark.parametrize("value", ["", "one\ntwo", None])
def test_invalid_key_file(config, tmp_path, value):
    config.maas_api_key_source = "file"
    config.maas_api_key_file = tmp_path / "key"
    if value is not None:
        replace(config.maas_api_key_file, value)
    with pytest.raises(ProviderError, match="missing, malformed"):
        maas.Credentials(config).get()


@pytest.mark.skipif(os.name != "posix", reason="POSIX ownership and mode checks")
def test_unsafe_linux_mode(config, tmp_path):
    config.maas_api_key_source = "file"
    config.maas_api_key_file = tmp_path / "key"
    replace(config.maas_api_key_file, "synthetic-first")
    config.maas_api_key_file.chmod(0o644)
    with pytest.raises(ProviderError, match="unsafe permissions"):
        maas.Credentials(config).get()


def test_index_identity_and_dimension(config, mock_http, tmp_path):
    from insurance_poc.bootstrap import initialize_application
    from insurance_poc.providers.llm import OfflineLLM
    from insurance_poc.rag.requirements import SearchRequirements

    def reply(request):
        import json

        return httpx.Response(
            200,
            json={
                "data": [
                    {"index": i, "embedding": [1, 2, 3]}
                    for i in range(len(json.loads(request.content)["input"]))
                ]
            },
        )

    mock_http(reply)
    config.memory.long_term.database_path = tmp_path / "memory.db"
    for backend in ("chroma", "faiss"):
        config.vector_store.provider = backend
        app = initialize_application(config, model=OfflineLLM())
        try:
            assert app.ingestion.report.indexed_count == 60
            assert app.ingestion.report.dimensions == 3 and app.ingestion.report.created_at
            app.embedding.model = "other"
            with pytest.raises(ProviderError, match="model does not match"):
                app.orchestrator.retriever.search(SearchRequirements())
            app.embedding.model = "test-vector"
            app.embedding.embed_query = lambda _: [1, 2]
            with pytest.raises(ProviderError, match="dimension"):
                app.orchestrator.retriever.search(SearchRequirements())
        finally:
            app.close_application()


def test_tls_is_required_and_secrets_are_excluded(config):
    assert "synthetic-first" not in config.model_dump_json()
    with pytest.raises(ValidationError, match="requires HTTPS"):
        Settings(maas={"base_url": "http://gateway.invalid/v1"})


def test_periodic_reload_and_lifetime_notice(config, tmp_path, monkeypatch, caplog):
    path = tmp_path / "key"
    replace(path, "synthetic-first")
    config.maas_api_key_source = "file"
    config.maas_api_key_file = path
    clock = [0.0]
    monkeypatch.setattr(maas, "monotonic", lambda: clock[0])
    source = maas.Credentials(config)
    assert source.get() == "synthetic-first"
    replace(path, "synthetic-second")
    assert source.get() == "synthetic-first"
    clock[0] = config.maas_api_key_reload_seconds
    assert source.get() == "synthetic-second"
    clock[0] += config.maas_api_key_expected_ttl_seconds
    assert source.get() == "synthetic-second"
    assert "expected_lifetime_elapsed" in caplog.text and "synthetic-" not in caplog.text


def test_offline_maas_configuration_requires_no_credential_or_provider(
    config, tmp_path, monkeypatch
):
    from insurance_poc.bootstrap import initialize_application

    config.maas_api_key = None
    config.memory.long_term.database_path = tmp_path / "offline.db"

    def fail(*args, **kwargs):
        pytest.fail("Offline configuration must not construct a MaaS transport.")

    monkeypatch.setattr(maas, "Transport", fail)
    app = initialize_application(config, offline=True)
    try:
        assert app.ingestion.report.indexed_count == 60
        assert app.model.provider == app.embedding.provider == "offline"
    finally:
        app.close_application()
