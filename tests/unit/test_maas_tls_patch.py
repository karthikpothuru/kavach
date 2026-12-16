from types import SimpleNamespace

import httpx
import pytest
from pydantic import ValidationError

from insurance_poc import maas_diagnostics
from insurance_poc.config import Settings
from insurance_poc.exceptions import ProviderError
from insurance_poc.providers import maas


@pytest.fixture(autouse=True)
def isolated_config(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("INSURANCE_CONFIG_FILE", raising=False)


def settings(*, environment="training", enabled=True, **options):
    return Settings(
        application={"environment": environment},
        llm={"provider": "maas", "model": "fixture-chat", "api_key": "synthetic-local-key"},
        embedding={"provider": "maas", "model": "fixture-embedding"},
        maas={"verify_ssl": enabled, **options},
        maas_api_key="synthetic-local-key",
    )


def test_tls_enabled_by_default():
    assert Settings().maas.verify_ssl is True


@pytest.mark.parametrize("environment", ["development", "production", "enterprise"])
def test_non_training_rejects_false(environment):
    with pytest.raises(ValidationError, match="only in MaaS training"):
        settings(environment=environment, enabled=False)


def test_ca_conflict_and_transport_defense():
    with pytest.raises(ValidationError, match="CA bundle requires"):
        settings(enabled=False, ca_bundle="approved.pem")
    invalid = settings(environment="production")
    invalid.maas.verify_ssl = False
    with pytest.raises(ProviderError, match="only in MaaS training"):
        maas.Transport(invalid, 1, 0)


def test_both_adapters_use_same_training_transport(monkeypatch, caplog):
    config = settings(enabled=False)
    calls = []

    def client(**options):
        calls.append(options)
        return SimpleNamespace(close=lambda: None)

    monkeypatch.setattr(maas.httpx, "Client", client)
    with caplog.at_level("WARNING"):
        maas.MaaSChat(config).close()
        maas.MaaSEmbedding(config).close()
    assert len(calls) == 2
    assert all(
        options["verify"] is options["follow_redirects"] is options["trust_env"] is False
        for options in calls
    )
    assert caplog.text.count("disabled in training mode") == 2
    assert "synthetic-local-key" not in caplog.text


def test_verified_context_retains_ca_and_does_not_fall_back(monkeypatch):
    config = settings(ca_bundle="approved.pem")
    loads, calls = [], []
    context = SimpleNamespace(load_verify_locations=lambda **kwargs: loads.append(kwargs))
    monkeypatch.setattr(maas.ssl, "create_default_context", lambda: context)
    wire = httpx.Client(
        transport=httpx.MockTransport(
            lambda request: (_ for _ in ()).throw(httpx.ConnectError("CERTIFICATE_VERIFY_FAILED"))
        ),
        base_url="https://fixture.invalid",
    )
    monkeypatch.setattr(maas.httpx, "Client", lambda **options: calls.append(options) or wire)
    transport = maas.Transport(config, 1, 2)
    try:
        with pytest.raises(ProviderError, match="TLS verification failed"):
            transport.post("embeddings", {})
    finally:
        transport.close()
    assert loads == [{"cafile": "approved.pem"}]
    assert len(calls) == 1 and calls[0]["verify"] is context


@pytest.mark.parametrize("failure", [None, "chat", "embedding"])
def test_connectivity_reports_the_failed_stage(monkeypatch, capsys, failure):
    config = settings(enabled=False)
    monkeypatch.setattr(maas_diagnostics, "Settings", lambda: config)
    calls = []

    def structured(*args):
        calls.append("structured")
        if failure == "chat":
            raise ProviderError("synthetic-local-key rejected")
        return SimpleNamespace(ready=True)

    def query(text):
        calls.append("query")
        if failure == "embedding":
            raise ProviderError("Gateway declined the query.")
        return [1, 2, 3]

    def factory(settings, *, verify):
        assert verify is False
        return SimpleNamespace(structured=structured, close=lambda: None)

    monkeypatch.setattr(maas_diagnostics, "create_llm", factory)
    monkeypatch.setattr(
        maas_diagnostics,
        "create_embedding",
        lambda *a, **k: SimpleNamespace(embed_query=query, close=lambda: None),
    )
    assert maas_diagnostics.main() == bool(failure)
    out, err = capsys.readouterr()
    assert "INFO [3 TLS verification] disabled" in out
    assert "synthetic-local-key" not in out + err
    if failure == "chat":
        assert "FAIL [4 Chat and structured response]" in err and calls == ["structured"]
    elif failure == "embedding":
        assert "FAIL [5 Query embedding]" in err
    else:
        assert "INFO [6 Actual embedding dimensions] 3" in out and calls == ["structured", "query"]
