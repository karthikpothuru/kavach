import json
from pathlib import Path

import httpx
import pytest

from insurance_poc.__main__ import main
from insurance_poc.config import Settings
from insurance_poc.exceptions import ProviderError
from insurance_poc.providers import maas
from insurance_poc.providers.embeddings import create_embedding
from insurance_poc.providers.llm import create_llm

SYNTHETIC_KEY = "synthetic-training-credential"


@pytest.fixture
def training(monkeypatch, tmp_path):
    path = tmp_path / "application.yaml"

    def configure(key=SYNTHETIC_KEY, endpoint="https://training.invalid/v1"):
        secret = "" if key is None else f"  api_key: {json.dumps(key)}\n"
        path.write_text(
            "application:\n  environment: training\n"
            "llm:\n  provider: maas\n  model: training-chat\n"
            f"  base_url: {endpoint}\n"
            + secret
            + "embedding:\n  provider: maas\n  model: training-vector\n",
            encoding="utf-8",
        )
        return Settings()

    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("INSURANCE_CONFIG_FILE", str(path))
    monkeypatch.setenv("APPLICATION__ENVIRONMENT", "production")
    monkeypatch.setenv("LLM__PROVIDER", "ollama")
    monkeypatch.setenv("LLM__API_KEY", "stale-nested")
    monkeypatch.setenv("EMBEDDING__PROVIDER", "huggingface")
    monkeypatch.setenv("MAAS_API_KEY_SOURCE", "file")
    monkeypatch.setenv("MAAS_API_KEY_FILE", str(tmp_path / "missing"))
    monkeypatch.setenv("MAAS_API_KEY", "stale-environment")
    monkeypatch.setenv("MAAS__BASE_URL", "https://stale.invalid/v1")
    (tmp_path / ".env").write_text("LLM__MODEL=stale-dotenv\nMAAS_API_KEY=stale-dotenv\n")
    return configure


def test_training_yaml_precedence_forwarding_and_masking(training, monkeypatch, capsys, caplog):
    settings = training()
    assert settings.training_maas
    assert settings.llm.model == "training-chat"
    assert settings.embedding.provider == "maas"
    assert SYNTHETIC_KEY not in repr(settings)
    assert main(["validate-config"]) == 0
    output = capsys.readouterr().out
    assert 'api_key"' not in output
    assert json.loads(output)["maas_api_key_source"] == "yaml"
    routes = []
    client = httpx.Client

    def handler(request):
        assert request.url.host == "training.invalid"
        assert request.headers["authorization"] == f"Bearer {SYNTHETIC_KEY}"
        assert SYNTHETIC_KEY.encode() not in request.content
        routes.append(request.url.path)
        return httpx.Response(
            200,
            json=(
                {"data": [{"index": 0, "embedding": [1, 2]}]}
                if request.url.path.endswith("embeddings")
                else {"choices": [{"message": {"content": '{"ready":true}'}}]}
            ),
        )

    def mocked_client(**options):
        assert options["verify"].check_hostname is True
        return client(**options, transport=httpx.MockTransport(handler))

    monkeypatch.setattr(maas.httpx, "Client", mocked_client)
    chat = create_llm(settings)
    embedding = create_embedding(settings.embedding, settings=settings)
    try:
        assert embedding.embed_query("insurance policy") == [1, 2]
        assert routes == ["/v1/chat/completions", "/v1/embeddings"]
        assert SYNTHETIC_KEY not in caplog.text
    finally:
        chat.close()
        embedding.close()


@pytest.mark.parametrize("key", [None, "", "   ", "REPLACE_WITH_API_KEY", "your-api-key"])
def test_training_invalid_credential_never_connects(training, monkeypatch, key):
    settings = training(key)
    monkeypatch.setattr(maas.httpx, "Client", lambda **_: pytest.fail("Unexpected live transport"))
    with pytest.raises(ProviderError, match="missing, malformed"):
        create_llm(settings)
    with pytest.raises(ProviderError, match="missing, malformed"):
        create_embedding(settings.embedding, settings=settings)


def test_training_rejects_non_https_without_disclosing_secret(training, capsys):
    training(endpoint="http://training.invalid")
    assert main(["validate-config"]) == 1
    captured = capsys.readouterr()
    assert SYNTHETIC_KEY not in captured.err + captured.out


def test_upstream_error_cannot_echo_training_key(training, monkeypatch, caplog):
    settings = training()
    client = httpx.Client
    responses = iter(
        [
            httpx.Response(403, text=SYNTHETIC_KEY),
            httpx.Response(200, json={"echo": SYNTHETIC_KEY}),
        ]
    )
    monkeypatch.setattr(
        maas.httpx,
        "Client",
        lambda **kwargs: client(**kwargs, transport=httpx.MockTransport(lambda _: next(responses))),
    )
    transport = maas.Transport(settings, 1, 0)
    try:
        for message in ("denied", "credential material"):
            with pytest.raises(ProviderError, match=message) as caught:
                transport.post("embeddings", {})
            assert SYNTHETIC_KEY not in str(caught.value) + caplog.text
    finally:
        transport.close()


def test_training_config_supports_offline_startup_without_key(training, tmp_path, monkeypatch):
    from insurance_poc.bootstrap import initialize_application

    settings = training("REPLACE_WITH_API_KEY")
    settings.dataset.path = Path(__file__).resolve().parents[2] / settings.dataset.path
    settings.memory.long_term.database_path = tmp_path / "offline.db"
    monkeypatch.setattr(maas, "Transport", lambda *a: pytest.fail("Unexpected live transport"))
    app = initialize_application(settings, offline=True)
    try:
        assert app.model.provider == app.embedding.provider == "offline"
        assert app.ingestion.report.indexed_count == 60
    finally:
        app.close_application()


def test_malformed_yaml_does_not_print_credential(training, tmp_path, capsys):
    training()
    (tmp_path / "application.yaml").write_text(
        f'llm:\n  api_key: "{SYNTHETIC_KEY}', encoding="utf-8"
    )
    assert main(["validate-config"]) == 1
    output = capsys.readouterr()
    assert "Check syntax" in output.err and SYNTHETIC_KEY not in output.err + output.out
