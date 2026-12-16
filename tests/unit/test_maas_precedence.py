import json
import os

import httpx
import pytest
from pydantic import ValidationError

from insurance_poc import maas_diagnostics
from insurance_poc.__main__ import main
from insurance_poc.config import Settings
from insurance_poc.providers import maas


@pytest.fixture
def profile(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    for name in os.environ:
        if name.upper().startswith(("MAAS_", "LLM__", "EMBEDDING__", "APPLICATION__")):
            monkeypatch.delenv(name)
    path = tmp_path / "application.yaml"
    monkeypatch.setenv("INSURANCE_CONFIG_FILE", str(path))

    def configure(token=None, environment="training", key="synthetic-precedence-key", ca=None):
        text = (
            f"application:\n  environment: {environment}\n"
            "llm:\n  provider: maas\n  model: fixture-chat\n"
            "embedding:\n  provider: maas\n  model: fixture-embedding\n"
            "maas:\n  verify_ssl: true\n  send_temperature: true\n"
            "  json_mode: true\n  connect_timeout_seconds: 7\n"
            "  embedding_max_retries: 4\n  retry_delay_cap_seconds: 3\n"
        )
        if key is not None:
            text = text.replace("embedding:\n", f"  api_key: {json.dumps(key)}\nembedding:\n")
        if token:
            text += f"  chat_token_parameter: {token}\n"
        if ca:
            text += f"  ca_bundle: {ca}\n"
        path.write_text(text, encoding="utf-8")
        return path

    return configure


@pytest.mark.parametrize(
    ("env", "dotenv", "yaml_value", "expected"),
    [
        ("max_completion_tokens", None, "max_tokens", "max_completion_tokens"),
        (None, "max_completion_tokens", "max_tokens", "max_completion_tokens"),
        ("max_tokens", "max_completion_tokens", "max_completion_tokens", "max_tokens"),
        ("max_completion_tokens", "max_tokens", "max_tokens", "max_completion_tokens"),
        (None, None, "max_completion_tokens", "max_completion_tokens"),
        (None, None, "max_tokens", "max_tokens"),
        (None, None, None, "max_tokens"),
    ],
)
def test_token_precedence(profile, monkeypatch, env, dotenv, yaml_value, expected, tmp_path):
    profile(yaml_value)
    if env:
        monkeypatch.setenv("MAAS__CHAT_TOKEN_PARAMETER", env)
    if dotenv:
        (tmp_path / ".env").write_text(f"MAAS__CHAT_TOKEN_PARAMETER={dotenv}\n")
    assert Settings().maas.chat_token_parameter == expected


def test_nested_settings_and_boolean_override(profile, monkeypatch):
    profile("max_tokens", ca="approved.pem")
    monkeypatch.setenv("MAAS__CHAT_TOKEN_PARAMETER", "max_completion_tokens")
    monkeypatch.setenv("MAAS__SEND_TEMPERATURE", "false")
    monkeypatch.setenv("MAAS__JSON_MODE", "false")
    config = Settings().maas
    assert config.send_temperature is config.json_mode is False
    assert config.chat_token_parameter == "max_completion_tokens"
    assert config.verify_ssl is True and config.ca_bundle.name == "approved.pem"
    assert (
        config.connect_timeout_seconds,
        config.embedding_max_retries,
        config.retry_delay_cap_seconds,
    ) == (7, 4, 3)


def test_tls_override_respects_training_and_ca(profile, monkeypatch):
    monkeypatch.setenv("MAAS__VERIFY_SSL", "false")
    profile()
    assert Settings().maas.verify_ssl is False
    profile(ca="approved.pem")
    with pytest.raises(ValidationError, match="CA bundle requires"):
        Settings()
    profile(environment="enterprise")
    with pytest.raises(ValidationError, match="only in MaaS training"):
        Settings()


def test_invalid_override_fails_sanitized(profile, monkeypatch, capsys):
    profile("max_tokens")
    monkeypatch.setenv("MAAS__CHAT_TOKEN_PARAMETER", "invalid_parameter")
    assert main(["validate-config"]) == 1
    result = capsys.readouterr()
    assert "chat_token_parameter" in result.err
    assert "synthetic-precedence-key" not in result.err + result.out
    assert "invalid_parameter" not in result.err


@pytest.mark.parametrize("key", [None, "", "REPLACE_WITH_API_KEY", "synthetic-precedence-key"])
def test_training_key_never_falls_back(profile, monkeypatch, key):
    profile(key=key)
    monkeypatch.setenv("MAAS_API_KEY", "synthetic-env-key")
    credentials = maas.Credentials(Settings())
    if key == "synthetic-precedence-key":
        assert credentials.get() == key
    else:
        with pytest.raises(maas.ProviderError, match="missing, malformed"):
            credentials.get()


@pytest.mark.parametrize("parameter", ["max_tokens", "max_completion_tokens"])
def test_validated_config_diagnostic_and_request_agree(profile, monkeypatch, capsys, parameter):
    profile("max_tokens")
    monkeypatch.setenv("MAAS__CHAT_TOKEN_PARAMETER", parameter)
    assert Settings().maas.chat_token_parameter == parameter
    assert main(["validate-config"]) == 0
    validated = capsys.readouterr().out
    assert json.loads(validated)["maas"]["chat_token_parameter"] == parameter
    assert "synthetic-precedence-key" not in validated
    client = httpx.Client
    bodies = []

    def reply(request):
        body = json.loads(request.content)
        if request.url.path.endswith("/embeddings"):
            return httpx.Response(200, json={"data": [{"index": 0, "embedding": [1, 2]}]})
        bodies.append(body)
        return httpx.Response(200, json={"choices": [{"message": {"content": '{"ready":true}'}}]})

    monkeypatch.setattr(
        maas.httpx,
        "Client",
        lambda **kwargs: client(**kwargs, transport=httpx.MockTransport(reply)),
    )
    assert maas_diagnostics.main() == 0
    out = capsys.readouterr().out
    assert f"token_parameter={parameter}" in out
    assert "synthetic-precedence-key" not in out
    assert len(bodies) == 1
    assert bodies[0][parameter] == 2048
    assert len({"max_tokens", "max_completion_tokens"} & bodies[0].keys()) == 1
