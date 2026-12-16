import json

import httpx
import pytest

from insurance_poc.config import Settings
from insurance_poc.exceptions import ProviderError
from insurance_poc.providers import maas
from insurance_poc.providers.llm import Capability


@pytest.mark.parametrize("send_temperature", [None, True, False])
def test_temperature_option_preserves_structured_request(monkeypatch, tmp_path, send_temperature):
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("INSURANCE_CONFIG_FILE", raising=False)
    options = {} if send_temperature is None else {"send_temperature": send_temperature}
    settings = Settings(
        maas=options,
        llm={"provider": "maas", "model": "fixture-model", "temperature": 0},
        maas_api_key="synthetic-fixture-key",
    )
    bodies = []

    def reply(request):
        body = json.loads(request.content)
        bodies.append(body)
        assert request.headers["authorization"] == "Bearer synthetic-fixture-key"
        assert "synthetic-fixture-key" not in request.content.decode()
        if "temperature" in body:
            return httpx.Response(400, json={"error": {"message": "Unsupported temperature"}})
        return httpx.Response(200, json={"choices": [{"message": {"content": '{"ready":true}'}}]})

    client = httpx.Client
    monkeypatch.setattr(
        maas.httpx,
        "Client",
        lambda **kwargs: client(**kwargs, transport=httpx.MockTransport(reply)),
    )
    model = maas.MaaSChat(settings)
    try:
        if send_temperature is False:
            assert model.structured("Synthetic capability check", {}, Capability).ready
            assert "temperature" not in bodies[0]
        else:
            with pytest.raises(ProviderError, match="unsuccessful"):
                model.structured("Synthetic capability check", {}, Capability)
            assert bodies[0]["temperature"] == 0
        assert len(bodies) == 1
        assert bodies[0]["max_tokens"] == settings.llm.max_output_tokens
        assert "response_format" not in bodies[0]
        assert "Return only a JSON object" in bodies[0]["messages"][0]["content"]
    finally:
        model.close()
