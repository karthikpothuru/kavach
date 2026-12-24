"""Supplementary Linux acceptance using synthetic transport responses."""

import os
import secrets
import sqlite3
from pathlib import Path
import pytest
import yaml

pytestmark = pytest.mark.skipif(os.name != "posix", reason="Linux deployment")


@pytest.fixture
def settings(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).parent))
    import providers as m
    from insurance_poc.providers.maas import Transport

    key = tmp_path / "maas.key"
    m.atomic(key, secrets.token_hex().encode())
    monkeypatch.setenv("MAAS_API_KEY_SOURCE", "file")
    monkeypatch.setenv("MAAS_API_KEY_FILE", str(key))
    raw = (
        m.Path(m.__file__)
        .with_name("maas.template.yaml")
        .read_bytes()
        .replace(b"approved-maas.example", b"unit.invalid")
        .replace(b"configure-approved", b"test")
        .replace(b"dimensions: auto", b"dimensions: 8")
    )
    m.atomic(tmp_path / "providers.yaml", raw)

    def post(self, route, payload):
        if route == "chat/completions":
            return {"choices": [{"message": {"content": '{"ready":true}'}}]}
        assert route == "embeddings"
        return {
            "data": [{"index": i, "embedding": [1.0] * 8} for i in range(len(payload["input"]))]
        }

    monkeypatch.setattr(Transport, "post", post)
    monkeypatch.setattr(m, "secret", lambda _: secrets.token_hex())
    return m


@pytest.mark.parametrize("source", ["csv", "pdf"])
def test_ingest(settings, tmp_path, source):
    f = tmp_path / "providers.yaml"
    f.write_text(f.read_text().replace("source: csv", "source: " + source))
    settings.operate("ingest", tmp_path)
    settings.operate("startup", tmp_path)
    f.write_text(f.read_text().replace("test-embedding", "new-embedding"))
    with pytest.raises(ValueError):
        settings.operate("startup", tmp_path)


def test_rotate(settings, tmp_path):
    k = tmp_path / "maas.key"
    old = k.read_bytes()
    f = tmp_path / "providers.yaml"
    orig = f.read_text()
    f.write_text(orig.replace("dimensions: 8", "dimensions: 9"))
    from insurance_poc.exceptions import ProviderError

    with pytest.raises((ProviderError, ValueError)):
        settings.operate("rotate_credentials", tmp_path)
    assert k.read_bytes() == old
    f.write_text(orig)
    settings.operate("rotate_credentials", tmp_path)
    assert k.read_bytes() != old
    settings.locked(k)
    k.chmod(0o644)
    with pytest.raises(ValueError):
        settings.locked(k)


def test_tls(settings, tmp_path):
    f = tmp_path / "providers.yaml"
    spec = yaml.safe_load(f.read_text())
    spec["maas"]["verify_ssl"] = False
    f.write_text(yaml.safe_dump(spec))
    with pytest.raises(ValueError):
        settings.check_config(f)


def test_restore(settings, tmp_path, monkeypatch):
    monkeypatch.setenv("KAVACH_HOME", str(tmp_path))
    import manage

    home = tmp_path / "new"
    home.mkdir()
    data = home / "data"
    data.mkdir()
    monkeypatch.setattr(manage, "DATA", data)
    monkeypatch.setattr(manage, "HOME", home)
    with sqlite3.connect(data / "runtime.db") as db:
        db.execute("create table sample(id int)")
    db.close()
    backup = tmp_path / "snapshot"
    manage.transfer(backup, True)
    with pytest.raises(SystemExit):
        manage.transfer(backup, False)
    monkeypatch.setattr(manage, "DATA", home / "restored")
    manage.transfer(backup, False)
    assert manage.inventory(data) == manage.inventory(manage.DATA)
    assert manage.identity(os.getpid())[0] == os.getpid()
