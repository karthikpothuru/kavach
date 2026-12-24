"""Private MaaS configuration and synthetic capability checks."""

from contextlib import closing
from getpass import getpass
from hashlib import sha256
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.parse import urlsplit
import json
import os
import sys

import yaml


def atomic(path, data):
    with NamedTemporaryFile(dir=path.parent, delete=False) as stream:
        tmp = Path(stream.name)
        stream.write(data)
        stream.flush()
        os.fsync(stream.fileno())
    tmp.replace(path)


def locked(path):
    stat = path.lstat()
    if (
        path.is_symlink()
        or not path.is_file()
        or stat.st_uid != os.getuid()
        or stat.st_mode & 0o077
    ):
        raise ValueError("Require private file")


def secret(label):
    if not sys.stdin.isatty():
        raise ValueError("Interactive terminal required")
    import warnings
    from getpass import GetPassWarning

    with warnings.catch_warnings():
        warnings.simplefilter("error", GetPassWarning)
        data = getpass(label).strip()
    if (
        not data
        or not data.isascii()
        or not all(32 < ord(c) <= 126 for c in data)
        or len(data) > 8192
    ):
        raise ValueError("Invalid credential")
    return data


def check_config(path):
    from kavach.controller import provider_settings

    locked(path)
    raw = yaml.safe_load(path.read_text())
    if set(raw) != {"application", "llm", "embedding", "maas", "vector_store", "ingestion"}:
        raise ValueError
    s = provider_settings(path)
    if s.llm.provider != "maas" or s.embedding.provider not in ("maas", "huggingface"):
        raise ValueError
    if not s.embedding.normalize_embeddings or s.vector_store.storage_mode != "memory":
        raise ValueError
    if s.maas.ca_bundle and (not s.maas.ca_bundle.is_absolute() or not s.maas.ca_bundle.is_file()):
        raise ValueError
    url = urlsplit(s.maas_endpoint)
    if url.username or url.password or url.query or url.fragment:
        raise ValueError
    if (
        not url.hostname
        or url.hostname.endswith(".example")
        or not s.maas.verify_ssl
        or url.scheme != "https"
    ):
        raise ValueError
    if s.embedding.provider == "huggingface" and not Path(s.embedding.model).is_absolute():
        raise ValueError
    if any(
        not name.strip() or name.startswith("configure-approved")
        for name in [s.llm.model, s.embedding.model]
    ):
        raise ValueError
    if s.effective_maas_key_source != "file" or s.maas_api_key_file != Path(
        os.environ["MAAS_API_KEY_FILE"]
    ):
        raise ValueError
    return s


def configure(home):
    spec = yaml.safe_load(Path(__file__).with_name("maas.template.yaml").read_text())
    spec["maas"]["base_url"] = input("Approved HTTPS MaaS base URL including API prefix: ").strip()
    spec["llm"]["model"] = input("Approved MaaS chat model: ").strip()
    source = input("Embedding provider [maas/huggingface] (maas): ").strip() or "maas"
    emb = spec["embedding"]
    emb["provider"] = source
    emb["model"] = input("Approved embedding model ID or absolute local model directory: ").strip()
    dims = input("Approved embedding dimensions (auto for first discovery): ").strip() or "auto"
    emb["dimensions"] = int(dims) if dims != "auto" else dims
    spec["maas"]["ca_bundle"] = (
        input("Absolute approved CA PEM path (empty for system trust): ").strip() or None
    )
    spec["ingestion"]["source"] = input("Catalogue source [csv/pdf] (csv): ").strip() or "csv"
    temp = home / "pending.yaml"
    atomic(temp, yaml.safe_dump(spec).encode())
    check_config(temp)
    dest = home / "providers.yaml"
    if dest.exists() and dest.read_bytes() != temp.read_bytes():
        if input("Replace configuration and require fresh ingestion? Type CHANGE: ") != "CHANGE":
            raise ValueError
    temp.replace(dest)
    if not (home / "maas.key").exists():
        atomic(home / "maas.key", secret("MaaS credential (hidden): ").encode())
    print("Configuration saved. Check providers before ingestion.")


def probe(s):
    from insurance_poc.providers.llm import Capability, create_llm
    from insurance_poc.providers.embeddings import create_embedding, unit_vectors

    with closing(create_llm(s, verify=False)) as chat:
        if not chat.structured("Return ready=true for a capability check.", {}, Capability).ready:
            raise ValueError
    print("Structured MaaS chat PASS")
    with closing(create_embedding(s.embedding, settings=s)) as emb:
        dim = s.embedding.dimensions
        sample = unit_vectors(
            [emb.embed_query("synthetic insurance")], None if dim == "auto" else dim
        )
        actual = int(sample.shape[1])
        docs = unit_vectors(emb.embed_documents(["insurance", "coverage"]), actual)
        if docs.shape[0] != 2:
            raise ValueError
    print("Embedding query, documents and unit normalization PASS. Dimensions", actual)
    return actual


def operate(action, home):
    path = home / "providers.yaml"
    key = home / "maas.key"
    if action == "configure":
        configure(home)
        return
    if action == "rotate_credentials":
        new = home / "maas.next"
        atomic(new, secret("New MaaS credential (hidden): ").encode())
        try:
            os.environ["MAAS_API_KEY_FILE"] = str(new)
            s = check_config(path)
            dim = probe(s)
            if dim != s.embedding.dimensions:
                raise ValueError
            new.replace(key)
        finally:
            new.unlink(missing_ok=True)
        print(
            "Credential replaced atomically. Restart both portals and resume the existing conversation."
        )
        return
    locked(key)
    s = check_config(path)
    dim = probe(s)
    stamp = home / "ingested.json"

    def fingerprint():
        return {
            "pdfs": [
                sha256(f.read_bytes()).hexdigest()
                for f in sorted(s.ingestion.pdf_root.rglob("*.pdf"))
            ]
            if s.ingestion.source == "pdf"
            else [],
            "configuration": sha256(path.read_bytes()).hexdigest(),
            "dimension": dim,
            "catalogue": sha256(s.dataset.path.read_bytes()).hexdigest(),
        }

    if action == "check_providers":
        return
    if s.embedding.dimensions == "auto":
        raise ValueError("Explicit approval required")
    if action == "ingest":
        from kavach.enquiry import Enquiry

        with closing(Enquiry(s, offline=False)) as app:
            report = app.ingestion.report
            if len(app.products) != 60 or report.dimensions != dim or report.indexed_count < 60:
                raise ValueError
            print("60 products verified. Indexed documents", report.indexed_count)
        atomic(stamp, json.dumps(fingerprint()).encode())
    elif not stamp.exists() or json.loads(stamp.read_text()) != fingerprint():
        raise ValueError("Run ingestion after a provider change")
