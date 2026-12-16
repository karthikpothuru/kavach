"""Run independent, synthetic MaaS connectivity checks."""

import sys
from contextlib import closing

from insurance_poc.config import Settings
from insurance_poc.exceptions import ApplicationError, ProviderError
from insurance_poc.providers.embeddings import create_embedding, unit_vectors
from insurance_poc.providers.llm import Capability, create_llm
from insurance_poc.providers.maas import Credentials


def main() -> int:
    stage = "1 Configuration validation"
    key = None
    try:
        settings = Settings()
        settings.check_llm()
        if settings.llm.provider != "maas" or settings.embedding.provider != "maas":
            raise ProviderError("Select MaaS for both chat and embeddings.")
        credentials = Credentials(settings)
        key = credentials.get()
        print(f"PASS [{stage}]", flush=True)
        config = (
            f"endpoint={credentials.endpoint}, provider=maas, "
            f"chat={settings.llm.model}, embedding={settings.embedding.model}, "
            f"credential_source={credentials.source}, "
            f"token_parameter={settings.maas.chat_token_parameter}, "
            f"json_mode={settings.maas.json_mode}, send_temperature={settings.maas.send_temperature}"
        )
        print(
            f"INFO [2 Effective provider configuration] {config.replace(key, '[redacted]')}",
            flush=True,
        )
        mode = "enabled" if settings.maas.verify_ssl else "disabled (training exception)"
        print(f"INFO [3 TLS verification] {mode}", flush=True)
        stage = "4 Chat and structured response"
        with closing(create_llm(settings, verify=False)) as model:
            if not model.structured(
                "Return ready=true for a capability check.", {}, Capability
            ).ready:
                raise ProviderError("MaaS did not confirm the structured chat capability.")
        print(f"PASS [{stage}]", flush=True)
        stage = "5 Query embedding"
        with closing(create_embedding(settings.embedding, settings=settings)) as embedding:
            expected = settings.embedding.dimensions
            matrix = unit_vectors(
                [embedding.embed_query("insurance policy")],
                None if expected == "auto" else expected,
            )
        print(f"PASS [{stage}]", flush=True)
        print(f"INFO [6 Actual embedding dimensions] {matrix.shape[1]}", flush=True)
        return 0
    except ApplicationError as error:
        message = str(error)
        print(
            f"FAIL [{stage}] {message.replace(key, '[redacted]') if key else message}",
            file=sys.stderr,
        )
    except Exception:
        print(
            f"FAIL [{stage}] Check the selected configuration and local dependencies.",
            file=sys.stderr,
        )
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
