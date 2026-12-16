"""Executable application, ingestion and validation entry points."""

import argparse
import json
import os
import subprocess
import sys
from contextlib import nullcontext
from dataclasses import asdict
from pathlib import Path
from tempfile import TemporaryDirectory

from pydantic import ValidationError

from insurance_poc.bootstrap import initialize_application
from insurance_poc.config import Settings
from insurance_poc.exceptions import ApplicationError
from insurance_poc.providers.embeddings import OfflineEmbedding, close_embedding, create_embedding
from insurance_poc.rag.ingestion import Ingestion


def ingest(settings: Settings, args) -> int:
    if args.vector:
        settings.vector_store.provider = args.vector
    if args.offline:
        settings.embedding.dimensions = "auto"
    embedding = (
        OfflineEmbedding()
        if args.offline
        else create_embedding(settings.embedding, settings=settings)
    )
    service = Ingestion(settings, embedding)
    try:
        service.run()
        return 0
    except ApplicationError as error:
        print(str(error), file=sys.stderr)
        return 1
    finally:
        print(json.dumps(asdict(service.report), indent=2))
        if args.report:
            service.report.write(args.report)
        try:
            service.close()
        finally:
            close_embedding(embedding)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m insurance_poc")
    entries = parser.add_subparsers(dest="command", required=True)
    entries.add_parser("validate-config")
    ingest_parser = entries.add_parser("ingest")
    ingest_parser.add_argument("--vector", choices=("chroma", "faiss"))
    ingest_parser.add_argument(
        "--offline", action="store_true", help="Use deterministic embeddings."
    )
    ingest_parser.add_argument("--report", type=Path)
    cli_parser = entries.add_parser("cli")
    cli_parser.add_argument(
        "--offline", action="store_true", help="Use fake models and temporary memory."
    )
    web_parser = entries.add_parser("web")
    web_parser.add_argument(
        "--offline", action="store_true", help="Use fake models and temporary memory."
    )
    evaluate_parser = entries.add_parser("evaluate")
    evaluate_parser.add_argument("--pdf-comparison", action="store_true")
    evaluate_parser.add_argument("--local-embeddings", action="store_true")
    evaluate_parser.add_argument("--pdf-split", choices=("development", "held_out", "all"),
                                 default="development")
    entries.add_parser("benchmark")
    args = parser.parse_args(argv)
    try:
        settings = Settings()
        if args.command == "validate-config":
            settings.check_llm()
            public_config = settings.model_dump(mode="json")
            if "maas" in {settings.llm.provider, settings.embedding.provider}:
                from insurance_poc.providers.maas import Credentials

                Credentials(settings).get()
                public_config["maas_api_key_source"] = settings.effective_maas_key_source
            print(json.dumps(public_config, indent=2))
        elif args.command == "ingest":
            return ingest(settings, args)
        elif args.command == "cli":
            from insurance_poc.ui.cli import chat

            if not settings.cli.enabled:
                raise ApplicationError("The CLI is disabled by configuration.")
            with TemporaryDirectory(prefix="insurance-cli-") as temporary:
                if args.offline:
                    settings.memory.long_term.database_path = Path(temporary) / "memory.db"
                    settings.embedding.dimensions = "auto"
                app = initialize_application(settings, offline=args.offline)
                try:
                    chat(app)
                finally:
                    app.close_application()
        elif args.command == "web":
            if not args.offline:
                settings.check_llm()
            env = dict(
                os.environ,
                STREAMLIT_BROWSER_GATHER_USAGE_STATS="false",
                INSURANCE_WEB_OFFLINE="1" if args.offline else "0",
            )
            temporary_memory = (
                TemporaryDirectory(prefix="insurance-web-") if args.offline else nullcontext()
            )
            with temporary_memory as temporary:
                if temporary:
                    env["MEMORY__LONG_TERM__DATABASE_PATH"] = str(Path(temporary) / "memory.db")
                return subprocess.call(
                    [
                        sys.executable,
                        "-m",
                        "streamlit",
                        "run",
                        str(Path(__file__).resolve().parent / "ui" / "streamlit_app.py"),
                        "--server.address",
                        settings.frontend.host,
                        "--server.port",
                        str(settings.frontend.port),
                        "--server.headless",
                        "true",
                        "--browser.gatherUsageStats",
                        "false",
                    ],
                    env=env,
                )
        elif args.command == "evaluate":
            if args.pdf_comparison:
                from insurance_poc.pdf_evaluation import evaluate_pdf

                return evaluate_pdf(settings, split=args.pdf_split, local=args.local_embeddings)
            if args.local_embeddings or args.pdf_split != "development":
                parser.error("PDF evaluation options require --pdf-comparison.")
            from insurance_poc.evaluation import evaluate

            return evaluate(settings)
        elif args.command == "benchmark":
            from insurance_poc.benchmark import benchmark

            return benchmark(settings)
        return 0
    except ValidationError as error:
        fields = ", ".join(".".join(map(str, issue["loc"])) for issue in error.errors())
        print(f"Invalid configuration or data fields: {fields}", file=sys.stderr)
        return 1
    except (ApplicationError, ValueError, OSError) as error:
        print(
            str(error)
            if isinstance(error, (ApplicationError, ValueError))
            else "Local operation failed.",
            file=sys.stderr,
        )
        return 1
    except KeyboardInterrupt:
        return 130


if __name__ == "__main__":
    sys.exit(main())
