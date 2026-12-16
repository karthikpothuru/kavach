"""Typed application settings and provider selection."""

import os
from pathlib import Path
from typing import Literal, Self
from urllib.parse import urlsplit

from yaml import YAMLError
from pydantic import BaseModel, ConfigDict, Field, SecretStr, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict, YamlConfigSettingsSource


class Section(BaseModel):
    model_config = ConfigDict(extra="forbid", hide_input_in_errors=True)


class Application(Section):
    name: str = "insurance-policy-enquiry"
    version: str = "1.0.0"
    phase: Literal["1A"] = "1A"
    environment: str = "development"
    max_active_sessions: Literal[1] = 1


class LLM(Section):
    provider: Literal["ollama", "gemini", "openai", "maas"] = "ollama"
    model: str | None = None
    base_url: str = "http://localhost:11434"
    api_key: SecretStr | None = Field(None, exclude=True)
    temperature: float = Field(0, ge=0, le=2)
    max_output_tokens: int = Field(2048, ge=64)
    timeout_seconds: float = Field(30, gt=0)
    max_retries: int = Field(2, ge=0, le=5)


class Embedding(Section):
    provider: Literal["huggingface", "ollama", "maas"] = "huggingface"
    model: str = Field("sentence-transformers/all-MiniLM-L6-v2", min_length=1)
    dimensions: Literal["auto"] | int = "auto"
    device: str = "auto"
    normalize_embeddings: Literal[True] = True
    batch_size: int = Field(32, ge=1)
    timeout_seconds: float = Field(30, gt=0)
    base_url: str = "http://localhost:11434"

    @model_validator(mode="after")
    def valid_dimensions(self) -> Self:
        if isinstance(self.dimensions, int) and self.dimensions < 1:
            raise ValueError("embedding dimensions must be positive")
        return self


class VectorStore(Section):
    provider: Literal["chroma", "faiss"] = "chroma"
    storage_mode: Literal["memory"] = "memory"
    collection_name: str = "insurance_policies"
    distance_metric: Literal["cosine"] = "cosine"


class Dataset(Section):
    path: Path = Path("data/synthetic_insurance_policies_manifest.csv")
    validate_on_startup: Literal[True] = True
    fail_on_invalid_record: Literal[True] = True


class Chunking(Section):
    strategy: Literal["section", "recursive"] = "section"
    chunk_size: int = Field(1000, gt=0)
    chunk_overlap: int = Field(150, ge=0)

    @model_validator(mode="after")
    def check_overlap(self) -> Self:
        if self.chunk_overlap >= self.chunk_size:
            raise ValueError("PDF chunk overlap must be smaller than chunk size.")
        return self


class IngestionSettings(Section):
    source: Literal["csv", "pdf"] = "csv"
    pdf_root: Path = Path("data/synthetic_policy_pdfs")
    chunking: Chunking = Field(default_factory=Chunking)


class Customer(Section):
    minimum_age: int = Field(18, ge=18, le=99)
    maximum_age: int = Field(99, ge=18, le=99)
    supported_country: Literal["India"] = "India"
    currency: Literal["INR"] = "INR"

    @model_validator(mode="after")
    def age_range(self) -> Self:
        if self.minimum_age > self.maximum_age:
            raise ValueError("customer age range is inverted")
        return self


class Fallback(Section):
    enabled: bool = True
    preserve_hard_constraints: Literal[True] = True
    term_tolerance_years: int = Field(2, ge=0)


class Retrieval(Section):
    strategy: Literal["semantic"] = "semantic"
    top_k: int = Field(5, ge=1, le=60)
    metadata_filtering: Literal[True] = True
    relevance_threshold: float | None = Field(None, ge=-1, le=1)
    fallback: Fallback = Field(default_factory=Fallback)


class Context(Section):
    max_context_tokens: int = Field(6000, ge=512)
    max_memory_tokens: int = Field(1000, ge=64)
    max_input_characters: int = Field(4000, ge=128)


class Profile(Section):
    mode: Literal["single_local"] = "single_local"
    profile_id: Literal["default"] = "default"


class ShortTerm(Section):
    provider: Literal["in_memory"] = "in_memory"
    max_history_messages: int = Field(12, ge=2)


class LongTerm(Section):
    enabled: bool = True
    provider: Literal["sqlite", "in_memory"] = "sqlite"
    database_path: Path = Path("data/memory/agent_memory.db")
    max_summary_tokens: int = Field(1000, ge=128)
    max_retained_sessions: int = Field(100, ge=1)


class Summarization(Section):
    enabled: bool = True
    trigger_turn_count: int = Field(5, ge=1)
    trigger_token_count: int = Field(3000, ge=1)
    summarize_on_session_end: bool = True


class Memory(Section):
    profile: Profile = Field(default_factory=Profile)
    short_term: ShortTerm = Field(default_factory=ShortTerm)
    long_term: LongTerm = Field(default_factory=LongTerm)
    summarization: Summarization = Field(default_factory=Summarization)


class Frontend(Section):
    provider: Literal["streamlit"] = "streamlit"
    host: Literal["127.0.0.1"] = "127.0.0.1"
    port: int = Field(8501, ge=1, le=65535)
    streaming_enabled: Literal[False] = False


class CLI(Section):
    enabled: bool = True


class Guardrails(Section):
    max_correction_attempts: int = Field(1, ge=0, le=1)
    validate_citations: Literal[True] = True
    validate_numeric_claims: Literal[True] = True


class Security(Section):
    pii_redaction: Literal[True] = True
    allow_cloud_pii: Literal[False] = False
    store_raw_messages: Literal[False] = False
    store_customer_pii: Literal[False] = False
    external_telemetry: Literal[False] = False


class Evaluation(Section):
    enabled: bool = True
    dataset_path: Path = Path("evals/golden_dataset.json")
    pdf_dataset_path: Path = Path("evals/pdf_retrieval_golden_dataset.json")
    minimum_scenarios: int = Field(60, ge=60)
    recall_at_k_target: float = Field(0.90, ge=0.90, le=1)
    faithfulness_target: float = Field(0.95, ge=0.95, le=1)
    followup_accuracy_target: float = Field(0.95, ge=0.95, le=1)
    memory_accuracy_target: float = Field(0.95, ge=0.95, le=1)


class Observability(Section):
    log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR"] = "INFO"
    log_destination: Literal["console"] = "console"
    capture_latency: bool = True
    capture_token_usage: bool = True
    capture_raw_prompts: Literal[False] = False
    capture_raw_responses: Literal[False] = False


class Performance(Section):
    ingestion_target_seconds: float = Field(5, gt=0)
    response_target_seconds: float = Field(4, gt=0)
    retrieval_target_ms: float = Field(500, gt=0)
    memory_read_target_ms: float = Field(100, gt=0)
    memory_write_target_ms: float = Field(200, gt=0)


class MaaS(Section):
    base_url: str = "https://approved-maas.example/v1"
    verify_ssl: bool = True
    ca_bundle: Path | None = None
    connect_timeout_seconds: float = Field(5, gt=0, le=120)
    embedding_max_retries: int = Field(2, ge=0, le=5)
    retry_delay_cap_seconds: float = Field(2, gt=0, le=30)
    json_mode: bool = False
    send_temperature: bool = True
    chat_token_parameter: Literal["max_tokens", "max_completion_tokens"] = "max_tokens"

    @model_validator(mode="after")
    def safe_endpoint(self) -> Self:
        url = urlsplit(self.base_url)
        if (
            not url.hostname
            or url.scheme != "https"
            or any((url.username, url.password, url.query, url.fragment))
        ):
            raise ValueError("The MaaS base URL requires HTTPS without credentials or a query.")
        return self


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_nested_delimiter="__",
        hide_input_in_errors=True,
    )
    application: Application = Field(default_factory=Application)
    llm: LLM = Field(default_factory=LLM)
    embedding: Embedding = Field(default_factory=Embedding)
    vector_store: VectorStore = Field(default_factory=VectorStore)
    dataset: Dataset = Field(default_factory=Dataset)
    ingestion: IngestionSettings = Field(default_factory=IngestionSettings)
    customer: Customer = Field(default_factory=Customer)
    retrieval: Retrieval = Field(default_factory=Retrieval)
    context: Context = Field(default_factory=Context)
    memory: Memory = Field(default_factory=Memory)
    frontend: Frontend = Field(default_factory=Frontend)
    cli: CLI = Field(default_factory=CLI)
    guardrails: Guardrails = Field(default_factory=Guardrails)
    security: Security = Field(default_factory=Security)
    evaluation: Evaluation = Field(default_factory=Evaluation)
    observability: Observability = Field(default_factory=Observability)
    performance: Performance = Field(default_factory=Performance)
    maas: MaaS = Field(default_factory=MaaS)
    maas_api_key_source: Literal["env", "file"] = "env"
    maas_api_key_file: Path | None = None
    maas_api_key_reload_seconds: float = Field(30, gt=0, le=3600)
    maas_api_key_expected_ttl_seconds: float = Field(21600, gt=0)
    maas_api_key: SecretStr | None = Field(None, exclude=True)
    gemini_api_key: SecretStr | None = Field(None, exclude=True)
    openai_api_key: SecretStr | None = Field(None, exclude=True)

    @classmethod
    def settings_customise_sources(
        cls,
        settings_cls,
        init_settings,
        env_settings,
        dotenv_settings,
        file_secret_settings,
    ):
        try:
            yaml_values = YamlConfigSettingsSource(
                settings_cls,
                yaml_file=os.getenv("INSURANCE_CONFIG_FILE", "config/application.yaml"),
            )()
        except (YAMLError, UnicodeError, OSError):
            raise ValueError(
                "Could not read the application YAML. Check syntax and file access."
            ) from None
        application = yaml_values.get("application")
        llm = yaml_values.get("llm")
        training = (
            isinstance(application, dict)
            and application.get("environment") == "training"
            and isinstance(llm, dict)
            and llm.get("provider") == "maas"
        )

        def remove_nested(values, section, key):
            if isinstance(values.get(section), dict):
                values[section] = {k: v for k, v in values[section].items() if k != key}

        def external(source):
            values = dict(source())
            remove_nested(values, "llm", "api_key")
            if training:
                for key in tuple(values):
                    if key in {"llm", "embedding"} or key.startswith("maas_api_key"):
                        values.pop(key)
                remove_nested(values, "application", "environment")
            return values

        def configuration_file():
            values = {
                key: value
                for key, value in yaml_values.items()
                if key.lower() not in {"gemini_api_key", "openai_api_key", "maas_api_key"}
            }
            if not training:
                remove_nested(values, "llm", "api_key")
            return values

        return (
            init_settings,
            lambda: external(env_settings),
            lambda: external(dotenv_settings),
            configuration_file,
        )

    @property
    def training_maas(self) -> bool:
        return self.application.environment == "training" and self.llm.provider == "maas"

    @model_validator(mode="after")
    def check_pdf_paths(self) -> Self:
        if self.ingestion.source == "pdf" and (
            not self.dataset.path.is_file() or not self.ingestion.pdf_root.is_dir()
        ):
            raise ValueError("PDF mode requires a readable manifest and an existing PDF root.")
        return self

    @model_validator(mode="after")
    def check_maas_tls(self) -> Self:
        if not self.maas.verify_ssl:
            if not self.training_maas:
                raise ValueError(
                    "MaaS TLS verification can be disabled only in MaaS training mode."
                )
            if self.maas.ca_bundle is not None:
                raise ValueError("A MaaS CA bundle requires TLS verification.")
        return self

    @property
    def effective_maas_key_source(self) -> Literal["yaml", "env", "file"]:
        return "yaml" if self.training_maas else self.maas_api_key_source

    @property
    def maas_endpoint(self) -> str:
        if self.training_maas and "base_url" in self.llm.model_fields_set:
            return MaaS(base_url=self.llm.base_url).base_url
        return self.maas.base_url

    def check_llm(self) -> None:
        if not self.llm.model or not self.llm.model.strip():
            raise ValueError("Configure LLM__MODEL for the selected provider.")
        secret = {"gemini": self.gemini_api_key, "openai": self.openai_api_key}
        key = secret.get(self.llm.provider)
        if self.llm.provider in secret and (not key or not key.get_secret_value()):
            raise ValueError(f"Configure the API key for {self.llm.provider}.")
        if self.context.max_context_tokens <= self.llm.max_output_tokens + 256:
            raise ValueError("The context budget must reserve output capacity.")
