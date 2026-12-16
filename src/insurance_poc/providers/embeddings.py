"""Production embedding adapters and deterministic offline embeddings."""

import hashlib
import os
import re
from concurrent.futures import ThreadPoolExecutor, TimeoutError
from contextlib import suppress
from typing import Protocol

import numpy as np

from insurance_poc.config import Embedding, Settings
from insurance_poc.exceptions import ProviderError


class EmbeddingProvider(Protocol):
    provider: str
    model: str

    def embed_documents(self, texts: list[str]) -> list[list[float]]: ...
    def embed_query(self, text: str) -> list[float]: ...
    def close(self) -> None: ...


class HuggingFace:
    provider = "huggingface"

    def __init__(self, config: Embedding):
        os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
        from sentence_transformers import SentenceTransformer

        self.model = config.model
        self.batch_size = config.batch_size
        self.timeout = config.timeout_seconds
        self.worker = ThreadPoolExecutor(max_workers=1, thread_name_prefix="local-embedding")
        try:
            self.encoder = self._call(
                SentenceTransformer,
                self.model,
                device=None if config.device == "auto" else config.device,
                trust_remote_code=False,
                local_files_only=True,
            )
        except Exception:
            self.close()
            raise

    def _call(self, operation, *args, **kwargs):
        if self.worker is None:
            raise ProviderError("The local embedding provider is closed.")
        try:
            return self.worker.submit(operation, *args, **kwargs).result(timeout=self.timeout)
        except TimeoutError:
            self.close()
            raise ProviderError("The local embedding operation timed out.") from None

    def fits_input(self, text: str) -> bool:
        if self.encoder is None:
            raise ProviderError("The local embedding provider is closed.")
        return len(self.encoder.tokenizer.encode(text, truncation=False, verbose=False)) <= (
            self.encoder.max_seq_length
        )

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        if self.encoder is None:
            raise ProviderError("The local embedding provider is closed.")
        return self._call(
            self.encoder.encode,
            texts,
            batch_size=self.batch_size,
            normalize_embeddings=True,
            show_progress_bar=False,
        ).tolist()

    def embed_query(self, text: str) -> list[float]:
        return self.embed_documents([text])[0]

    def close(self) -> None:
        if self.worker is not None:
            self.worker.shutdown(wait=False, cancel_futures=True)
            self.worker = None
        self.encoder = None


class OllamaEmbedding:
    provider = "ollama"

    def __init__(self, config: Embedding):
        from langchain_ollama import OllamaEmbeddings

        self.model = config.model
        self.client = OllamaEmbeddings(
            model=self.model,
            base_url=config.base_url,
            client_kwargs={"timeout": config.timeout_seconds},
        )

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return self.client.embed_documents(texts)

    def embed_query(self, text: str) -> list[float]:
        return self.client.embed_query(text)

    def close(self) -> None:
        self.client = None


class OfflineEmbedding:
    """Token hashing for integration evidence, separate from model quality."""

    provider = "offline"
    model = "sha256-bag-of-words-v1"

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self.embed_query(text) for text in texts]

    def embed_query(self, text: str) -> list[float]:
        vector = [0.0] * 256
        for token in re.findall(r"\w+", text.casefold()) or ["empty"]:
            bucket = hashlib.sha256(token.encode()).digest()[0]
            vector[bucket] += 1
        return vector

    def close(self) -> None:
        pass


def create_embedding(config: Embedding, *, settings: Settings | None = None) -> EmbeddingProvider:
    if config.provider == "maas":
        from insurance_poc.providers.maas import MaaSEmbedding

        effective = (settings or Settings()).model_copy(update={"embedding": config})
        return MaaSEmbedding(effective)
    try:
        factory = {"huggingface": HuggingFace, "ollama": OllamaEmbedding}[config.provider]
        return factory(config)
    except Exception:
        raise ProviderError(
            "Embedding initialization failed. Check the configured local model."
        ) from None


def unit_vectors(vectors, dimension: int | None = None) -> np.ndarray:
    try:
        matrix = np.asarray(vectors, dtype=np.float32)
    except (TypeError, ValueError, OverflowError):
        raise ProviderError("Invalid embedding matrix.") from None
    if matrix.ndim != 2 or not matrix.shape[0] or not matrix.shape[1]:
        raise ProviderError("Embedding vectors are missing or malformed.")
    if dimension is not None and matrix.shape[1] != dimension:
        raise ProviderError("Actual embedding dimension does not match configuration.")
    norms = np.linalg.norm(matrix.astype(np.float64), axis=1)
    if not np.isfinite(norms).all() or (norms == 0).any():
        raise ProviderError("Embedding vectors must be finite and nonzero.")
    return np.ascontiguousarray(matrix / norms[:, None], dtype=np.float32)


def close_embedding(provider: EmbeddingProvider) -> None:
    with suppress(Exception):
        provider.close()
