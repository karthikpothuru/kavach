"""Split policy evidence using deterministic character offsets."""

from collections.abc import Callable, Iterator

from langchain_core.documents import Document

from insurance_poc.config import Chunking
from insurance_poc.exceptions import DatasetError
from insurance_poc.rag.policy_pdf import PolicyPDF

SEPARATORS = ("\n\n", "\n", ". ", " ")
# A conservative byte cap for models without an exposed tokenizer.
UNKNOWN_MODEL_BYTES = 1000
SCHEMA_VERSION = 1


def split_spans(
    text: str, config: Chunking, fits: Callable[[str], bool]
) -> Iterator[tuple[int, int]]:
    start = 0
    while start < len(text):
        end = min(start + config.chunk_size, len(text))
        if not fits(text[start:end]):
            low, high = start, end
            while low + 1 < high:
                middle = (low + high) // 2
                if fits(text[start:middle]):
                    low = middle
                else:
                    high = middle
            end = low
        if end <= start:
            raise DatasetError("The embedding input limit cannot fit PDF evidence.")
        if end < len(text):
            # Prefer paragraph, line, sentence or word boundaries in that order,
            # keeping at least half the available span before falling back to characters.
            for separator in SEPARATORS:
                boundary = text.rfind(separator, (start + end) // 2, end)
                if boundary != -1 and fits(text[start : boundary + len(separator)]):
                    end = boundary + len(separator)
                    break
        if text[start:end].strip():
            yield start, end
        if end == len(text):
            break
        start = end - min(config.chunk_overlap, (end - start) // 2)


def build_chunks(
    policy: Document, pdf: PolicyPDF, config: Chunking, embedding
) -> Iterator[Document]:
    identity = f"{policy.id} | UIN {policy.metadata['uin']}\n"
    fits_embedding = getattr(
        embedding, "fits_input", lambda text: len(text.encode("utf-8")) <= UNKNOWN_MODEL_BYTES
    )
    if config.strategy == "section":
        groups = ((section.number, section.title, section.blocks) for section in pdf.sections)
    else:
        groups = ((0, "", ((page, text),)) for page, text in enumerate(pdf.pages, 1))

    index = 0
    for number, title, blocks in groups:
        prefix = identity + (f"{number}. {title}\n" if title else "")
        texts = []
        ranges = []
        offset = 0
        for page, text in blocks:
            texts.append(text)
            ranges.append((offset, offset + len(text), page))
            offset += len(text) + 1
        text = "\n".join(texts)
        for part, (start, end) in enumerate(
            split_spans(text, config, lambda content: fits_embedding(prefix + content)), 1
        ):
            index += 1
            pages = [page for left, right, page in ranges if left < end and right > start]
            suffix = f"SEC-{number:03}-{part:03}" if number else f"REC-{index:04}"
            chunk_id = f"{policy.id}-{suffix}"
            yield Document(
                id=chunk_id,
                page_content=prefix + text[start:end].strip(),
                metadata={
                    **policy.metadata,
                    "chunk_id": chunk_id,
                    "chunk_index": index,
                    "chunk_strategy": config.strategy,
                    "section_number": number,
                    "section_name": title,
                    "source_file": pdf.source_file,
                    "page_start": pages[0],
                    "page_end": pages[-1],
                    "prefix_length": len(prefix),
                },
            )
