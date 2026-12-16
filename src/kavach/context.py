"""Budgeted, provenance-aware context for provider requests."""

from enum import StrEnum

from insurance_poc.guardrails import trusted_source_text
from kavach.domain import BusinessError, Contract
from kavach.routing import Agent


class SourceKind(StrEnum):
    AUTHORITY = "authority"
    PROCEDURE = "procedure"
    MEMORY = "memory"
    EVIDENCE = "evidence"


class ContextSource(Contract):
    kind: SourceKind
    provenance: str
    text: str


class AgentContext(Contract):
    agent: Agent
    sources: tuple[ContextSource, ...]
    estimated_tokens: int
    used_provider_tokens: int | None = None


BUDGET = {
    Agent.SUPERVISOR: (1600, 256),
    Agent.ENQUIRY: (6000, 1024),
    Agent.PROPOSAL: (2000, 512),
    Agent.UNDERWRITING: (2000, 512),
    Agent.PURCHASE: (1200, 256),
    Agent.ISSUANCE: (1600, 512),
}


def estimate(text: str) -> int:
    return len(text.encode("utf-8"))


def assemble(
    agent: Agent,
    contract: str,
    authority: ContextSource,
    request: str,
    *,
    procedures: tuple[ContextSource, ...] = (),
    memory: tuple[ContextSource, ...] = (),
    evidence: tuple[ContextSource, ...] = (),
) -> AgentContext:
    limit, reserve = BUDGET[agent]
    required = (
        ContextSource(kind=SourceKind.PROCEDURE, provenance="agent-contract", text=contract),
        authority,
    )
    prompt = ContextSource(kind=SourceKind.AUTHORITY, provenance="current-request", text=request)
    if authority.kind != SourceKind.AUTHORITY or any(
        not trusted_source_text(source.text) for source in (*required, prompt)
    ):
        raise BusinessError("UNSAFE_CONTEXT", "Provider context contains unapproved material.")
    used = sum(estimate(source.text) for source in (*required, prompt))
    if used > limit - reserve:
        raise BusinessError("CONTEXT_BUDGET", "The current request exceeds the available context.")
    groups = (
        (SourceKind.PROCEDURE, procedures),
        (SourceKind.EVIDENCE, evidence),
        (SourceKind.MEMORY, memory),
    )
    chosen = {kind: [] for kind, _ in groups}
    for kind, available in groups:
        for source in available:
            cost = estimate(source.text)
            if (
                source.kind == kind
                and used + cost <= limit - reserve
                and trusted_source_text(source.text)
            ):
                chosen[kind].append(source)
                used += cost
    return AgentContext(
        agent=agent,
        estimated_tokens=used,
        sources=(
            *required,
            *chosen[SourceKind.PROCEDURE],
            *chosen[SourceKind.MEMORY],
            *chosen[SourceKind.EVIDENCE],
            prompt,
        ),
    )
