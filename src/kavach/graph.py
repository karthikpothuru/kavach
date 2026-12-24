"""Typed LangGraph entry points, checkpointed writes and isolated enquiry."""

import sqlite3
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import TypedDict
from weakref import finalize

from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph import END, START, StateGraph
from langgraph.runtime import Runtime

from insurance_poc.provider_metrics import record_retry
from kavach.domain import BusinessError
from kavach.routing import (
    AGENTS,
    READ_ONLY,
    Agent,
    Intent,
    Recommendation,
    TextRequest,
    authorize_recommendation,
    classify,
)


class Frame(TypedDict, total=False):
    thread_id: str
    event_id: str
    workflow_id: str
    version: int
    text: str
    catalogue_continuation: bool
    intent: Intent
    agent: Agent
    response: dict


Handler = Callable[[Frame], dict]
Advisor = Callable[[str], Recommendation]


@dataclass(frozen=True)
class Invocation:
    agent: Agent
    perform: Callable[[], dict]


def supervisor(state: Frame, advisor: Advisor | None, retries: int) -> Frame:
    text = state.get("text", "")
    local = classify(text) if text else Intent(state["intent"])
    if state.get("catalogue_continuation") and local in {
        Intent.CLARIFICATION,
        Intent.GENERAL_ENQUIRY,
    }:
        local = Intent.POLICY_SEARCH
    recommendation = None
    if advisor and text and local in READ_ONLY:
        for attempt in range(1 + retries):
            if attempt:
                record_retry(attempt)
            try:
                recommendation = Recommendation.model_validate(advisor(text))
                break
            except (ValueError, BusinessError):
                continue
    intent = authorize_recommendation(local, recommendation)
    return {"intent": intent, "agent": AGENTS[intent]}


def specialist(agent: Agent, handler: Handler):
    def process(state: Frame, runtime: Runtime[Invocation]) -> Frame:
        intent = Intent(state["intent"])
        if AGENTS[intent] != agent:
            raise BusinessError("TOOL_DENIED", "That operation cannot run in this agent.")
        if runtime.context is not None:
            if runtime.context.agent != agent:
                raise BusinessError("TOOL_DENIED", "This operation is unavailable to this agent.")
            return {"response": runtime.context.perform()}
        return {"response": handler(state)}

    graph = StateGraph(Frame, context_schema=Invocation)
    graph.add_node(f"{agent.value}_operation", process)
    graph.add_edge(START, f"{agent.value}_operation")
    graph.add_edge(f"{agent.value}_operation", END)
    return graph.compile()


class WorkflowGraphs:
    def __init__(
        self,
        checkpoint: Path,
        handlers: Mapping[Agent, Handler],
        *,
        advisor: Advisor | None = None,
        retries: int = 2,
        steps: int = 30,
        timeout: float = 180,
    ):
        checkpoint.parent.mkdir(parents=True, exist_ok=True)
        self.connection = sqlite3.connect(checkpoint, check_same_thread=False, timeout=5)
        self._close_connection = finalize(self, self.connection.close)
        self.saver = SqliteSaver(self.connection)
        self.saver.setup()
        self.steps = steps
        self.transaction = self._compile(handlers, advisor, retries, read_only=False)
        self.enquiry = self._compile(handlers, advisor, retries, read_only=True)
        self.dispatch = self._compile(handlers, advisor, retries, read_only=False, persist=False)
        self.transaction.step_timeout = timeout
        self.enquiry.step_timeout = timeout
        self.dispatch.step_timeout = timeout

    def _compile(self, handlers, advisor, retries, *, read_only, persist=True):
        def select(state: Frame) -> Frame:
            result = supervisor(state, advisor, retries)
            if read_only and result["intent"] not in READ_ONLY:
                raise BusinessError("READ_ONLY", "Only read-only enquiries are available here.")
            return result

        def unsupported(_state):
            return {"response": {"text": "Choose an available KAVACH action."}}

        graph = StateGraph(Frame, context_schema=Invocation)
        graph.add_node("supervisor", select)
        available = {Agent.ENQUIRY} if read_only else set(Agent) - {Agent.SUPERVISOR}
        destinations = {Agent.SUPERVISOR: "clarify"}
        graph.add_node("clarify", unsupported)
        graph.add_edge("clarify", END)
        for agent in sorted(available):
            handler = handlers.get(agent, unsupported_result)
            destinations[agent] = agent.value
            graph.add_node(agent.value, specialist(agent, handler))
            graph.add_edge(agent.value, END)
        graph.add_edge(START, "supervisor")
        graph.add_conditional_edges("supervisor", lambda state: state["agent"], destinations)
        return graph.compile(checkpointer=self.saver if persist and not read_only else None)

    def config(self, thread_id: str) -> dict:
        return {"configurable": {"thread_id": thread_id}, "recursion_limit": self.steps}

    def query(self, thread_id: str, event: TextRequest, *, continuation: bool = False) -> dict:
        frame = Frame(
            thread_id=thread_id,
            event_id=event.event_id,
            text=event.text,
            catalogue_continuation=continuation,
        )
        return self.enquiry.invoke(frame, self.config(thread_id))

    def close(self) -> None:
        self._close_connection()


def unsupported_result(_state: Frame) -> dict:
    return {"text": "This action is unavailable."}
