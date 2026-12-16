"""Shared service for the CLI, Streamlit and evaluation."""

import logging
import sqlite3
from collections import OrderedDict
from contextlib import suppress
from threading import RLock
from time import monotonic, perf_counter

from pydantic import BaseModel, ConfigDict, Field

from insurance_poc.conversation import COMMANDS, Intent, Session
from insurance_poc.customer import display_text
from insurance_poc.diagnostics import event, trace_turn
from insurance_poc.exceptions import ApplicationError, OwnershipError
from insurance_poc.guardrails import safe_profile_update
from insurance_poc.memory import Checkpoint
from insurance_poc.orchestrator import Orchestrator, Reply
from insurance_poc.providers.embeddings import close_embedding
from insurance_poc.rag.grounding import tokens

LOG = logging.getLogger(__name__)
PERSISTENCE_WARNING = "The latest discussion could not be saved."


class Message(BaseModel):
    model_config = ConfigDict(extra="forbid")
    session_id: str
    text: str = Field(repr=False)
    request_id: str | None = Field(None, max_length=128)


class ApplicationService:
    def __init__(
        self, settings, ingestion, embedding, model, memory, ownership, orchestrator: Orchestrator
    ):
        self.settings = settings
        self.ingestion = ingestion
        self.embedding = embedding
        self.model = model
        self.memory = memory
        self.ownership = ownership
        self.orchestrator = orchestrator
        self.session: Session | None = None
        self.session_handle: str | None = None
        self.last_activity = 0.0
        self.lock = RLock()
        self.responses: OrderedDict[tuple[str, str], Reply] = OrderedDict()
        self.closed = False

    def create_session(self) -> str:
        with self.lock:
            if self.closed:
                raise ApplicationError("The application has closed.")
            if not self.ingestion.report.ready:
                raise ApplicationError("The policy index is not ready.")
            if self.session:
                if monotonic() - self.last_activity < 1800:
                    raise OwnershipError("The local insurance profile is already in use.")
                self._end_locked(self.session, save=False)
            self.ownership.acquire()
            try:
                self.session = Session(self.memory.start())
            except BaseException:
                self.ownership.release()
                raise
            self.last_activity = monotonic()
            self.session_handle = self.session.ticket.session_id
            return self.session_handle

    def _owned(self, session_id: str) -> Session:
        if self.session is None or self.session_handle != session_id:
            raise OwnershipError("This conversation has ended. Start a new session.")
        return self.session

    def get_session_status(self, session_id: str) -> dict:
        with self.lock:
            s = self._owned(session_id)
            return {
                "ready": self.ingestion.report.ready,
                "indexed": self.ingestion.report.indexed_count,
                "policies": len(self.ingestion.policies),
                "vector": self.ingestion.report.vector_provider,
                "embedding": self.embedding.provider,
                "llm": self.model.provider,
                "model": self.model.model_name,
                "onboarding_complete": not s.profile.missing,
                "persistent_memory": self.settings.memory.long_term.enabled
                and self.settings.memory.long_term.provider == "sqlite",
            }

    def process_message(self, request: Message) -> Reply:
        with self.lock, trace_turn():
            key = (request.session_id, request.request_id) if request.request_id else None
            if key and key in self.responses:
                return self.responses[key].model_copy(deep=True)
            session = self._owned(request.session_id)
            event(
                "turn_start",
                provider=self.model.provider,
                model=self.model.model_name,
                pending=bool(session.clarification),
                confirmed=bool(session.requirements),
                onboarded=not session.profile.missing,
                displayed=len(session.shown),
            )
            names = (session.profile.first_name, session.profile.last_name)
            self.last_activity = monotonic()
            start = perf_counter()
            try:
                reply = self._process(session, request.text)
            except (ApplicationError, sqlite3.Error, OSError):
                LOG.warning("application_error category=operation")
                reply = self._reply(
                    "The operation could not complete. Please try again.", Intent.OUT_OF_SCOPE
                )
            if len(request.text) > self.settings.context.max_input_characters:
                reply.user_display_text = "[Message too long to display]"
            else:
                reply.user_display_text = display_text(
                    request.text,
                    names,
                    profile_input=reply.intent
                    in {Intent.CUSTOMER_ONBOARDING, Intent.CUSTOMER_PROFILE_UPDATE}
                    or safe_profile_update(request.text)
                    or (session.profile.missing and reply.intent == Intent.OUT_OF_SCOPE),
                )
            if key:
                self.responses[key] = reply.model_copy(deep=True)
                if len(self.responses) > 64:
                    self.responses.popitem(last=False)
            LOG.info(
                "turn session=%s intent=%s latency_ms=%.2f",
                request.session_id,
                reply.intent,
                (perf_counter() - start) * 1000,
            )
            active = self.session
            event(
                "turn_end",
                intent=reply.intent.value,
                pending=bool(active and active.clarification),
                confirmed=bool(active and active.requirements),
                returned_policies=len(reply.policy_ids),
            )
            return reply

    def _process(self, session: Session, text: str) -> Reply:
        if error := self.orchestrator.validate_input(text):
            event("routing", decision="input_rejected", retrieval="suppressed")
            return error
        command = text.strip().casefold().lstrip("/")
        if command in COMMANDS:
            event("routing", decision="explicit_command", selected=COMMANDS[command].value)
        if (
            command in {"confirm clear memory", "yes, clear memory"}
            and session.confirmation == "clear"
        ):
            self.clear_memory(self.session_handle)
            return self._reply(
                "Saved insurance memory was deleted. Please complete onboarding again.",
                Intent.CLEAR_MEMORY,
            )
        if command in {"confirm resume", "yes, resume"} and session.confirmation == "resume":
            return self._accept_history(session)
        session.confirmation = None
        session.pending_history = None
        if command == "status":
            state = self.get_session_status(self.session_handle)
            count = f"{state['policies']} indexed policies"
            if self.settings.ingestion.source == "pdf":
                count += f" / {state['indexed']} PDF chunks"
            return self._reply(
                f"Ready | {count} | {state['vector']} | "
                f"LLM {state['llm']} ({state['model']}) | embeddings {state['embedding']} | "
                f"persistent memory {'on' if state['persistent_memory'] else 'off'}.",
                Intent.STATUS,
            )
        if command == "clear memory":
            session.confirmation = "clear"
            return self._reply(
                "Type confirm clear memory to delete saved insurance memory.", Intent.CLEAR_MEMORY
            )
        if command == "resume" and not session.profile.missing:
            return self.resume_memory(self.session_handle)
        if command in {"exit", "quit"}:
            saved = self.end_session(self.session_handle)
            return Reply(
                text="Session ended." if saved else f"Session ended. {PERSISTENCE_WARNING}",
                intent=Intent.EXIT,
                session_ended=True,
            )
        if command in {"reset", "new chat"}:
            is_reset = command == "reset"
            saved = self.reset_session(self.session_handle, keep_identity=not is_reset)
            text = (
                "Please complete onboarding again."
                if is_reset
                else "New insurance conversation started."
            )
            if not saved:
                text += " " + PERSISTENCE_WARNING
            return self._reply(text, Intent.RESET_SESSION if is_reset else Intent.NEW_CONVERSATION)
        reply = self.orchestrator.handle(text, session)
        if (
            session.clarification is None
            and reply.intent
            in {
                Intent.NEW_POLICY_SEARCH,
                Intent.MODIFY_POLICY_SEARCH,
                Intent.POLICY_COMPARISON,
                Intent.POLICY_FOLLOW_UP,
                Intent.GENERAL_INSURANCE_QUESTION,
            }
            and not session.profile.missing
            and session.profile.country == self.settings.customer.supported_country
        ):
            self._complete_turn(session, reply)
        return reply

    @staticmethod
    def _reply(text: str, intent: Intent) -> Reply:
        return Reply(text=text, intent=intent)

    def _complete_turn(self, session: Session, reply: Reply) -> None:
        session.turns += 1
        session.intent = reply.intent
        state = f"{reply.intent.value}: {','.join(reply.policy_ids)}"
        if session.requirements:
            state += f" {session.requirements.semantic_query()}"
        session.recent.append(state)
        session.pending.append(state)
        cap = max(1, self.settings.memory.short_term.max_history_messages // 2)
        session.recent = session.recent[-cap:]
        settings = self.settings.memory.summarization
        if not self.settings.memory.long_term.enabled or not settings.enabled:
            session.pending.clear()
            return
        last_turn = session.checkpoint.turn if session.checkpoint else 0
        exceeded = tokens("\n".join(session.pending)) >= settings.trigger_token_count
        if session.turns - last_turn >= settings.trigger_turn_count or exceeded:
            if not self._summarize(session) and (len(session.pending) >= cap or exceeded):
                reply.text += (
                    f"\n\n{PERSISTENCE_WARNING} Older unsaved turn context may be dropped."
                )
                session.pending = session.pending[-max(1, cap - 1) :]
                while (
                    len(session.pending) > 1
                    and tokens("\n".join(session.pending)) > settings.trigger_token_count
                ):
                    session.pending.pop(0)

    def _summarize(self, session: Session) -> bool:
        if not (
            self.settings.memory.long_term.enabled and self.settings.memory.summarization.enabled
        ):
            return True
        if not session.pending or (session.checkpoint and session.checkpoint.turn == session.turns):
            return True
        start = perf_counter()
        stage = "validation"
        try:
            summary = self.orchestrator.summary(session)
            if (
                tokens(summary.model_dump_json())
                > self.settings.memory.long_term.max_summary_tokens
            ):
                event("checkpoint", validation="size_exceeded", commit="suppressed")
                return False
            checkpoint = Checkpoint(
                summary,
                session.turns,
                session.checkpoint.version + 1 if session.checkpoint else 1,
                self.ingestion.report.fingerprint,
            )
            write_start = perf_counter()
            stage = "commit"
            saved = self.memory.save(session.ticket, checkpoint)
            event("checkpoint", validation="accepted", commit="committed" if saved else "rejected")
            LOG.info("memory_write latency_ms=%.2f", (perf_counter() - write_start) * 1000)
            if saved:
                session.checkpoint = checkpoint
                session.pending.clear()
            return saved
        except (ApplicationError, ValueError, sqlite3.Error, OSError):
            LOG.warning("guardrail category=memory")
            event(
                "checkpoint",
                validation="rejected" if stage == "validation" else "accepted",
                commit="suppressed" if stage == "validation" else "failed",
            )
            return False
        finally:
            LOG.info("summarization latency_ms=%.2f", (perf_counter() - start) * 1000)

    def resume_memory(self, session_id: str) -> Reply:
        with self.lock:
            session = self._owned(session_id)
            if session.profile.missing:
                return self._reply(
                    "Complete onboarding before resuming memory.", Intent.RESUME_MEMORY
                )
            start = perf_counter()
            checkpoint = self.memory.latest(session.ticket.session_id)
            LOG.info("memory_read latency_ms=%.2f", (perf_counter() - start) * 1000)
            if checkpoint is None:
                return self._reply(
                    "There is no saved insurance discussion to resume.", Intent.RESUME_MEMORY
                )
            session.pending_history = checkpoint
            session.confirmation = "resume"
            return self._reply(
                f"{checkpoint.summary.display()} Type confirm resume to apply these preferences.",
                Intent.RESUME_MEMORY,
            )

    def _accept_history(self, session: Session) -> Reply:
        checkpoint = session.pending_history
        session.confirmation = None
        session.pending_history = None
        if checkpoint is None:
            return self._reply("There is no pending discussion to resume.", Intent.RESUME_MEMORY)
        session.historical = checkpoint
        session.clarification = None
        identifiers = checkpoint.summary.policy_ids
        docs = [self.orchestrator.documents[key] for key in identifiers
                if key in self.orchestrator.documents]
        text = (
            "Previous insurance preferences recalled. Current search preferences take precedence."
        )
        if session.requirements is None:
            session.requirements = checkpoint.summary.preferences
            if not session.shown:
                session.shown = tuple(doc.id for doc in docs)
                if session.shown:
                    text += " Previously displayed policies: " + ", ".join(session.shown) + "."
        if len(docs) != len(identifiers):
            text += " Some previously referenced policies are unavailable. Ask for a fresh search."
        return self._reply(text, Intent.RESUME_MEMORY)

    def reset_session(self, session_id: str, *, keep_identity: bool = False) -> bool:
        with self.lock:
            session = self._owned(session_id)
            save = keep_identity and self.settings.memory.summarization.summarize_on_session_end
            success = self._summarize(session) if save else True
            self.memory.end(session.ticket)
            ticket = self.memory.start()
            self._clear_cached(session_id)
            self.session = Session(ticket)
            if keep_identity:
                self.session.profile = session.profile
            # The logical conversation changes while the adapter keeps the existing public ID.
            return success

    def clear_memory(self, session_id: str) -> None:
        with self.lock:
            session = self._owned(session_id)
            if session.confirmation != "clear":
                raise ApplicationError("Memory deletion requires confirmation.")
            self.memory.clear()
            self._clear_cached(session_id)
            self.session = Session(self.memory.start())

    def _clear_cached(self, session_id: str) -> None:
        for key in list(self.responses):
            if key[0] == session_id:
                self.responses.pop(key)

    def _end_locked(self, session: Session, *, save: bool) -> bool:
        success = self._summarize(session) if save else True
        try:
            self.memory.end(session.ticket)
        finally:
            self.session = None
            self._clear_cached(self.session_handle)
            self.session_handle = None
            self.ownership.release()
        return success

    def end_session(self, session_id: str) -> bool:
        with self.lock:
            return self._end_locked(
                self._owned(session_id),
                save=self.settings.memory.summarization.summarize_on_session_end,
            )

    def close_application(self) -> None:
        with self.lock:
            if self.closed:
                return
            self.closed = True
            if self.session:
                with suppress(ApplicationError, sqlite3.Error, OSError):
                    self._end_locked(
                        self.session,
                        save=self.settings.memory.summarization.summarize_on_session_end,
                    )
            self.responses.clear()
            for close in (self.memory.close, self.ingestion.close, self.model.close):
                with suppress(Exception):
                    close()
            close_embedding(self.embedding)
