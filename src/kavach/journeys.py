"""Recognize explicit new searches and open an independent owned conversation."""

import re

from insurance_poc.rag.requirements import policy_types
from kavach.actions import CommandInput
from kavach.domain import BusinessError, State
from kavach.issuance import ISSUED_REFERENCE, ISSUED_REQUEST
from kavach.needs import PROFILE_REQUEST
from kavach.repository import unique_id

EXPLORE = re.compile(
    r"\s*(?:please\s+)?(?:(?:i (?:want|would like) to|can i|let me)\s+)?"
    r"(?:explore|start|search for|look for|find|buy|purchase)\s+(?:another|a new|a second|other)\s+"
    r"(?:insurance\s+)?(?:policy|policies|plan|journey)\s*[?.!]?\s*",
    re.I,
)
SEARCH_VERB = re.compile(
    r"^\s*(?:please\s+)?(?:(?:i am|i'm)\s+)?"
    r"(?:look(?:ing)? for|find|show|search(?: for)?|list|recommend|suggest|compare)\b",
    re.I,
)
OFFER = re.compile(r"\b(?:insurance|polic(?:y|ies)|plans?|(?:new|other) coverage)\b", re.I)
MIXED = re.compile(
    r"\b(?:my|this|current|existing|issued|first)\s+(?:\w+\s+)?"
    r"(?:policy|certificate|premium|coverage|plan)\b|\b(?:the\s+)?(?:policy|certificate)\s+"
    r"(?:i|we)\s+(?:bought|purchased|have)\b",
    re.I,
)


def is_mixed_policy_request(text):
    new = re.search(
        r"\b(?:new|another|different|other|second)\s+(?:insurance\s+)?(?:policy|plan|coverage)\b",
        text,
        re.I,
    )
    return bool(
        new and SEARCH_VERB.match(text) and (ISSUED_REFERENCE.search(text) or MIXED.search(text))
    )


def is_new_policy_request(text):
    if ISSUED_REFERENCE.search(text) or ISSUED_REQUEST.search(text):
        return False
    if EXPLORE.fullmatch(text) or PROFILE_REQUEST.fullmatch(text):
        return True
    return bool(
        SEARCH_VERB.match(text)
        and not MIXED.search(text)
        and (OFFER.search(text) or policy_types(text))
    )


def open_policy_journey(actions, token, thread, event_id, payload):
    def create(database, owner):
        profile = actions.repository.registered_profile(database, thread, owner)
        current = database.execute(
            "SELECT status,customer_id FROM workflows WHERE thread_id=? ORDER BY rowid DESC LIMIT 1",
            (thread,),
        ).fetchone()
        if (
            profile is None
            or current is None
            or current["status"] != State.ISSUED
            or current["customer_id"] != profile["id"]
        ):
            raise BusinessError(
                "JOURNEY_UNAVAILABLE", "Explore another policy from an issued journey."
            )
        target = unique_id()
        database.execute("INSERT INTO threads VALUES (?, ?)", (target, owner))
        database.execute("INSERT INTO thread_profiles VALUES (?, ?)", (target, profile["id"]))
        return {"target_thread": target}

    command = CommandInput(id=event_id, thread_id=thread)
    return actions.execute(token, command, "explore_policy", payload, create)["target_thread"]
