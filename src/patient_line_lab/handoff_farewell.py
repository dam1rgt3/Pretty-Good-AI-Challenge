"""Offer exact spoken sign-offs for the close reviewer to check against the office's answer."""
from contextlib import closing
import random
import re
import sqlite3
from typing import get_args

from .close_prefetch import HandoffFarewell


# Vary wording within an outcome. Only the reviewer, using the actual exchange,
# can choose which outcome applies. The scenario ID plays no part.
PHRASINGS = {
    "neutral": get_args(HandoffFarewell),
    "keep_item": (
        "I'll hang on to this one for now. Thanks for checking.",
        "Okay, I'll keep the one I have. Thanks for your help.",
    ),
    "wait_before_trip": (
        "That saves me a trip. I'll wait for the call. Thanks.",
        "I'll wait for the call before I head over. Thanks for letting me know.",
    ),
    "checked_request": (
        "Thanks for checking what's in the request. That's what I needed.",
        "That answers my question about the request. Thanks for looking it up.",
    ),
    "staff_will_call": (
        "Okay, I'll look out for their call. Thanks.",
        "Thanks for letting me know. I'll watch for that call.",
    ),
    "office_limit": (
        "Thanks for checking anyway. Take care.",
        "I understand. Thanks for walking me through it.",
    ),
}


def farewell_options(history_path=None):
    previous = {}
    if history_path is not None and history_path.is_file():
        try:
            with closing(sqlite3.connect(history_path, timeout=.1)) as db:
                previous = dict(db.execute("SELECT kind, line FROM farewells"))
        except sqlite3.Error:
            pass  # Optional local wording history must not block a conversation.
    return {kind: random.choice([line for line in lines if line != previous.get(kind)])
            for kind, lines in PHRASINGS.items()}


def remember_spoken_farewell(path, kind, line):
    """Remember only the wording, after uninterrupted playout. No patient data."""
    if line not in PHRASINGS.get(kind, ()):
        return
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        with closing(sqlite3.connect(path, timeout=.1)) as db, db:
            db.execute("CREATE TABLE IF NOT EXISTS farewells (kind TEXT PRIMARY KEY, line TEXT NOT NULL)")
            db.execute("INSERT OR REPLACE INTO farewells VALUES (?, ?)", (kind, line))
    except (OSError, sqlite3.Error):
        pass


def grounded_farewell(evidence, turns, options):
    """Use only wording sent to the reviewer and grounded in the final office exchange."""
    kind = evidence.farewell_kind
    if kind == "neutral" or kind not in options or evidence.status in {"open", "not_applicable", "office_ended_call"}:
        return ""
    quote = evidence.office_quote.strip()
    if not quote:
        return ""
    for turn in reversed(turns):
        if turn["speaker"] != "office" or turn.get("interrupted"):
            return ""
        if quote in turn["text"]:
            break
    else:
        return ""
    if kind == "office_limit":
        return options[kind] if evidence.status in {"office_limit", "asked_once_and_referred"} else ""
    if kind == "checked_request":
        return options[kind] if evidence.status == "office_answered" else ""
    # An imperative or callback mentioned inside a denial or a hypothetical
    # must never be turned into a patient commitment.
    cited_turn = turn["text"].replace("’", "'")
    if re.search(r"\b(?:not|never|unless|if|cannot|can't|don't|won't|shouldn't)\b", cited_turn, re.I):
        return ""
    cues = {
        "keep_item": r"\b(?:keep|hold on to|hang on to|retain) (?:the|that|this|it|your|what)\b",
        "wait_before_trip": r"\b(?:wait|hold off)\b",
        "staff_will_call": r"\b(?:(?:will|'ll)\s+(?:call|contact|reach)|hear from|expect (?:a|our|their) call)\b",
    }
    if not re.search(cues[kind], cited_turn, re.I):
        return ""
    if kind == "wait_before_trip":
        if not (re.search(r"\b(?:call|hear|contact)\b", cited_turn, re.I) and
                re.search(r"\b(?:trip|come|coming|drive|driving|head|visit|stop|stopping)\b", cited_turn, re.I)):
            return ""
    return options[kind]
