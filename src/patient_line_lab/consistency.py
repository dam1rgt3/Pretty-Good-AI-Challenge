"""A per-call ledger of grounded constraints, agreements and office claims."""
from dataclasses import dataclass
from datetime import date, time
import re
from difflib import SequenceMatcher
from typing import Literal

Field = Literal["appointment_date", "appointment_time", "location", "provider",
                "patient_name", "medication", "pharmacy", "insurance_plan",
                "requested_action", "other"]
Operation = Literal["require", "offer", "confirm", "state"]
OfficeOperation = Literal["existing_booking", "offer", "confirm", "state", "question"]
Relation = Literal["equals", "between_dates", "after_time"]

_HOURS = "one two three four five six seven eight nine ten eleven twelve".split()
_CLOCK = re.compile(r"\b(1[0-2]|[1-9]|" + "|".join(_HOURS) +
                    r")(?::([0-5]\d)|\s+(fifteen|thirty|forty-five))?\s*([ap])\.?m\.?\b", re.I)


def offered_at_cutoff(turns, office_text):
    """Catch a precisely stated cutoff even when the model skips the time tool."""
    limits = []
    offers = []
    def minutes(m):
        hour, minute, spoken_minute, half = m.groups()
        hour = int(hour) if hour.isdigit() else _HOURS.index(hour.lower()) + 1
        return ((hour % 12) + 12 * (half.lower() == "p")) * 60 + int(
            minute or {"fifteen":15, "thirty":30, "forty-five":45}.get((spoken_minute or "").lower(), 0))
    for t in turns:
        if t["speaker"] == "patient":
            for m in _CLOCK.finditer(t["text"]):
                if re.search(r"\bafter\s*$", t["text"][:m.start()], re.I):
                    limits.append(minutes(m))
    if limits and re.search(r"\b(opening|appointment|slot|available|book)\b", office_text, re.I) and not re.search(
        r"\b(no|unavailable|not available|cannot|can't)\b", office_text, re.I
    ):
        for m in _CLOCK.finditer(office_text):
            if not re.search(r"\b(after|before|until|by)\s*$", office_text[:m.start()], re.I):
                offers.append(minutes(m))
    return bool(offers and max(offers) <= limits[-1])


def appointment_action(text):
    for pattern, action in ((r"\b(cancel(?:l?ed|lation|ing)?|cancelled)\b", "cancel"),
                            (r"\b(reschedul\w*|mov(?:e|ed|ing)|change the appointment)\b", "move"),
                            (r"\b(book(?:ed|ing)?|schedul\w*)\b", "book")):
        if re.search(pattern, text, re.I):
            return action
    return None


def claim_context(field, operation, quote):
    """Avoid comparing the source record or an office question to a requested change."""
    if operation == "existing_booking":
        return "existing_booking_readback"
    if operation == "question":
        return "question_only"
    if field in ("appointment_date", "appointment_time") and re.search(
        r"\b(already have|you have an appointment scheduled|appointment on file|"
        r"currently (?:booked|scheduled))\b", quote, re.I
    ):
        return "existing_booking_readback"
    if field == "requested_action" and quote.strip().endswith("?") and not re.search(
        r"\b(has been|was|successfully|I've|I have)\s+(moved|rescheduled|booked|cancelled|canceled)", quote, re.I
    ):
        return "question_only"
    return None


@dataclass(frozen=True)
class Fact:
    value: str
    relation: Relation
    turn: int
    quote: str


def compatible(reference: Fact, value: str) -> bool:
    if reference.relation == "between_dates":
        first, last = reference.value.split("/")
        return date.fromisoformat(first) <= date.fromisoformat(value) <= date.fromisoformat(last)
    if reference.relation == "after_time":
        return time.fromisoformat(value) > time.fromisoformat(reference.value)
    return reference.value.casefold() == value.casefold()


class ConsistencyEngine:
    def __init__(self):
        self.patient = {}
        self.office = {}
        self.open_questions = {}

    def observe(self, turns, field: Field, subject: str, operation: Operation,
                relation: Relation, value: str, turn_index: int, quote: str):
        """Use separate subjects for separate appointments, medications or offices."""
        patient_fact = operation == "require"
        speaker = "patient" if patient_fact else "office"
        key = (subject.strip().casefold(), field)
        if not (0 <= turn_index < len(turns) and quote.strip() and value.strip() and key[0]
                and turns[turn_index]["speaker"] == speaker
                and quote in turns[turn_index]["text"] and not turns[turn_index].get("interrupted")):
            return {"status": "insufficient_evidence"}
        if not patient_fact and turn_index != len(turns) - 1:
            return {"status": "stale_office_claim"}
        fact = Fact(value.strip(), relation, turn_index, quote)
        if field == "requested_action":
            action = appointment_action(value)
            if not action:
                return {"status": "action_unclear"}
            fact = Fact(action, relation, turn_index, quote)
        if patient_fact:
            spoken = turns[turn_index]["text"].casefold()
            if field == "appointment_date" and not re.search(
                r"\b(today|tomorrow|week|month|mon(day)?|tue(sday)?|wed(nesday)?|thu(rsday)?|fri(day)?|"
                r"sat(urday)?|sun(day)?|january|february|march|april|may|june|july|august|september|"
                r"october|november|december|first|second|third|fourth|fifth|sixth|seventh|eighth|"
                r"ninth|tenth|eleventh|twelfth|\w+teenth|twentieth|thirtieth)\b|\d", quote, re.I
            ):
                return {"status": "date_not_grounded"}
            if field == "provider" and re.search(r"\bany (?:available )?provider\b|\bno (?:provider )?preference\b", spoken):
                self.patient.pop(key, None)
                return {"status": "flexible_preference"}
            if field == "appointment_time" and re.search(r"\bprefer(?:ably)?\b[^.!?]*\b(morning|afternoon|evening)\b", spoken):
                return {"status": "flexible_preference"}
        try:
            if relation != "equals":
                if not patient_fact:
                    return {"status": "invalid_relation"}
                if relation == "between_dates":
                    start, end = map(date.fromisoformat, value.split("/"))
                    if field != "appointment_date" or start > end:
                        return {"status": "invalid_range"}
                elif relation == "after_time":
                    if field != "appointment_time":
                        return {"status": "invalid_range"}
                    time.fromisoformat(value)
            if patient_fact:
                previous = self.patient.get(key)
                # A later explicit correction supersedes the patient's old choice.
                if previous is None or turn_index >= previous.turn:
                    self.patient[key] = fact
                return {"status": "patient_fact_recorded"}
            references = []
            if key in self.patient:
                references.append(self.patient[key])
            if operation in ("state", "confirm") and key in self.office:
                prior = self.office[key]
                # A patient-authorized change after the earlier office statement is valid.
                if key not in self.patient or self.patient[key].turn <= prior.turn:
                    references.append(prior)
            for prior in references:
                if compatible(prior, fact.value):
                    continue
                if field == "provider" and SequenceMatcher(None, prior.value.casefold(),
                                                           fact.value.casefold()).ratio() >= 0.72:
                    return {"status": "possible_transcription_variant", "audio_review_required": True}
                repeated = key in self.open_questions and any(
                    t["speaker"] == "patient" and not t.get("interrupted")
                    for t in turns[self.open_questions[key] + 1:turn_index])
                self.open_questions.setdefault(key, turn_index)
                return {"status": "persistent_mismatch" if repeated else "clarify",
                        "field": field, "subject": subject,
                        "prior_turn": prior.turn, "prior_quote": prior.quote,
                        "office_turn": turn_index, "office_quote": quote,
                        "audio_review_required": True}
        except ValueError:
            return {"status": "ambiguous_value"}
        if operation != "offer":
            self.office[key] = fact
        resolved = key in self.open_questions
        self.open_questions.pop(key, None)
        return {"status": "aligned_after_clarification" if resolved else "no_conflict"}
