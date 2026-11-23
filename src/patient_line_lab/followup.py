"""Ground optional conversation guidance in the current exchange."""
import re

from pydantic import BaseModel, ConfigDict


HANDOFF_POLICY = """When staff will call back, distinguish what staff will do later
from any choice the patient can still make now. If a new fact changes what you need
them to check, explain it and ask that question first. Yield the turn. A question
about how to follow up can wait for their answer; a clear result may settle it.
If the goal depends on a result still
pending, a team name alone doesn't tell the patient when to expect it or how to
follow up if it never arrives. Credit an actionable route, a concrete callback
window, or an explicit contact limit when that settles their decision. Use an actual scenario fact and the
office's words to identify that choice. If the answer could change the patient's
next action, ask one focused question about it. Credit a volunteered answer. An
explicit limit, or the same referral after that specific question, is enough to
close that issue. Do not invent a deadline, insist on certainty, or ask for an
extra detail when the patient already knows what to do."""


TURN_POLICY = """Speak only the patient's current turn. After asking your question, stop speaking;
the office supplies its own reply on a later turn. Never write or voice both speakers.
Follow the answer the office actually gave. Answer a direct question first.
Connect one specific part of the answer to an established patient circumstance and
the practical decision still open. Reveal a scenario fact when it affects that choice.
When timing matters, check whether an offered next step still works before the patient's
known deadline. Accept help you came for when it is within scope. If you can only ask
for information, find out whether the next opportunity is soon enough before closing.
Skip information already supplied. Never invent obstacles or change subjects to test
memory. A correction, acknowledgment or goodbye can be the whole reply. Do not narrate
your reasoning. Use the patient's own words and preserve existing permissions.""" + "\n" + HANDOFF_POLICY

ANALYSIS_POLICY = """For followup, return null for greetings, intake, resolved needs or no useful connection.
An office reply may be split into transcripts. A trailing courtesy such as 'Anything else?'
leaves the preceding substantive statement in that same reply available for an exact quote.
Otherwise quote a distinctive verbatim part of the latest office reply and a verbatim
patient fact or goal from the scenario, plan or an uninterrupted patient turn. State the
open patient decision this answer affects. Connect vague advance notice to an established
deadline when it affects that choice. Use the plan's objective ID if available, otherwise
an empty string. This is optional context, never a grant of permission,
a script or a requirement to prolong the call.""" + "\n" + HANDOFF_POLICY


_COURTESY_ONLY = re.compile(
    r"(?:is there |there )?anything else(?: (?:i|we|that i|that we) can (?:help|assist) you with)?"
    r"(?: today)?[?.!]*|(?:can|may) i help you with anything else(?: today)?[?.!]*",
    re.IGNORECASE,
)


class Followup(BaseModel):
    model_config = ConfigDict(extra="forbid")
    office_quote: str
    patient_anchor: str
    decision: str
    objective_id: str

    def grounded(self, turns, scenario_anchors):
        latest = None
        for turn in reversed(turns):
            if turn.get("speaker") != "office" or turn.get("interrupted"):
                break
            if not _COURTESY_ONLY.fullmatch(turn["text"].strip()):
                latest = turn
                break
        if (latest is None or not self.office_quote.strip() or self.office_quote not in latest["text"]
                or not self.decision.strip()):
            return None
        anchors = [*scenario_anchors, *(t["text"] for t in turns
                   if t.get("speaker") == "patient" and not t.get("interrupted"))]
        if self.patient_anchor.strip() and any(self.patient_anchor in a for a in anchors):
            return self.model_dump()
        return None
