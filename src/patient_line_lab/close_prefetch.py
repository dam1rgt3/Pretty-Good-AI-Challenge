"""Overlap the existing close review with caller generation; never grant permission."""
import asyncio
from copy import deepcopy
import json
import re
from typing import Literal, get_args

NEUTRAL_GOODBYE = 'Thanks for your help. Goodbye.'
TIMING_GOODBYE = "That timing works for me. Thanks for your help. Goodbye."
HandoffFarewell = Literal[
    "Got it. Thanks for your help.",
    "Thanks for clarifying. Take care.",
    "Okay, thank you. Bye.",
    "Thanks so much. Have a good day.",
    "I appreciate your help. Goodbye.",
    "Thanks for your help. Goodbye.",
]


def timing_offer(turns):
    # STT may commit the offer, check-in and final question as separate office turns.
    parts = []
    for turn in reversed(turns):
        if turn['speaker'] != 'office' or turn.get('interrupted'):
            break
        parts.append(turn['text'])
    text = ' '.join(reversed(parts)).lower()
    if re.search(r"\b(book\w*|reserv\w*|hold|schedul(?:e|ed|ing)|cancel\w*|transfer|send|authorize)\b", text):
        return False
    return bool(re.search(r'\b(check[ -]?in|arriv\w*|be here|be there)\b', text))


def timing_goodbye(text):
    # Only a feasibility acknowledgment can reuse the review of that speech act.
    # A different time, condition, question or request still needs its own review.
    phrase = " ".join(re.sub(r"[,.!]", " ", text.lower()).split())
    return bool(re.fullmatch(
        r"(?:yes |yeah |okay )?(?:(?:that|this)(?: time| timing| check-in)? "
        r"(?:works|would work)(?: for me| (?:for|with) my ride)?"
        r"|i can make (?:that|this)(?: time| check-in)?)"
        r"(?: (?:thanks|thank you)(?: for your help)?(?: (?:bye|goodbye))?| (?:bye|goodbye))", phrase))


def neutral_goodbye(text):
    words = re.sub(r"[,.!]", " ", text.lower()).split()
    return bool(words) and all(w in {'thanks','thank','you','for','your','help','goodbye','bye'} for w in words)


class ClosePrefetch:
    # Only a caller that is actually attempting to end can trigger a second request.
    HEDGE_AFTER = 1.8

    def __init__(self):
        self.task = None
        self.backup = None
        self.key = None
        self.reviewing_timing = False
        self.reviewing_handoff = False

    @staticmethod
    def fingerprint(turns):
        return json.dumps(turns,sort_keys=True,ensure_ascii=False)

    def invalidate(self):
        if self.task and not self.task.done():self.task.cancel()
        if self.backup and not self.backup.done():self.backup.cancel()
        self.key = None

    def start(self, turns, reviewer, *, timing_inquiry=False, handoff_inquiry=False):
        self.invalidate()
        text=turns[-1].get('text','') if turns else ''
        self.reviewing_timing = timing_inquiry and timing_offer(turns)
        # A patient has explained their goal and followed up. Assess the next
        # office answer concurrently, including cases where it leaves the choice open.
        self.reviewing_handoff = handoff_inquiry and not self.reviewing_timing and sum(
            t['speaker'] == 'patient' and not t.get('interrupted') for t in turns) >= 2
        if not (self.reviewing_timing or self.reviewing_handoff) and not re.search(r'anything else|let me know if|confirm once|still pending|that.s correct',text,re.I):
            return
        snapshot=deepcopy(turns)
        self.key=self.fingerprint(snapshot)
        outcome = 'End only if the patient goal is resolved or an honest limitation is established.'
        closing = NEUTRAL_GOODBYE
        if self.reviewing_timing:
            outcome = ('The patient proposes to acknowledge this timing as feasible and end without booking. '
                       'Allow this only if the offered check-in fits the stated arrival limit, all required '
                       'information is known and the acknowledgment cannot authorize an action.')
            closing = TIMING_GOODBYE
        if self.reviewing_handoff:
            outcome = ("End only if all patient decisions have been answered or honestly limited, no offer "
                       "or request needs a reply, and the caller can simply thank the office. If a handoff "
                       "still leaves a practical choice open, continue with the needed question.")
        async def run():
            try:
                return await reviewer(snapshot,outcome,closing)
            except asyncio.CancelledError:
                raise
            except Exception:
                return None  # Unavailable is not a cached approval.
        self.started_at = asyncio.get_running_loop().time()
        self.review_again = run
        self.task=asyncio.create_task(run(),name='prefetch-existing-close-review')

    async def get(self, turns, closing):
        if self.reviewing_handoff:
            matches = closing in get_args(HandoffFarewell)
        else:
            matches = timing_goodbye(closing) if self.reviewing_timing else neutral_goodbye(closing)
        if not matches or self.key != self.fingerprint(turns) or not self.task:
            return None
        try:
            if self.reviewing_handoff:
                return await self._handoff_result()
            return await self.task
        except asyncio.CancelledError:
            # An office interruption invalidated the work; caller's stale check wins.
            if asyncio.current_task().cancelling():raise
            return None

    async def _handoff_result(self):
        primary, key = self.task, self.key
        remaining = self.HEDGE_AFTER - (asyncio.get_running_loop().time() - self.started_at)
        await asyncio.wait({primary}, timeout=max(remaining, 0))
        if self.key != key or primary.cancelled():
            return None
        if primary.done() and primary.result() is not None:
            return primary.result()
        # Use the same snapshot, model and checks. Race only a slow/failed review
        # instead of waiting through its entire timeout before trying again.
        backup = self.backup = asyncio.create_task(self.review_again(), name="backup-handoff-close-review")
        pending = {primary, backup}
        try:
            while pending and self.key == key:
                done, pending = await asyncio.wait(pending, return_when=asyncio.FIRST_COMPLETED)
                results = [t.result() for t in done if not t.cancelled() and t.result() is not None]
                if self.key == key and results:
                    return next((r for r in results if getattr(r, "decision", None) == "continue"), results[0])
            if self.key == key:
                raise RuntimeError("Both handoff close checks were unavailable")
            return None
        finally:
            for task in pending:
                task.cancel()
            await asyncio.gather(*pending, return_exceptions=True)

    async def aclose(self):
        self.invalidate()
        await asyncio.gather(*(t for t in (self.task, self.backup) if t), return_exceptions=True)
