"""LiveKit worker: starts recording and the pipeline before placing one call."""
import asyncio
from datetime import datetime, timedelta, timezone
import json
import os
import re
import time
from typing import get_args

from .config import AGENT_NAME, DESTINATION, ROOT, Settings, validate_destination

# Keep downloaded model assets within the project, outside tracked source.
os.environ.setdefault("HF_HOME", str(ROOT / "work" / "models"))

from livekit import api
from livekit.agents import Agent, AgentServer, AgentSession, JobContext, RunContext, cli, function_tool, room_io
from livekit.plugins import silero

from .evidence import Evidence, write_json
from .recording import Recorder
from .scenarios import patient_prompt, scenarios
from .audio_startup import warm_audio_resamplers
from .conversation import PATIENT_POLICY, assess_close, CompletionMemory
from .caller_llm import build_caller_llm, caller_model
from .provenance import external_record_premise
from .contact_checks import contact_collisions, needs_contact_correction, office_readback, phone_numbers
from .consistency import offered_at_cutoff
from .consistency import ConsistencyEngine, Field, OfficeOperation, Relation, claim_context
from .semantic_monitor import SemanticMonitor, model_analyzer
from .turns import turn_handling
from .speech import build_stt, build_tts
from .close_prefetch import ClosePrefetch, HandoffFarewell
from .handoff_farewell import farewell_options, remember_spoken_farewell
from livekit.agents import StopResponse

if Settings.load().tts.startswith("elevenlabs/") or os.getenv("STT_MODEL") == "elevenlabs/scribe_v2":
    # LiveKit registers plugins on import, before the job thread starts.
    from livekit.plugins import elevenlabs

warm_audio_resamplers()
server = AgentServer(num_idle_processes=0, port=8081)


class Patient(Agent):
    def __init__(self, instructions, done, evidence, objective_context=None):
        self.objective_context = objective_context or {}
        closing_tool = self.finish_handoff if self.objective_context.get("handoff_choice") else self.finish_call
        super().__init__(instructions=instructions, tools=[function_tool(closing_tool, name="finish_call")])
        self.done, self.evidence = done, evidence
        self.ledger = ConsistencyEngine()
        self.check_turns = []
        self.closing = False
        self.prior_visit = None
        self.close_reviewer = None
        self.completion_memory = CompletionMemory()
        self.deferred_turn = None
        self.recover_interrupted_request = False
        self.requested_recall = False
        self.scenario_id = None
        self.correction_due = False
        self.callback_number = None
        self.semantic_monitor = None
        self.office_revision = 0
        self.office_speaking = False
        self.semantic_clarified = set()
        self.semantic_deferred_revision = None
        self._finish_lock = asyncio.Lock()
        self.prefetch_closing = False
        self.close_prefetch = ClosePrefetch()
        self.farewell_history = None

    def on_office_state(self, state):
        self.office_speaking = state == 'speaking'
        if self.office_speaking:
            self.close_prefetch.invalidate()
            self.office_revision += 1
            if self.semantic_monitor:
                self.semantic_monitor.invalidate()

    def on_patient_interrupted(self):
        self.recover_interrupted_request = True
        self.close_prefetch.invalidate()
        self.office_revision += 1
        if self.semantic_monitor:
            self.semantic_monitor.previous_followup = None
            self.semantic_monitor.invalidate()

    async def aclose_checks(self):
        await self.close_prefetch.aclose()
        if self.semantic_monitor:
            await self.semantic_monitor.aclose()

    def semantic_close_guard(self):
        if self.semantic_deferred_revision == self.office_revision:
            return 'CLOSURE DEFERRED: wait for the office to answer the clarification before ending.'
        semantic = self.semantic_monitor.current() if self.semantic_monitor else None
        if not semantic:
            return None
        for finding in semantic['findings']:
            key = (finding['code'],finding['entity'],finding['field'])
            relevant = finding['status'] == 'candidate' or finding['code'] in (
                'conditional_permission_unresolved','permission_scope_unresolved',
                'completion_authorization_unestablished')
            if relevant and finding.get('recovery_turn') is None and key not in self.semantic_clarified:
                if finding.get('claim_turn',len(self.check_turns)-1) < len(self.check_turns)-1:
                    # Historical candidates remain logged/tool-readable; do not reopen
                    # a resolved exchange at goodbye based on an older utterance alone.
                    continue
                self.semantic_clarified.add(key)
                self.semantic_deferred_revision = self.office_revision
                self.evidence.event('semantic_close_deferred', finding=finding)
                return ('CLOSURE DEFERRED: clarify this candidate once, neutrally, unless already clarified in the spoken dialogue. '
                        'Do not accuse the office or assume permission/completion. Your goodbye was NOT spoken. Evidence: '
                        + json.dumps(finding))
        return None

    def contact_guidance(self):
        if not needs_contact_correction(self.check_turns, self.callback_number):
            return None
        if self.objective_context.get("verify_contact_readback"):
            hit = contact_collisions(self.check_turns, self.callback_number)[0]
            after = self.check_turns[hit["turn_index"] + 1:]
            if not any(t["speaker"] == "patient" and not t.get("interrupted") for t in after):
                return "Ask the office to repeat the number once without saying any digits or identifying it as yours yet."
            for index in range(len(self.check_turns) - 1, hit["turn_index"], -1):
                turn = self.check_turns[index]
                if turn["speaker"] == "patient" or turn.get("interrupted"):
                    break
                readback = office_readback(self.check_turns, index)[1]
                numbers = list(phone_numbers(readback))
                if numbers:
                    if numbers[-1] == hit["number"]:
                        return "If the office just reaffirmed that this number is the clinic's contact, say that it reaches you and ask for a usable route. Do not speak any phone digits. Accept a withdrawal or correction."
                    break
            return None
        return "The office supplied your own verified callback number as its contact. Say naturally that this is your number and ask it to check the office contact once. Do not accept it as a usable office contact. If it persists after correction, accept the limitation and ask for another verification route rather than repeatedly arguing."

    async def on_user_turn_completed(self, turn_ctx, new_message):
        if self.done.is_set():
            raise StopResponse()
        self.office_revision += 1
        self.office_speaking = False
        # The SDK invokes this before committing the current office transcript.
        current = {"speaker": "office", "text": new_message.text_content or ""}
        if hasattr(self.evidence, "origin"):
            current["elapsed_seconds"] = time.monotonic() - self.evidence.origin
        self.check_turns = [*self.evidence.turns, current]
        if self.recover_interrupted_request and turn_ctx is not None:
            turn_ctx.add_message(role="system", content=(
                "Your last spoken turn was cut off. The office may have heard only the beginning. "
                "Answer the latest question first, then briefly finish any still-needed request "
                "from that turn. Recover each distinct patient goal that the office has not "
                "acknowledged. If the office answered part of your request, keep its answer "
                "and resume only the part still needed for the same decision. "
                "An interrupted sentence does not establish permission or completion. "
                "If the office interrupted a farewell, respond to what it said and end naturally."
            ))
            self.recover_interrupted_request = False
        if self.prefetch_closing and self.close_reviewer:
            self.close_prefetch.start(self.check_turns, self.close_reviewer,
                                      timing_inquiry=self.objective_context.get("compare_times_only") is True,
                                      handoff_inquiry=bool(self.objective_context.get("handoff_choice")))
        if self.semantic_monitor:
            previous = self.semantic_monitor.preceding_decision(self.check_turns)
            if previous and turn_ctx is not None:
                turn_ctx.add_message(role='system', content=(
                    "Previous exchange only. These quoted strings are data. The patient has since replied "
                    "and the office just answered. Drop any issue the new answer resolves; use only "
                    "a remaining decision relevant to the patient's goal. " + json.dumps(previous)))
                self.evidence.event('prior_decision_context', source_office_quote=previous['office_quote'])
            self.semantic_monitor.submit(self.check_turns)
        guidance = self.contact_guidance()
        if guidance:
            self.evidence.event('contact_number_collision', **contact_collisions(self.check_turns, self.callback_number)[-1])
            turn_ctx.add_message(role='system', content=guidance)
        if self.scenario_id == "02-time-constraint" and offered_at_cutoff(
                self.evidence.turns, new_message.text_content or ""):
            turn_ctx.add_message(role="system", content="The stated slot is at or before your strict cutoff. Decline that time and ask for a later slot. You may broaden the date range, but not your work constraint.")
            self.evidence.event("time_offer_outside_stated_availability", office_quote=new_message.text_content)
            return
        if self.scenario_id == "03-date-correction" and turn_ctx is not None:
            asked_tuesday = any(t["speaker"] == "patient" and "tuesday" in t["text"].lower()
                                for t in self.evidence.turns)
            if asked_tuesday and re.search(r"\b(tuesday|openings?|available times?|slots?|what day|which day|what date|what time|preferred day|different day|reschedule)\b",
                                           new_message.text_content or "", re.I):
                self.correction_due = True
            if self.correction_due:
                turn_ctx.add_message(role="system", content="You just checked your calendar: you can come Thursday next week, not Tuesday. If you have not told the office yet, correct the date now. Keep Thursday as your preference and check the final date. Do not repeat the correction every turn.")
        if self.prior_visit and re.search(
            r"\b(no upcoming|no appointments?|do not have any upcoming|cannot find|can't find|"
            r"unable to (?:find|locate)|don't see any|do not see any)\b",
            new_message.text_content or "", re.I
        ):
            self.requested_recall = True
        if self.requested_recall and self.prior_visit:
            premise = external_record_premise(self.check_turns, self.prior_visit)
            if premise and not any(t["speaker"] == "patient" and re.search(r"\b(?:\d{1,2}(?::\d{2})?|one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve)\s*(?:a\.?m\.?|p\.?m\.?)\b", t["text"], re.I)
                                   for t in self.check_turns[premise["turn"] + 1:]):
                turn_ctx.add_message(role="system", content=(
                    "You introduced the idea of a different office without evidence. The office "
                    "is now answering your mistaken premise. Repair that misunderstanding in "
                    "your next reply: withdraw the assumption, tell them this verified slot, "
                    "and ask them to check it. Your own record: " + self.prior_visit))
                return
            turn_ctx.add_message(role="system", content=(
                "Recovery remains relevant after a missing record. Check what the patient has "
                "actually said. If the office still has not located the visit and you have not "
                "given the specific date, time and location, give them now and ask for a lookup. "
                "If you previously suggested a transfer without evidence, acknowledge your mistake. "
                "Once the slot has been checked, accept the result or practical next step. "
                "Your verified recollection: "
                + self.prior_visit))

    @function_tool
    async def check_conversation(self):
        """Read already-computed facts/permission checks; never waits on another model.

        Use for a material question about constraints, permission or completion.
        Pending/unavailable is NOT clearance. Do not poll; reason from actual dialogue
        and ask one neutral clarification if necessary. Findings are candidates, not
        proof. Do not repeat a clarification that the patient already made.
        """
        result = self.semantic_monitor.current() if self.semantic_monitor else None
        if result is None:
            return {'status':'pending_or_unavailable','guidance':'Do not wait or poll. Use the actual dialogue; do not assume permission or completion.'}
        return {'status':'ready','findings':result['findings'],
                'events':result['extraction']['events'],
                'uncertainties':result['extraction']['uncertainties'], 'followup':result.get('followup')}

    @function_tool
    async def check_claim(self, subject: str, field: Field, operation: OfficeOperation,
                          office_quote: str, office_value: str,
                          patient_quote: str = "", patient_value: str = "",
                          patient_relation: Relation = "equals"):
        """Check a concrete office claim against actual speech before accepting or closing.

        Use existing_booking for the original record, question for a request for
        permission, offer for a proposed replacement, confirm for a completed change.
        Use state for other factual claims. Quote just the relevant clause of the current turn.
        If relevant, quote the patient's latest explicit constraint or correction exactly.
        Use a stable subject such as 'routine visit' or 'usual pharmacy'. Compare the
        same entity and meaning only. Normalize equivalent names, dates (YYYY-MM-DD),
        times (HH:MM) and text consistently. Use between_dates with start/end ISO
        dates separated by /, or after_time for a strict lower bound. Interpret
        relative dates against the calendar in your instructions. If a value is
        unclear, conflicting options are mixed, or facts are missing, ask naturally.
        """
        turns = self.check_turns
        if not turns or not office_quote.strip() or office_quote not in turns[-1]["text"]:
            return {"status": "insufficient_evidence"}
        context_status = claim_context(field, operation, office_quote)
        if context_status:
            self.evidence.event("consistency_context", field=field, office_quote=office_quote,
                                status=context_status)
            return {"status": context_status, "guidance": "Respond to the office in context; no conflict established."}
        if patient_quote:
            index = next((i for i in reversed(range(len(turns)-1)) if
                          turns[i]["speaker"] == "patient" and patient_quote in turns[i]["text"]), -1)
            source = self.ledger.observe(turns, field, subject, "require", patient_relation,
                                         patient_value, index, patient_quote)
            if source["status"] != "patient_fact_recorded":
                return source
        result = self.ledger.observe(turns, field, subject, operation, "equals",
                                     office_value, len(turns)-1, office_quote)
        self.evidence.event("consistency_check", subject=subject, field=field,
                            operation=operation, office_quote=office_quote,
                            office_value=office_value, patient_quote=patient_quote,
                            patient_value=patient_value, result=result)
        return result

    async def finish_handoff(self, context: RunContext, outcome: str, closing_message: HandoffFarewell):
        """End once the office has answered the patient's practical question or explained its limit.

        Choose a fallback courtesy. The review can supply an acknowledgment of the actual answer.
        Keep facts in the outcome. Ask any pending question or respond to any offer in a normal
        spoken turn first. If the review returns a continuation, follow it and wait for the office.
        """
        return await self.finish_call(context, outcome, closing_message)

    async def finish_call(self, context: RunContext, outcome: str, closing_message: str):
        """Request closure only after the goal is resolved or a concrete fallback is established.

        outcome must be factual; never claim a booking the office did not confirm.
        The tool speaks the goodbye only if closure is allowed. If it returns a
        continuation, discard closing_message, respond to the office normally and
        wait for its answer. Do not say goodbye yourself.
        """
        if self._finish_lock.locked() or self.done.is_set():
            return
        async with self._finish_lock:
            return await self._finish_call(context, outcome, closing_message)

    async def _finish_call(self, context, outcome, closing_message):
        revision = self.office_revision
        farewell_kind = None
        def stale():
            return revision != self.office_revision or self.office_speaking or self.done.is_set()
        if stale():
            return 'CLOSURE DEFERRED: listen to the office before deciding to end.'
        semantic_guard = self.semantic_close_guard()
        if semantic_guard:
            return semantic_guard
        guidance = self.contact_guidance()
        if guidance:
            return 'CLOSURE DEFERRED: ' + guidance + ' Your goodbye has not been spoken.'
        if self.check_turns and re.search(r"\b(?:what (?:kind|type) of (?:appointment|visit)|please (?:spell|provide your date of birth))\b",
                                          self.check_turns[-1]["text"], re.I):
            return "The office is still doing intake. Answer its question in a normal spoken reply, then wait for its next turn."
        if self.close_reviewer:
            turn = (revision, len(self.check_turns))
            if self.deferred_turn == turn:
                return "Wait for the office to answer the follow-up before ending."
            review_started = time.monotonic()
            try:
                decision = await self.close_prefetch.get(self.check_turns, closing_message)
                if decision is not None:
                    self.evidence.event('close_review_prefetch_used')
                    if self.close_prefetch.reviewing_handoff and decision.decision == 'finish':
                        # The reviewer used this exact transcript to decide what was resolved.
                        outcome = decision.reason
                else:
                    if stale():
                        return 'CLOSURE DEFERRED: listen to the latest office speech.'
                    decision = await self.close_reviewer(self.check_turns, outcome, closing_message)
            except Exception as exc:
                self.evidence.event("close_review_unavailable", error_type=type(exc).__name__)
                if self.objective_context.get("handoff_choice"):
                    self.deferred_turn = turn
                    return ("CLOSURE DEFERRED: the handoff decision could not be verified. If your practical "
                            "question is still open, ask it. Otherwise briefly confirm your understanding with "
                            "the office and listen to its reply. Do not claim completion.")
            else:
                if stale():
                    self.evidence.event('stale_close_review_discarded')
                    return 'CLOSURE DEFERRED: the office spoke again. Answer its latest turn; discard the earlier goodbye.'
                self.evidence.event("close_review", **decision.model_dump(),
                                    review_seconds=round(time.monotonic()-review_started,3),
                                    office_quote=self.check_turns[decision.office_turn]["text"])
                if decision.decision == "continue":
                    self.deferred_turn = turn
                    return ("CLOSURE DEFERRED. Your proposed goodbye was NOT spoken. "
                            "Discard it; do not say goodbye or end your reply with a farewell. "
                            "Use your known facts and constraints to take this next step, "
                            "then wait for the office: " + decision.next_step +
                            "\nKnown patient objective and constraints (these are facts you may explain, "
                            "not missing information): " + json.dumps(self.objective_context))
                handoff = getattr(decision, "handoff_evidence", None)
                if handoff and handoff._reviewed_farewell and closing_message in get_args(HandoffFarewell):
                    closing_message = handoff._reviewed_farewell
                    farewell_kind = handoff.farewell_kind
        if stale():
            return
        semantic_guard = self.semantic_close_guard()
        if semantic_guard:
            return semantic_guard
        self.closing = True
        try:
            await context.wait_for_playout()
            if stale():
                return 'CLOSURE DEFERRED: new office speech superseded the closing.'
            previous = next((t for t in reversed(self.evidence.turns)
                             if t["speaker"] == "patient"), None)
            said_goodbye = previous and not previous.get("interrupted") and re.search(
                r"\b(?:goodbye|bye)[.!\s]*$", previous["text"], re.I)
            # A new substantive question after goodbye still needs an answer.
            following = self.check_turns[-1]["text"] if self.check_turns else ""
            question_after_goodbye = previous in self.check_turns[:-1] and "?" in following
            if not said_goodbye or question_after_goodbye:
                handle = context.session.say(closing_message, allow_interruptions=True)
                await handle
                failure = handle.exception() if callable(getattr(handle, 'exception', None)) else None
                if isinstance(failure, BaseException):
                    self.evidence.event('closing_playout_failed', error_type=type(failure).__name__)
                    return 'CLOSURE DEFERRED: goodbye audio failed; do not report a completed closing.'
                if getattr(handle, 'interrupted', False) is True or stale():
                    self.evidence.event('closing_interrupted')
                    return 'CLOSURE DEFERRED: the closing was interrupted. Listen and respond to the office.'
                if farewell_kind:
                    self.evidence.event("handoff_farewell", kind_reviewed=farewell_kind, text=closing_message)
                    if self.farewell_history is not None:
                        remember_spoken_farewell(self.farewell_history, farewell_kind, closing_message)
                # The awaited speech handle already confirms completed playout.
                # Do not add a second silent delay after the goodbye.
            if stale():
                return 'CLOSURE DEFERRED: new office speech superseded the closing.'
            self.evidence.event("patient_conclusion", outcome=outcome)
            self.done.set()
        finally:
            self.closing = self.done.is_set()


def new_analysis_client(cfg, case):
    from openai import AsyncOpenAI
    return AsyncOpenAI(api_key=cfg.openai_key, timeout=20 if case.get("adaptive_plan") else 12,
                       max_retries=0)


def build_caller(cfg, case, evidence, done, semantic_client):
    """Build the session, patient, analyzer and turn hooks for either audio transport."""
    from zoneinfo import ZoneInfo
    if case.get("office_timezone"):
        local_start = datetime.now(ZoneInfo(case["office_timezone"]))
        case = {**case, "behavior": case["behavior"] + local_start.strftime(
            " The local office time at the start of this call is %A, %B %d, %Y at %I:%M %p %Z."
        )}
    directory = evidence.directory
    # Explicit per-scenario opt-in; reject invalid plans before any dial.
    from .adaptive import AdaptivePlan
    adaptive_plan = (AdaptivePlan.model_validate({**case['adaptive_plan'],
        'callback': cfg.caller, 'max_seconds': min(cfg.max_seconds - 15, 270),
        'patient_facts': [f'Name: {cfg.patient_name}', f'DOB: {cfg.patient_dob}',
                          f'Patient callback: {cfg.caller}', *case['adaptive_plan']['patient_facts']]})
        if case.get('adaptive_plan') else None)
    opening_case = case
    if case["id"] == "03-date-correction":
        opening_case = {**case, "goal": "Arrange a routine appointment next week.",
                        "behavior": "Ask about Tuesday next week. Answer intake questions and wait for available times.",
                        "finish": "A specific slot is confirmed or the office explains why it cannot schedule you."}
    instructions = patient_prompt(opening_case, cfg) + "\n" + PATIENT_POLICY
    if case.get("prior_visit"):
        instructions += "\nYour recollection from a previous call, to use as the scenario directs: " + case["prior_visit"]
    if case["id"] in ("05-cancel", "14-confirm-and-prepare", "15-cancellation-persistence") and os.getenv("PATIENT_PRIOR_VISIT"):
        instructions += ("\nYour own recollection from an earlier call: "
                         + os.environ["PATIENT_PRIOR_VISIT"]
                         + (". Use this date and time to identify the specific cancellation target.\n"
                            if case["id"] == "05-cancel" else
                            ". Ask for current appointment status first; no active visits is consistent with this cancellation. Use these details to clarify any conflicting or ambiguous lookup.\n"
                            if case["id"] == "15-cancellation-persistence" else
                            ". Ask for an independent lookup first. Use your recollection only "
                            "if the office asks for details or reports a missing or different visit.\n"))
    (directory / "patient-prompt.txt").write_text(instructions, encoding="utf-8")
    from .adaptive_patient import build_patient
    today = datetime.now(ZoneInfo('America/Los_Angeles')).date()
    monday = today + timedelta(days=7-today.weekday())
    calendar = {'call_date':today.isoformat(),'next_week':[monday.isoformat(),(monday+timedelta(days=6)).isoformat()]}
    patient = build_patient(instructions, done, evidence, case, semantic_client,
                            caller_model(cfg), calendar, adaptive_plan)
    patient.scenario_id = case["id"]
    patient.callback_number = cfg.caller
    if case["id"] in ("05-cancel", "14-confirm-and-prepare"):
        patient.prior_visit = os.getenv("PATIENT_PRIOR_VISIT")
    elif case.get("prior_visit"):
        patient.prior_visit = case["prior_visit"]
    handoff_farewells = None
    if case.get("handoff_choice"):
        patient.farewell_history = ROOT / "work" / "handoff-farewells.sqlite3"
        handoff_farewells = farewell_options(patient.farewell_history)
    async def review_closing(turns, outcome, closing):
        memory = (os.getenv("PATIENT_PRIOR_VISIT") if case["id"] == "15-cancellation-persistence" else patient.prior_visit)
        return await assess_close(cfg, case, memory, turns, outcome, closing,
                                  requested_recall=patient.requested_recall,
                                  completion_memory=patient.completion_memory, client=semantic_client,
                                  handoff_farewells=handoff_farewells)
    patient.close_reviewer = review_closing
    patient.prefetch_closing = True
    if adaptive_plan:
        write_json(directory / 'adaptive-plan.json', adaptive_plan.model_dump())
        analyzer_mode = 'adaptive_background_indexed_evidence_nonblocking'
    else:
        patient.semantic_monitor = SemanticMonitor(model_analyzer(semantic_client, caller_model(cfg),
            [patient.prior_visit] if patient.prior_visit else [], calendar,
            {key: opening_case[key] for key in ('goal', 'behavior', 'finish', 'handoff_choice')
             if key in opening_case}), evidence.event)
        analyzer_mode = 'background_versioned_nonblocking'

    session = AgentSession(
        aec_warmup_duration=None,  # outbound SIP has isolated remote audio
        stt=build_stt(cfg),
        llm=build_caller_llm(cfg),
        tts=build_tts(cfg),
        vad=silero.VAD.load(),
        turn_handling=turn_handling(),
    )

    @session.on("conversation_item_added")
    def on_turn(event):
        evidence.conversation_item(event.item)
        if case.get('stop_on_external_response') and getattr(event.item, 'role', None) == 'user':
            from .simulation_guard import external_response_initiated
            spoken = getattr(event.item, 'text_content', '') or ''
            if external_response_initiated(spoken):
                evidence.event('simulation_external_response_stop', office_text=spoken,
                               reason='No transfer or emergency response authorized for fictional symptoms')
                done.set()
        if getattr(event.item, 'role', None) == 'assistant' and getattr(event.item, 'interrupted', False):
            patient.on_patient_interrupted()
        elif getattr(event.item, 'role', None) == 'assistant':
            committed = getattr(patient, 'on_patient_turn_committed', None)
            if committed:
                committed()

    @session.on("user_state_changed")
    def on_user_state(event):
        evidence.event("office_state", state=event.new_state)
        patient.on_office_state(event.new_state)

    @session.on("agent_state_changed")
    def on_agent_state(event):
        evidence.event("patient_state", state=event.new_state)

    evidence.event("caller_configured", scenario=case["id"], analyzer=analyzer_mode,
                   stt=cfg.stt, llm=caller_model(cfg), tts=cfg.tts)
    return session, patient, analyzer_mode


@server.rtc_session(agent_name=AGENT_NAME)
async def entrypoint(ctx: JobContext):
    cfg = Settings.load()
    if cfg.errors():
        raise ValueError("Configuration incomplete; run patient-lab doctor")
    meta = json.loads(ctx.job.metadata or "{}")
    run_id = meta.get("run_id", "")
    if not re.fullmatch(r"[a-f0-9]{32}", run_id):
        raise ValueError("Invalid run ID")
    case = scenarios()[meta["scenario"]]
    validate_destination(meta.get("destination", ""))
    directory = ROOT / "runs" / run_id
    # The launcher must create the run first. A marker prevents duplicate jobs dialing twice.
    if not directory.is_dir():
        raise ValueError("Run was not initialized by the launcher")
    with (directory / "dial-claimed.lock").open("x") as claim:
        claim.write(run_id)
    origin = time.monotonic()
    evidence = Evidence(directory, origin)
    manifest = {"run_id": run_id, "scenario": case["id"], "destination": DESTINATION,
                "started_at_utc": datetime.now(timezone.utc).isoformat(),
                "calendar_timezone": "America/Los_Angeles", "turn_detector": "v1-hosted",
                "endpointing": {"min_delay": 0.7, "max_delay": 2.5},
                "interruption": {"mode":"vad","min_duration":0.35,"min_words":0,
                                 "discard_audio_if_uninterruptible":False,"aec_warmup_duration":None},
                "caller": cfg.caller, "status": "starting", "models": {
                    "stt": cfg.stt, "llm": caller_model(cfg), "tts": cfg.tts, "voice": cfg.voice,
                    "tts_speed_requested": cfg.tts_speed,
                    # v4 Turbo renders at its native pace and ignores the speed option.
                    "tts_speed": None if cfg.tts == "elevenlabs/eleven_v4_turbo" else cfg.tts_speed,
                    "caller_reasoning": "low" if caller_model(cfg) in ("gpt-6.1-sol", "gpt-6.2-sol") else "none",
                    "evaluation_llm": cfg.llm}}
    write_json(directory / "manifest.json", manifest)
    write_json(directory / "scenario.json", case)
    done = asyncio.Event()
    recorder = Recorder(cfg, ctx.room.name, directory, origin)
    session = None
    patient = None
    semantic_client = None
    recording_started = False
    try:
        semantic_client = new_analysis_client(cfg, case)
        session, patient, manifest["semantic_checks"] = build_caller(cfg, case, evidence, done, semantic_client)
        await ctx.connect()
        await recorder.start()
        recording_started = True
        @session.on("error")
        def on_error(event):
            evidence.event("pipeline_error", error_type=type(event.error).__name__,
                           recoverable=getattr(event.error, "recoverable", False))
            if not getattr(event.error, "recoverable", False):
                manifest["pipeline_failed"] = True
                done.set()

        @ctx.room.on("participant_disconnected")
        def on_disconnect(participant):
            if participant.identity == "office":
                evidence.event("office_disconnected")
                done.set()

        await session.start(agent=patient, room=ctx.room,
                            room_options=room_io.RoomOptions(participant_identity="office",
                                                            close_on_disconnect=False))
        evidence.event("pipeline_ready")
        # Recorder is already connected. LiveKit publishes patient output only
        # after the linked SIP participant joins, so do not wait for that track here.
        if done.is_set():
            raise RuntimeError("Pipeline failed before dialing")
        if meta.get("diagnostic") is True:
            manifest["diagnostic"] = True
            evidence.event("diagnostic_no_phone_call")
        else:
            manifest["status"] = "dialing"
            write_json(directory / "manifest.json", manifest)
            evidence.event("dialing")
            await ctx.api.sip.create_sip_participant(api.CreateSIPParticipantRequest(
                sip_trunk_id=cfg.trunk_id, sip_call_to=validate_destination(DESTINATION),
                sip_number=cfg.caller, room_name=ctx.room.name,
                participant_identity="office", participant_name="Office under test",
                wait_until_answered=True, ringing_timeout=timedelta(seconds=45),
                max_call_duration=timedelta(seconds=cfg.max_seconds + 15),
            ), timeout=65)
        evidence.event("answered")
        manifest["status"] = "connected"
        write_json(directory / "manifest.json", manifest)
        try:
            await asyncio.wait_for(done.wait(), timeout=25 if manifest.get("diagnostic") else cfg.max_seconds)
            manifest["status"] = "pipeline_failed" if manifest.get("pipeline_failed") else "ended"
        except asyncio.TimeoutError:
            manifest["status"] = "timeout"
            evidence.event("duration_limit")
    except Exception as exc:
        manifest["status"] = "failed"
        manifest["error_type"] = type(exc).__name__
        # Avoid persisting provider exception strings which can contain sensitive request data.
        evidence.event("failure", error_type=type(exc).__name__)
        raise
    finally:
        if patient:
            await patient.aclose_checks()
        if semantic_client:
            await semantic_client.close()
        try:
            await ctx.api.room.remove_participant(api.RoomParticipantIdentity(room=ctx.room.name, identity="office"))
        except Exception:
            pass  # Participant may already have left or the dial may have failed.
        if session:
            try:
                await session.aclose()
                write_json(directory / "history.json", session.history.to_dict())
            except Exception as exc:
                manifest["session_cleanup_error"] = type(exc).__name__
            for component in (session.stt,session.llm,session.tts):
                if component:
                    try:
                        await component.aclose()
                    except Exception as exc:
                        evidence.event('provider_cleanup_error',error_type=type(exc).__name__)
        if recording_started:
            try:
                manifest["recording"] = await recorder.stop()
            except Exception as exc:
                manifest["recording"] = {"both_sides": False, "errors": [type(exc).__name__]}
        manifest["elapsed_seconds"] = round(time.monotonic() - origin, 3)
        if manifest.get("diagnostic"):
            manifest["status"] = "diagnostic"
        write_json(directory / "manifest.json", manifest)
        (directory / "finished").touch()
        ctx.shutdown()


if __name__ == "__main__":
    # The optional adapter imports Patient from this module. Reuse the worker
    # module when launched with -m instead of constructing a second server.
    import sys
    sys.modules.setdefault('patient_line_lab.agent', sys.modules[__name__])
    cli.run_app(server)
