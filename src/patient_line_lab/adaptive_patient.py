"""Adaptive adapter enabled only by an explicit validated scenario plan."""
import json
import time

from livekit.agents import function_tool

from .agent import Patient


def build_patient(instructions, done, evidence, case, client, model, calendar, plan=None):
    if plan is None:
        return Patient(instructions, done, evidence, objective_context=case)
    from .adaptive import BackgroundAdvisor, adaptive_analyzer
    advisor = BackgroundAdvisor(plan, adaptive_analyzer(client, model, plan,
                                plan.patient_facts, calendar), evidence.event)
    return AdaptivePatient(instructions, done, evidence, advisor, objective_context=case)


class AdaptivePatient(Patient):
    def __init__(self, instructions, done, evidence, advisor, objective_context=None):
        super().__init__(instructions, done, evidence, objective_context)
        self.advisor = advisor
        self.adaptive_origin = time.monotonic()

    def on_office_state(self, state):
        super().on_office_state(state)
        if state == 'speaking':
            self.advisor.invalidate()

    def on_patient_interrupted(self):
        super().on_patient_interrupted()
        self.advisor.invalidate()

    def on_patient_turn_committed(self):
        # Start/coalesce analysis while the office is preparing its response.
        # Reads still use check_turns from the latest completed office turn.
        if not self.done.is_set() and not self.office_speaking:
            self.advisor.observe(self.evidence.turns)

    async def on_user_turn_completed(self, turn_ctx, new_message):
        await super().on_user_turn_completed(turn_ctx, new_message)
        started = time.perf_counter()
        self.advisor.observe(self.check_turns)
        turn_ctx.add_message(role='system', content=self.advisor.speech_context(
            self.check_turns, time.monotonic()-self.adaptive_origin))
        advice = self.advisor.read(self.check_turns)
        self.evidence.event('adaptive_context', milliseconds=(time.perf_counter()-started)*1000,
                            advice=advice['intent'], source_turn_count=advice.get('source_turn_count'),
                            delta_turn_count=len(advice.get('delta_turns', [])))

    @function_tool
    async def check_adaptive_progress(self):
        """Read cached adaptive progress instantly. Never poll or wait for analysis."""
        return self.advisor.read(self.check_turns, time.monotonic()-self.adaptive_origin)

    async def _finish_call(self, context, outcome, closing_message):
        advice = self.advisor.read(self.check_turns, time.monotonic()-self.adaptive_origin)
        intent = advice['intent']
        if intent not in ('continue_from_dialogue', 'reconcile_history', 'finish_naturally',
                          'finish_with_limitation', 'finish_unresolved'):
            self.evidence.event('adaptive_close_deferred', advice=advice)
            return ('CLOSURE DEFERRED: goodbye has NOT been spoken. Use one natural turn '
                    'to address this outstanding item; do not authorize any change. '
                    + json.dumps(advice))
        # Pending background work is not clearance. The existing close reviewer
        # still checks the complete multi-objective case before goodbye.
        return await super()._finish_call(context, outcome, closing_message)

    async def aclose_checks(self):
        await self.advisor.aclose()
        await super().aclose_checks()
