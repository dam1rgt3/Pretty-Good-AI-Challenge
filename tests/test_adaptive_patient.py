import asyncio
import time
from types import SimpleNamespace
from unittest.mock import Mock, AsyncMock

from livekit.agents.llm import ChatContext
from patient_line_lab.adaptive import AdaptivePlan, BackgroundAdvisor, fingerprint
from patient_line_lab.adaptive_patient import AdaptivePatient


def test_live_factory_is_explicit_opt_in_and_has_no_duplicate_monitor():
    from patient_line_lab.adaptive_patient import build_patient
    from patient_line_lab.agent import Patient
    evidence = SimpleNamespace(turns=[], event=Mock())
    plan = AdaptivePlan(goal='Estimate', objectives=[dict(id='estimate', purpose='Ask', success='Route')],
                        patient_facts=['No changes'], boundaries=['No messages'])
    args = ('test', asyncio.Event(), evidence, {'goal': 'Estimate'}, object(), 'test', {})
    ordinary = build_patient(*args)
    adaptive = build_patient(*args, plan)
    assert type(ordinary) is Patient
    assert isinstance(adaptive, AdaptivePatient)
    assert adaptive.semantic_monitor is None
    assert adaptive.advisor.plan is plan
    assert adaptive.advisor.monitor.task is None


def make(analyze):
    plan=AdaptivePlan(goal='Visit and insurance',objectives=[dict(id='insurance',purpose='Ask insurance',success='Verification route')],
                      patient_facts=['No card'],boundaries=['No changes'])
    evidence=SimpleNamespace(turns=[],event=Mock())
    advisor=BackgroundAdvisor(plan,analyze,evidence.event)
    return AdaptivePatient('test',asyncio.Event(),evidence,advisor,{'goal':'Visit and insurance'})


def test_adapter_hook_returns_without_background_completion():
    async def run():
        async def analyze(_):await asyncio.Event().wait()
        p=make(analyze);ctx=ChatContext();started=time.perf_counter()
        await p.on_user_turn_completed(ctx,SimpleNamespace(text_content='Your appointment is Thursday.'))
        assert time.perf_counter()-started < .05
        assert 'pending_or_unavailable' in ctx.items[-1].text_content
        assert p.semantic_monitor is None  # No duplicate background interpretation.
        p.on_office_state('speaking')
        assert (await p.check_adaptive_progress())['status']=='pending_or_unavailable'
        await p.aclose_checks()
    asyncio.run(run())


def test_ready_unfinished_objective_blocks_goodbye_without_playout():
    async def run():
        async def analyze(t):
            return {'trusted':True,'fingerprint':fingerprint(t),
                    'decision':{'intent':'ask_followup','objective':'insurance'}}
        p=make(analyze)
        await p.on_user_turn_completed(ChatContext(),SimpleNamespace(text_content='Your visit is Thursday.'))
        await p.advisor.monitor.task
        playback=SimpleNamespace(wait_for_playout=AsyncMock(),session=SimpleNamespace(say=AsyncMock()))
        result=await p.finish_call(playback,'done','Goodbye')
        assert 'DEFERRED' in result and not p.done.is_set()
        playback.session.say.assert_not_awaited()
        p.on_patient_interrupted()
        assert (await p.check_adaptive_progress())['status']=='pending_or_unavailable'
        await p.aclose_checks()
    asyncio.run(run())


def test_completed_patient_turn_starts_background_work_without_awaiting_it():
    async def run():
        async def analyze(t):await asyncio.Event().wait()
        p=make(analyze)
        p.evidence.turns=[{'speaker':'patient','text':'No changes, please.'}]
        p.on_patient_turn_committed()
        assert p.advisor.monitor.task is not None
        assert p.semantic_monitor is None
        await p.aclose_checks()
    asyncio.run(run())


def test_historical_finish_or_followup_never_bypasses_current_close_review():
    async def run():
        from patient_line_lab.conversation import CloseDecision
        async def analyze(t):
            return {'trusted':True,'fingerprint':fingerprint(t),'decision':{
                'intent':'finish_naturally','progress':[{'id':'insurance','status':'answered'}]}}
        p=make(analyze)
        await p.on_user_turn_completed(ChatContext(),SimpleNamespace(text_content='Ask HR.'))
        await p.advisor.monitor.task
        p.evidence.turns=list(p.check_turns)
        await p.on_user_turn_completed(ChatContext(),SimpleNamespace(text_content='Wait, what plan do you have?'))
        assert p.advisor.read(p.check_turns)['intent']=='reconcile_history'
        p.close_reviewer=AsyncMock(return_value=CloseDecision(office_turn=1,
            unused_relevant_patient_fact='',reason='Required question',decision='continue',
            next_step='Answer whether you have plan details.'))
        playback=SimpleNamespace(wait_for_playout=AsyncMock(),session=SimpleNamespace(say=AsyncMock()))
        await p.finish_call(playback,'done','Goodbye')
        p.close_reviewer.assert_awaited_once()
        playback.session.say.assert_not_awaited()
        assert not p.done.is_set()
        await p.aclose_checks()
    asyncio.run(run())
