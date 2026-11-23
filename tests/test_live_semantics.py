import asyncio
import time
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock
from livekit.agents.llm import ChatContext
from patient_line_lab.agent import Patient
from patient_line_lab.semantic_monitor import SemanticMonitor
from patient_line_lab.conversation import CloseDecision


def patient():
    return Patient('test',asyncio.Event(),SimpleNamespace(turns=[],event=Mock()))


def test_hook_never_waits_for_extractor_and_close_cache_is_local():
    async def run():
        p=patient();gate=asyncio.Event()
        async def analyze(turns):
            await gate.wait()
            return {'extraction':{'events':[],'uncertainties':[]},'findings':[]}
        p.semantic_monitor=SemanticMonitor(analyze,p.evidence.event)
        start=time.perf_counter()
        await p.on_user_turn_completed(ChatContext(),SimpleNamespace(text_content='How can I help?'))
        assert time.perf_counter()-start < .05
        assert (await p.check_conversation())['status']=='pending_or_unavailable'
        gate.set();await p.semantic_monitor.task
        assert (await p.check_conversation())['status']=='ready'
        p.on_office_state('speaking')
        assert (await p.check_conversation())['status']=='pending_or_unavailable'
        await p.aclose_checks()
    asyncio.run(run())


def test_previous_decision_only_reaches_immediately_following_uninterrupted_exchange():
    m = SemanticMonitor(None, None)
    office = dict(speaker='office', text='The notice names the dispensing branch.')
    reply = dict(speaker='patient', text='What if it names my old branch?')
    answer = dict(speaker='office', text='Call the old branch about available options.')
    hint = {'office_quote':'dispensing branch', 'decision':'Which branch can I reach?'}
    m.previous_followup = ([office], hint)
    assert m.preceding_decision([office, reply, answer]) == hint
    assert m.preceding_decision([office, dict(reply, interrupted=True), answer]) is None
    assert m.preceding_decision([dict(office, text='Changed'), reply, answer]) is None
    assert m.preceding_decision([office, reply, answer, reply, answer]) is None


def test_uncancellable_old_result_cannot_replace_new_snapshot():
    async def run():
        entered=asyncio.Event();release=asyncio.Event();events=[]
        async def analyze(turns):
            if turns[0]['text']=='old':
                entered.set()
                try: await release.wait()
                except asyncio.CancelledError: await release.wait()
            return {'label':turns[0]['text']}
        m=SemanticMonitor(analyze,lambda k,**v:events.append(k))
        m.submit([{'text':'old'}]);await entered.wait()
        m.submit([{'text':'new'}]);await m.task
        release.set();await asyncio.sleep(.01)
        assert m.current()=={'label':'new'} and 'semantic_result_discarded' in events
        await m.aclose()
    asyncio.run(run())


def test_stale_close_review_cannot_speak_or_hang_up():
    async def run():
        p=patient();entered=asyncio.Event();release=asyncio.Event()
        p.check_turns=[{'speaker':'office','text':'Done.'}]
        async def review(*args):
            entered.set();await release.wait()
            return CloseDecision(office_turn=0,unused_relevant_patient_fact='',reason='Done',decision='finish',next_step='')
        p.close_reviewer=review
        ctx=SimpleNamespace(wait_for_playout=AsyncMock(),session=SimpleNamespace(say=AsyncMock()))
        task=asyncio.create_task(p.finish_call(ctx,'Done','Goodbye.'));await entered.wait()
        p.on_office_state('speaking');release.set()
        assert 'DEFERRED' in await task
        ctx.session.say.assert_not_awaited();assert not p.done.is_set()
    asyncio.run(run())


def test_interrupted_closing_keeps_call_open_and_accepts_new_turn():
    async def run():
        p=patient()
        async def say(*args,**kwargs):
            assert kwargs['allow_interruptions']
            p.on_office_state('speaking')
            await p.on_user_turn_completed(ChatContext(),SimpleNamespace(text_content='Wait, I have a correction.'))
        ctx=SimpleNamespace(wait_for_playout=AsyncMock(),session=SimpleNamespace(say=say))
        assert 'DEFERRED' in await p.finish_call(ctx,'Done','Goodbye.')
        assert not p.done.is_set() and not p.closing
        assert p.check_turns[-1]['text']=='Wait, I have a correction.'
    asyncio.run(run())


def test_semantic_guard_cannot_be_bypassed_by_repeated_finish_same_turn():
    async def run():
        p=patient()
        result={'findings':[dict(code='conditional_permission_unresolved',entity='routine_visit',field='action',
            status='needs_semantic_review',recovery_turn=None)],'extraction':{'events':[],'uncertainties':[]}}
        p.semantic_monitor=SimpleNamespace(current=lambda:result)
        ctx=SimpleNamespace(wait_for_playout=AsyncMock(),session=SimpleNamespace(say=AsyncMock()))
        assert 'DEFERRED' in await p.finish_call(ctx,'Canceled','Goodbye.')
        assert 'wait for the office' in await p.finish_call(ctx,'Canceled','Goodbye.')
        ctx.session.say.assert_not_awaited()
        assert not p.done.is_set()
    asyncio.run(run())


def test_extractor_timeout_fails_open_for_speech_not_as_clearance():
    async def run():
        p=patient()
        async def analyze(turns): await asyncio.Event().wait()
        p.semantic_monitor=SemanticMonitor(analyze,p.evidence.event,timeout=.01)
        await p.on_user_turn_completed(ChatContext(),SimpleNamespace(text_content='An answer.'))
        await p.semantic_monitor.task
        assert (await p.check_conversation())['status']=='pending_or_unavailable'
        assert any(c.args[0]=='semantic_unavailable' for c in p.evidence.event.call_args_list)
        await p.aclose_checks()
    asyncio.run(run())


def test_failed_grounding_is_logged_but_never_exposed_as_ready():
    async def run():
        events=[]
        async def analyze(turns):
            return {'trusted':False,'validation_error':'Wrong speaker','extraction':{},'findings':[]}
        monitor=SemanticMonitor(analyze,lambda k,**v:events.append((k,v)))
        monitor.submit([{'text':'example'}]);await monitor.task
        assert monitor.current() is None
        assert events[0][1]['validation_error']=='Wrong speaker'
        await monitor.aclose()
    asyncio.run(run())


def test_concurrent_closing_runs_only_one_review_and_one_goodbye():
    async def run():
        p=patient();entered=asyncio.Event();release=asyncio.Event()
        p.check_turns=[{'speaker':'office','text':'Done.'}]
        async def review(*args):
            entered.set();await release.wait()
            return CloseDecision(office_turn=0,unused_relevant_patient_fact='',reason='Done',decision='finish',next_step='')
        p.close_reviewer=AsyncMock(side_effect=review)
        ctx=SimpleNamespace(wait_for_playout=AsyncMock(),session=SimpleNamespace(say=AsyncMock()))
        first=asyncio.create_task(p.finish_call(ctx,'Done','Goodbye.'));await entered.wait()
        await p.finish_call(ctx,'Done','Goodbye.')
        release.set();await first
        assert p.done.is_set();p.close_reviewer.assert_awaited_once();ctx.session.say.assert_awaited_once()
    asyncio.run(run())


def test_provider_playout_failure_does_not_mark_call_complete():
    class FailedHandle:
        interrupted=False
        def __await__(self):
            async def wait(): pass
            return wait().__await__()
        def exception(self): return RuntimeError('synthetic provider failure')
    async def run():
        p=patient()
        ctx=SimpleNamespace(wait_for_playout=AsyncMock(),session=SimpleNamespace(say=lambda *a,**k:FailedHandle()))
        assert 'audio failed' in await p.finish_call(ctx,'Done','Goodbye.')
        assert not p.done.is_set()
    asyncio.run(run())
