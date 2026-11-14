import asyncio
from copy import deepcopy
import time

from patient_line_lab.adaptive import AdaptivePlan, BackgroundAdvisor, fingerprint


def plan():
    return AdaptivePlan(goal='Visit then insurance', patient_facts=[], boundaries=['No changes'],
        objectives=[dict(id='insurance', purpose='Verify', success='Practical step')])


def result(turns):
    return {'trusted': True, 'fingerprint': fingerprint(turns), 'decision': {
        'intent': 'finish_naturally', 'progress': [{'id': 'insurance', 'status': 'answered'}],
        'memory': {'permissions': [{'kind': 'authorize', 'channel': 'staff'}]}}}


def test_new_speech_preserves_work_but_only_exposes_history_after_commit():
    async def run():
        gate = asyncio.Event()
        started = asyncio.Event()
        snapshots = []
        async def analyze(t):
            snapshots.append(t)
            started.set()
            await gate.wait()
            return result(t)
        a = BackgroundAdvisor(plan(), analyze)
        old = [{'speaker': 'office', 'text': 'Ask HR.'}]
        a.observe(old); await started.wait()
        a.invalidate()
        gate.set(); await a.monitor.task
        assert a.read(old)['intent'] == 'continue_from_dialogue'
        new = old + [{'speaker': 'patient', 'text': 'Do not send that message.'},
                     {'speaker': 'office', 'text': 'What else?'}]
        a.observe(new)
        advice = a.read(new)
        assert advice['intent'] == 'reconcile_history'
        assert advice['authorizes_action'] is False
        assert advice['delta_turns'][0]['text'] == 'Do not send that message.'
        assert 'finish_naturally' not in str(advice)
        assert 'Latest corrections' in advice['guidance']
        assert len(snapshots) == 1  # Reading advice never waits for the queued work.
        await a.aclose()
    asyncio.run(run())


def test_prefix_rewrite_interruption_or_excessive_lag_never_reuses_history():
    async def run():
        async def analyze(t): return result(t)
        a=BackgroundAdvisor(plan(), analyze)
        old=[{'speaker':'patient','text':'Please send it.'}]
        a.observe(old);await a.monitor.task
        for modified in [
            [{'speaker':'patient','text':'Do not send it.'}],
            [{**old[0], 'interrupted':True}],
            old+[{'speaker':'office','text':'More'}]*9]:
            assert a.read(modified)['intent']=='continue_from_dialogue'
        await a.aclose()
    asyncio.run(run())


def test_scheduler_coalesces_to_latest_without_concurrent_calls():
    async def run():
        gate=asyncio.Event(); started=asyncio.Event(); seen=[]; active=0; maximum=0
        async def analyze(t):
            nonlocal active,maximum
            active+=1;maximum=max(active,maximum);seen.append(deepcopy(t));started.set()
            await gate.wait();active-=1
            return result(t)
        a=BackgroundAdvisor(plan(),analyze)
        first=[{'speaker':'office','text':'First'}]
        a.observe(first);await started.wait()
        for n in range(1,20):
            a.invalidate();a.observe(first+[{'speaker':'office','text':str(n)}])
        gate.set();await a.monitor.task
        assert maximum==1 and len(seen)==2
        assert seen[-1][-1]['text']=='19'
        assert a.read(seen[-1])['intent']=='finish_naturally'
        await a.aclose()
        assert a.monitor.current() is None
    asyncio.run(run())


def test_history_read_is_local_and_missing_interruption_flag_equals_false():
    async def run():
        async def analyze(t):return result(t)
        a=BackgroundAdvisor(plan(),analyze)
        old=[{'speaker':'office','text':'Ask HR.'}]
        a.observe(old);await a.monitor.task
        committed=[{**old[0],'interrupted':False,'elapsed_seconds':3.2}]
        assert fingerprint(old)==fingerprint(committed)
        assert a.read(committed)['intent']=='finish_naturally'
        latest=committed+[{'speaker':'office','text':'Correction, contact benefits.'}]
        start=time.perf_counter()
        for _ in range(100):
            assert a.read(latest)['intent']=='reconcile_history'
        assert time.perf_counter()-start < .1
        await a.aclose()
    asyncio.run(run())


def test_failed_update_retains_only_historical_context():
    async def run():
        async def analyze(t):
            if len(t)>1:raise RuntimeError('Injected outage')
            return result(t)
        a=BackgroundAdvisor(plan(),analyze)
        old=[{'speaker':'office','text':'Ask HR.'}]
        a.observe(old);await a.monitor.task
        latest=old+[{'speaker':'office','text':'Correction: contact benefits instead.'}]
        a.observe(latest);await a.monitor.task
        advice=a.read(latest)
        assert advice['intent']=='reconcile_history'
        assert advice['delta_turns'][-1]==latest[-1]
        assert advice['authorizes_action'] is False
        await a.aclose()
    asyncio.run(run())


def test_timeout_does_not_starve_latest_queued_snapshot():
    async def run():
        started=asyncio.Event()
        async def analyze(t):
            if len(t)==1:
                started.set();await asyncio.Event().wait()
            return result(t)
        a=BackgroundAdvisor(plan(),analyze,timeout=.01)
        old=[{'speaker':'office','text':'Checking.'}]
        a.observe(old);await started.wait()
        latest=old+[{'speaker':'office','text':'Ask HR.'}]
        a.observe(latest);await a.monitor.task
        assert a.read(latest)['intent']=='finish_naturally'
        await a.aclose()
    asyncio.run(run())
