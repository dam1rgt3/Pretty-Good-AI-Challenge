"""Bounded background extraction. Never emits speech or mutates a live chat context."""
import asyncio
from copy import deepcopy
import time
from .extraction import extract, validate_extraction


class SemanticMonitor:
    def __init__(self, analyze, emit, timeout=15):
        self.analyze, self.emit, self.timeout = analyze, emit, timeout
        self.revision = 0
        self.result = None
        self.task = None
        self.tasks = set()
        self.closed = False
        self.previous_followup = None

    def invalidate(self):
        self.revision += 1
        self.result = None
        if self.task and not self.task.done():
            self.task.cancel()

    def submit(self, turns):
        if self.closed:
            return
        self.invalidate()
        revision = self.revision
        if len(self.tasks) >= 2:
            self.emit('semantic_capacity_skip', revision=revision)
            return
        snapshot = deepcopy(turns)
        async def run():
            started = time.perf_counter()
            try:
                async with asyncio.timeout(self.timeout):
                    result = await self.analyze(snapshot)
                if self.closed or revision != self.revision:
                    self.emit('semantic_result_discarded', revision=revision)
                    return
                self.result = result
                if result.get('trusted') and result.get('followup'):
                    self.previous_followup = (snapshot, result['followup'])
                else:
                    self.previous_followup = None
                self.emit('semantic_result', revision=revision,
                          seconds=round(time.perf_counter()-started,3), **result)
            except asyncio.CancelledError:
                self.emit('semantic_cancelled', revision=revision)
            except Exception as exc:
                self.emit('semantic_unavailable', revision=revision,error_type=type(exc).__name__)
        self.task = asyncio.create_task(run(), name=f'semantic-{revision}')
        self.tasks.add(self.task)
        self.task.add_done_callback(self.tasks.discard)

    def current(self):
        return self.result if not self.closed and self.result and self.result.get('trusted',True) else None

    def preceding_decision(self, turns):
        """Historical context for the very next exchange; never retry an old suggestion."""
        if self.closed or not self.previous_followup:
            return None
        source, hint = self.previous_followup
        if len(turns) != len(source) + 2:
            return None
        if any((a.get('speaker'), a.get('text'), bool(a.get('interrupted'))) !=
               (b.get('speaker'), b.get('text'), bool(b.get('interrupted')))
               for a, b in zip(source, turns)):
            return None
        reply, office = turns[-2:]
        if reply['speaker'] == 'patient' and office['speaker'] == 'office' and not reply.get('interrupted'):
            return hint

    async def aclose(self):
        self.closed = True
        self.previous_followup = None
        self.invalidate()
        for task in list(self.tasks):
            task.cancel()
        if self.tasks:
            await asyncio.gather(*list(self.tasks),return_exceptions=True)


def model_analyzer(client, model, context, calendar, scenario=None):
    async def analyze(turns):
        result, usage = await extract(client, model, turns, context, calendar, scenario)
        try:
            state = validate_extraction(result, turns, context, calendar)
        except ValueError as exc:
            return {'trusted':False,'validation_error':str(exc),'extraction':result.model_dump(),
                    'findings':[],'usage':usage}
        hint = getattr(result, 'followup', None)
        return {'extraction':result.model_dump(exclude={'followup'}), 'findings':[f.model_dump() for f in state.findings],
                'followup':hint.grounded(turns, scenario.values()) if hint and scenario else None,
                'usage':usage,'trusted':True}
    return analyze
