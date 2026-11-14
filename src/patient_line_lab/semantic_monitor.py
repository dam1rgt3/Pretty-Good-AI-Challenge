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

    async def aclose(self):
        self.closed = True
        self.invalidate()
        for task in list(self.tasks):
            task.cancel()
        if self.tasks:
            await asyncio.gather(*list(self.tasks),return_exceptions=True)


def model_analyzer(client, model, context, calendar):
    async def analyze(turns):
        result, usage = await extract(client, model, turns, context, calendar)
        try:
            state = validate_extraction(result, turns, context, calendar)
        except ValueError as exc:
            return {'trusted':False,'validation_error':str(exc),'extraction':result.model_dump(),
                    'findings':[],'usage':usage}
        return {'extraction':result.model_dump(), 'findings':[f.model_dump() for f in state.findings],
                'usage':usage,'trusted':True}
    return analyze
