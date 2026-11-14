"""One in-flight interpretation plus one coalesced latest snapshot.

New speech must revoke actionable advice, not erase evidence-backed history.
The caller never awaits this worker; source snapshots travel with every result.
"""
import asyncio
from copy import deepcopy
import time


class AdaptiveMonitor:
    def __init__(self, analyze, emit, timeout=20):
        self.analyze, self.emit, self.timeout = analyze, emit, timeout
        self.task = None
        self.pending = None
        self.result = None
        self.closed = False
        self.revision = 0

    def submit(self, turns):
        if self.closed:
            return
        self.revision += 1
        self.pending = (self.revision, deepcopy(turns))
        if self.task is None or self.task.done():
            self.task = asyncio.create_task(self._drain(), name='adaptive-analysis')
        else:
            self.emit('adaptive_coalesced', revision=self.revision)

    async def _drain(self):
        while self.pending is not None and not self.closed:
            revision, snapshot = self.pending
            self.pending = None
            started = time.perf_counter()
            self.emit('semantic_started', revision=revision, source_turn_count=len(snapshot),
                      source_characters=sum(len(t.get('text','')) for t in snapshot))
            try:
                async with asyncio.timeout(self.timeout):
                    result = await self.analyze(snapshot)
                if self.closed:
                    return
                if result.get('trusted', False):
                    self.result = {**result, '_source_turns': snapshot}
                self.emit('semantic_result', revision=revision,
                          seconds=round(time.perf_counter()-started, 3), **result)
            except asyncio.CancelledError:
                self.emit('semantic_cancelled', revision=revision)
                raise
            except Exception as exc:
                self.emit('semantic_unavailable', revision=revision, error_type=type(exc).__name__,
                          seconds=round(time.perf_counter()-started,3), timeout_seconds=self.timeout,
                          source_turn_count=len(snapshot))

    def current(self):
        return self.result if not self.closed else None

    async def aclose(self):
        self.closed = True
        self.pending = None
        self.result = None
        if self.task and not self.task.done():
            self.task.cancel()
        if self.task:
            await asyncio.gather(self.task, return_exceptions=True)
