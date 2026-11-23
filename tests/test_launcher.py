import asyncio
from pathlib import Path
from types import SimpleNamespace
import pytest
from livekit import api

from patient_line_lab.cli import dispatch_call
from patient_line_lab.evidence import write_json


def test_manifest_lock_after_answer_does_not_end_call_or_redispatch(monkeypatch, tmp_path):
    import patient_line_lab.cli as launcher
    log = []
    clock = [0]
    reads = []
    manifest = tmp_path / "manifest.json"
    cfg = SimpleNamespace(url="wss://example.test", api_key="test", api_secret="test", max_seconds=240)

    async def ready(*args):
        log.append("ready")

    async def dispatch(*args):
        log.append("dispatch")

    async def delete(*args):
        assert (tmp_path / "finished").exists()
        log.append("delete")

    async def close():
        log.append("close")

    async def tick(seconds):
        clock[0] += 1
        if clock[0] == 96:
            (tmp_path / "finished").touch()

    def read_state(self, **kwargs):
        assert self == manifest
        reads.append(clock[0])
        if len(reads) == 1:
            raise PermissionError("file is being replaced")
        return '{"status":"connected"}'

    client = SimpleNamespace(agent_dispatch=SimpleNamespace(create_dispatch=dispatch),
                             room=SimpleNamespace(delete_room=delete), aclose=close)
    monkeypatch.setattr(launcher, "time", SimpleNamespace(monotonic=lambda: clock[0]))
    monkeypatch.setattr(launcher, "asyncio", SimpleNamespace(sleep=tick))
    monkeypatch.setattr(launcher, "require_speech_ready", ready)
    monkeypatch.setattr(api, "LiveKitAPI", lambda **kwargs: client)
    monkeypatch.setattr(Path, "read_text", read_state)
    asyncio.run(dispatch_call(cfg, "66-pt-authorization-visit-count", tmp_path))
    assert log == ["ready", "dispatch", "delete", "close"]
    assert reads == [91, 92]


def test_worker_exit_is_detected_and_deleted_room_is_safe(monkeypatch, tmp_path):
    calls = []

    async def ready(cfg, directory):
        calls.append('speech-ready')

    monkeypatch.setattr('patient_line_lab.cli.require_speech_ready', ready)

    async def create(request):
        calls.append("dispatch")

    async def delete(request):
        calls.append("delete")
        raise api.TwirpError(code="not_found", msg="already deleted", status=404)

    async def close():
        calls.append("close")

    client = SimpleNamespace(agent_dispatch=SimpleNamespace(create_dispatch=create),
                             room=SimpleNamespace(delete_room=delete), aclose=close)
    monkeypatch.setattr(api, "LiveKitAPI", lambda **kwargs: client)
    cfg = SimpleNamespace(url="wss://example.test", api_key="test", api_secret="test", max_seconds=240)
    process = SimpleNamespace(poll=lambda: 1, returncode=1)
    write_json(tmp_path / "manifest.json", {"status": "queued"})
    with pytest.raises(RuntimeError, match="Worker exited unexpectedly"):
        asyncio.run(dispatch_call(cfg, "01-schedule", tmp_path, process))
    assert calls == ["speech-ready", "dispatch", "delete", "close"]


def test_failed_provider_check_never_constructs_dispatch_client(monkeypatch, tmp_path):
    import patient_line_lab.speech_readiness as readiness

    async def unavailable(cfg):
        return {'ok': False, 'telephone_calls': 0,
                'checks': {'stt': {'ok': False, 'errors': [{'status': 429}]}}}

    monkeypatch.setattr(readiness, 'check_speech', unavailable)
    def forbidden(**kwargs):
        pytest.fail('Cloud client must not be created before speech readiness passes')
    monkeypatch.setattr(api, 'LiveKitAPI', forbidden)
    with pytest.raises(RuntimeError, match='no agent dispatched or phone dialed'):
        asyncio.run(dispatch_call(SimpleNamespace(), '29-adaptive-records-pickup', tmp_path))
    assert '429' in (tmp_path / 'speech-readiness.json').read_text()
