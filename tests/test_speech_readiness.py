import asyncio
from types import SimpleNamespace

from patient_line_lab import speech_readiness as readiness


def test_credit_failure_stops_before_tts_and_redacts_error(monkeypatch):
    calls = []
    async def stt(cfg, session):
        calls.append('stt')
        exc = RuntimeError('secret credential and provider URL')
        exc.status_code = 429
        raise exc
    async def tts(cfg, session):
        calls.append('tts')
        raise AssertionError('Must not continue after failed STT')
    monkeypatch.setattr(readiness, 'check_stt', stt)
    monkeypatch.setattr(readiness, 'check_tts', tts)
    result = asyncio.run(readiness.check_speech(SimpleNamespace()))
    assert not result['ok']
    assert calls == ['stt']
    assert result['checks']['stt']['errors'][0]['status'] == 429
    assert 'secret' not in str(result)


def test_both_audio_services_must_pass(monkeypatch):
    calls = []
    async def stt(cfg, session):
        calls.append('stt')
        return {'ok': True}
    async def tts(cfg, session):
        calls.append('tts')
        return {'ok': False, 'samples': 0}
    monkeypatch.setattr(readiness, 'check_stt', stt)
    monkeypatch.setattr(readiness, 'check_tts', tts)
    assert not asyncio.run(readiness.check_speech(SimpleNamespace()))['ok']
    assert calls == ['stt', 'tts']
    async def audible(cfg, session):
        return {'ok': True, 'samples': 24000}
    monkeypatch.setattr(readiness, 'check_tts', audible)
    assert asyncio.run(readiness.check_speech(SimpleNamespace()))['ok']


def test_greeting_requires_content_not_just_connection_or_blank_transcript():
    assert readiness.matches_greeting('Hello, how can I help you today?')
    assert not readiness.matches_greeting('')
    assert not readiness.matches_greeting('Hello.')


def test_packaged_fixture_is_mono_pcm():
    import wave
    with wave.open(str(readiness.FIXTURE), 'rb') as audio:
        assert audio.getnchannels() == 1
        assert audio.getsampwidth() == 2
        assert audio.getnframes() > audio.getframerate()
