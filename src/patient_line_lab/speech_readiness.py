"""Bounded provider checks before dispatch. No room or telephone operations."""
import asyncio
from datetime import datetime, timezone
import hashlib
from pathlib import Path
import re
import time
import wave

import aiohttp
from livekit import rtc
from livekit.agents import APIConnectOptions, inference, stt

from .audio_startup import warm_audio_resamplers


FIXTURE = Path(__file__).parent / 'assets' / 'readiness-greeting.wav'


def error_details(exc):
    """Keep diagnostic types/statuses, never provider strings or auth headers."""
    result, seen = [], set()
    while exc is not None and id(exc) not in seen:
        seen.add(id(exc))
        result.append({'type': type(exc).__name__,
                       'status': getattr(exc, 'status_code', getattr(exc, 'status', None))})
        exc = exc.__cause__ or exc.__context__
    return result


def matches_greeting(text):
    words = set(re.findall(r'[a-z]+', text.lower()))
    return {'hello', 'help', 'today'} <= words


async def check_stt(cfg, http_session):
    warm_audio_resamplers()
    with wave.open(str(FIXTURE), 'rb') as source:
        if source.getnchannels() != 1 or source.getsampwidth() != 2:
            raise ValueError('Readiness fixture must be mono PCM16')
        rate = source.getframerate()
        pcm = source.readframes(source.getnframes())
    engine = inference.STT(model=cfg.stt, language='en', http_session=http_session)
    finals = []
    try:
        async with asyncio.timeout(18):
            async with engine.stream(conn_options=APIConnectOptions(max_retry=0, timeout=8)) as stream:
                async def feed():
                    size = rate // 50
                    for offset in range(0, len(pcm), size * 2):
                        block = pcm[offset:offset + size * 2].ljust(size * 2, b'\0')
                        stream.push_frame(rtc.AudioFrame(block, rate, 1, size))
                        await asyncio.sleep(.02)
                    stream.end_input()
                feeder = asyncio.create_task(feed())
                try:
                    async for event in stream:
                        if event.type == stt.SpeechEventType.FINAL_TRANSCRIPT and event.alternatives:
                            finals.append(event.alternatives[0].text)
                finally:
                    feeder.cancel()
                    await asyncio.gather(feeder, return_exceptions=True)
    finally:
        await engine.aclose()
    return {'ok': matches_greeting(' '.join(finals)), 'model': cfg.stt,
            'final_transcripts': finals,
            'fixture_sha256': hashlib.sha256(FIXTURE.read_bytes()).hexdigest()}


async def check_tts(cfg, http_session):
    engine = inference.TTS(model=cfg.tts, voice=cfg.voice, http_session=http_session)
    samples, audible = 0, False
    try:
        async with asyncio.timeout(18):
            async with engine.synthesize('Speech readiness check.',
                    conn_options=APIConnectOptions(max_retry=0, timeout=8)) as stream:
                async for event in stream:
                    samples += event.frame.samples_per_channel
                    audible |= any(abs(sample) > 100 for sample in event.frame.data)
    finally:
        await engine.aclose()
    return {'ok': samples > 0 and audible, 'model': cfg.tts, 'samples': samples,
            'audible': audible, 'output': 'discarded; no speaker or telephone'}


async def check_speech(cfg):
    result = {'checked_at_utc': datetime.now(timezone.utc).isoformat(),
              'telephone_calls': 0, 'ok': False, 'checks': {}}
    start = time.monotonic()
    async with aiohttp.ClientSession() as http_session:
        for name, check in [('stt', check_stt), ('tts', check_tts)]:
            try:
                result['checks'][name] = await check(cfg, http_session)
            except Exception as exc:
                result['checks'][name] = {'ok': False, 'errors': error_details(exc)}
            if not result['checks'][name]['ok']:
                break  # Fail closed; do not retry an unavailable/quota-limited service.
        else:
            result['ok'] = True
    result['seconds'] = round(time.monotonic() - start, 3)
    return result


async def require_speech_ready(cfg, directory):
    from .evidence import write_json
    result = await check_speech(cfg)
    write_json(directory / 'speech-readiness.json', result)
    if not result['ok']:
        raise RuntimeError('Speech readiness failed; no agent dispatched or phone dialed. '
                           'See speech-readiness.json for provider status; resolve quota/availability first.')
