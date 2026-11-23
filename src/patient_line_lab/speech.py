"""One speech configuration for the live caller and no-phone rehearsals."""
from livekit.agents import inference


def build_stt(cfg, *, http_session=None):
    if cfg.stt == "elevenlabs/scribe_v2":
        from livekit.plugins import elevenlabs
        return elevenlabs.STT(model="scribe_v2", language_code="en", tag_audio_events=False,
                              api_key=cfg.eleven_key, http_session=http_session)
    return inference.STT(model=cfg.stt, language="en", http_session=http_session)


def build_tts(cfg, *, http_session=None):
    speed = getattr(cfg, 'tts_speed', 1.0)
    if not 0.6 <= speed <= 1.5:
        raise ValueError('TTS_SPEED must be between 0.6 and 1.5')
    if cfg.tts.startswith('elevenlabs/'):
        if not 0.7 <= speed <= 1.2:
            raise ValueError('ElevenLabs TTS_SPEED must be between 0.7 and 1.2')
        if not getattr(cfg, 'eleven_key', ''):
            raise ValueError('Set ELEVEN_API_KEY locally before selecting ElevenLabs TTS')
        from livekit.plugins import elevenlabs
        return elevenlabs.TTS(model=cfg.tts.split('/',1)[1], voice_id=cfg.voice,
            api_key=cfg.eleven_key, http_session=http_session,
            voice_settings=elevenlabs.VoiceSettings(stability=0.5,
                similarity_boost=0.75, speed=speed))
    kwargs = dict(model=cfg.tts, voice=cfg.voice, http_session=http_session)
    if cfg.tts.startswith('cartesia/sonic-3'):
        kwargs['extra_kwargs'] = {'speed': speed}
    elif speed != 1.0:
        raise ValueError('Explicit pace control is currently implemented for Cartesia Sonic 3 only')
    return inference.TTS(**kwargs)
