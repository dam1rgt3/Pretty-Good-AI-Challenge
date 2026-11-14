"""Initialize native resampling before concurrent audio paths start.

Temporary workaround for https://github.com/livekit/rust-sdks/issues/1614.
Do not suppress the CRT assertion: the underlying initialization race is real.
"""
import threading

from livekit import rtc

_lock = threading.Lock()
_ready = False


def warm_audio_resamplers():
    """Warm process-wide FFT caches serially, before connecting to any room."""
    global _ready
    with _lock:
        if _ready:
            return
        # Cover speech, telephone and RTC sample rates and both FFT precisions.
        for input_rate, output_rate in (
            (8000, 48000), (16000, 24000), (22050, 24000),
            (24000, 16000), (24000, 48000), (44100, 24000),
            (48000, 16000), (48000, 24000),
        ):
            frame = rtc.AudioFrame(bytes(input_rate * 2 // 10), input_rate, 1, input_rate // 10)
            for quality in rtc.AudioResamplerQuality:
                resampler = rtc.AudioResampler(input_rate, output_rate, quality=quality)
                for _ in range(5):
                    resampler.push(frame)
                resampler.flush()
        _ready = True
