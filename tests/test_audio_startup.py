"""Exercise native resampling after serial initialization in a fresh process."""
import subprocess
import sys


def test_warmed_native_resamplers_work_concurrently():
    code = '''
from concurrent.futures import ThreadPoolExecutor
from threading import Barrier
from livekit import rtc
from patient_line_lab.audio_startup import warm_audio_resamplers
warm_audio_resamplers()
barrier = Barrier(8)
def convert(i):
    barrier.wait()
    source, target = [(48000, 16000), (24000, 48000), (44100, 24000), (16000, 24000)][i % 4]
    r = rtc.AudioResampler(source, target)
    frame = rtc.AudioFrame(bytes(source * 2 // 10), source, 1, source // 10)
    result = []
    for _ in range(5):
        result.extend(r.push(frame))
    result.extend(r.flush())
    assert abs(sum(f.samples_per_channel for f in result) - target // 2) <= 1
with ThreadPoolExecutor(max_workers=8) as pool:
    list(pool.map(convert, range(8)))
'''
    result = subprocess.run([sys.executable, '-X', 'faulthandler', '-c', code],
                            capture_output=True, text=True, timeout=30)
    assert result.returncode == 0, result.stderr
