from pathlib import Path

import av
import numpy as np
import pytest

from patient_line_lab.recording import RATE, encode_ogg
from patient_line_lab.recording import align_received_frames


def test_buffered_frame_burst_does_not_extend_recording_into_future():
    # 100 x 20ms frames; second half delivered together after a one-second stall.
    frames=[(i*480 if i<50 else 99*480,np.full(480,i,dtype=np.int16)) for i in range(100)]
    placed,shift=align_received_frames(frames)
    assert shift==0
    assert [start for start,_ in placed]==[i*480 for i in range(100)]
    assert placed[-1][0]+len(placed[-1][1])==2*RATE
    assert [int(data[0]) for _,data in placed]==list(range(100))


def test_real_gap_and_separate_channel_arrival_offset_are_preserved():
    data=np.ones(480,dtype=np.int16)
    placed,shift=align_received_frames([(RATE,data),(RATE+480,data),(4*RATE,data)])
    assert shift==0
    assert [start for start,_ in placed]==[RATE,RATE+480,4*RATE]


def test_ogg_contains_two_distinct_channels(tmp_path):
    t = np.arange(RATE * 2) / RATE
    samples = np.stack([np.sin(2 * np.pi * 440 * t), np.sin(2 * np.pi * 660 * t)])
    samples = (samples * 5000).astype(np.int16)
    path = tmp_path / "two-sides.ogg"
    encode_ogg(path, samples)
    with av.open(str(path)) as container:
        stream = container.streams.audio[0]
        assert stream.codec_context.channels == 2
        decoded = np.concatenate([f.to_ndarray() for f in container.decode(audio=0)], axis=1)
        assert decoded.shape[1] > RATE
        assert np.sqrt(np.mean(decoded[0] ** 2)) > 0.01
        assert np.sqrt(np.mean(decoded[1] ** 2)) > 0.01
        assert abs(np.corrcoef(decoded)[0, 1]) < 0.1


def test_evidence_check_rejects_one_track_copied_to_both_channels(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    from verify_submission import verify_audio

    tone = (5000 * np.sin(2 * np.pi * 440 * np.arange(RATE) / RATE)).astype(np.int16)
    path = tmp_path / "duplicate.ogg"
    encode_ogg(path, np.stack([tone, tone]))
    with pytest.raises(ValueError, match="Duplicated audio channels"):
        verify_audio(path, 1.0)
