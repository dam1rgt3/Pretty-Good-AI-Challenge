"""A read-only room participant captures the audio actually published by both sides.

No cloud storage account is needed. Arrival timestamps give an approximate shared
timeline, not sample-accurate network synchronization. Keep separate channels for QA.
"""
import asyncio
import json
from fractions import Fraction
from pathlib import Path
import time

import av
import numpy as np
from livekit import api, rtc

RATE = 24000


def align_received_frames(chunks):
    """Place buffered frames backwards from arrival deadlines, preserving samples.

    Frames may arrive in bursts after an event-loop stall. A forward max(cursor,
    arrival) permanently shifts every subsequent frame into the future. Walking
    backwards makes room for the queued frames before their latest arrival while
    retaining gaps where no frames were delivered. Arrival timing is still approximate.
    """
    aligned=[]
    next_start=None
    for arrived,data in reversed(chunks):
        start=arrived if next_start is None else min(arrived,next_start-len(data))
        aligned.append((start,data))
        next_start=start
    aligned.reverse()
    shift=max(0,-aligned[0][0]) if aligned else 0
    return [(start+shift,data) for start,data in aligned],shift


def encode_ogg(path: Path, samples: np.ndarray):
    """Encode stereo int16 samples (2 x N) as OGG/Opus using bundled PyAV codecs."""
    with av.open(str(path), "w", format="ogg") as container:
        stream = container.add_stream("libopus", rate=RATE)
        stream.layout = "stereo"
        stream.bit_rate = 64000
        for offset in range(0, samples.shape[1], 480):
            block = samples[:, offset:offset + 480]
            packed = np.ascontiguousarray(block.T.reshape(1, -1))
            frame = av.AudioFrame.from_ndarray(packed, format="s16", layout="stereo")
            frame.sample_rate = RATE
            frame.pts = offset
            frame.time_base = Fraction(1, RATE)
            for packet in stream.encode(frame):
                container.mux(packet)
        for packet in stream.encode(None):
            container.mux(packet)


class Recorder:
    def __init__(self, cfg, room_name: str, directory: Path, origin: float):
        self.cfg, self.room_name, self.directory, self.origin = cfg, room_name, directory, origin
        self.room = rtc.Room()
        self.tasks = []
        self.streams = []
        self.chunks = {"patient": [], "office": []}
        self.errors = []
        self.seen = set()
        self.capacity = (cfg.max_seconds + 120) * RATE

    async def start(self):
        @self.room.on("track_subscribed")
        def subscribed(track, publication, participant):
            if track.kind != rtc.TrackKind.KIND_AUDIO or publication.sid in self.seen:
                return
            self.seen.add(publication.sid)
            side = "office" if participant.identity == "office" else "patient"
            self.tasks.append(asyncio.create_task(self._capture(track, side)))

        token = (api.AccessToken(self.cfg.api_key, self.cfg.api_secret)
                 .with_identity("evidence-recorder")
                 .with_grants(api.VideoGrants(room_join=True, room=self.room_name,
                                             can_publish=False, can_subscribe=True))
                 .to_jwt())
        await self.room.connect(self.cfg.url, token)

    async def _capture(self, track, side):
        stream = rtc.AudioStream(track, sample_rate=RATE, num_channels=1)
        self.streams.append(stream)
        try:
            async for item in stream:
                samples = np.frombuffer(item.frame.data, dtype=np.int16).copy()
                # Save arrival deadlines; resolve buffered bursts when rendering.
                arrived = int((time.monotonic() - self.origin) * RATE) - len(samples)
                if arrived + len(samples) > self.capacity:
                    self.errors.append(f"{side}: recording capacity exceeded")
                    break
                self.chunks[side].append((arrived, samples))
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            self.errors.append(f"{side}: {type(exc).__name__}")
        finally:
            await stream.aclose()

    async def stop(self):
        await self.room.disconnect()
        for task in self.tasks:
            task.cancel()
        await asyncio.gather(*self.tasks, return_exceptions=True)
        timing_shifts={}
        timeline={}
        for side,chunks in self.chunks.items():
            self.chunks[side],shift=align_received_frames(chunks)
            timing_shifts[side]=round(shift/RATE,3)
            timeline[side]=[{'arrival_start_seconds':round(arrived/RATE,6),
                             'placed_start_seconds':round(start/RATE,6),'samples':len(data)}
                            for (arrived,_),(start,data) in zip(chunks,self.chunks[side])]
        (self.directory/'recording-timeline.json').write_text(json.dumps(timeline),encoding='utf8')
        length = max((start + len(data) for chunks in self.chunks.values()
                      for start, data in chunks), default=0)
        if not length:
            return {"both_sides": False, "errors": self.errors + ["No audio captured"]}
        audio = np.zeros((2, length), dtype=np.int16)
        audible = {}
        for channel, side in enumerate(("patient", "office")):
            for start, data in self.chunks[side]:
                audio[channel, start:start + len(data)] = data
            audible[side] = bool(np.count_nonzero(np.abs(audio[channel].astype(np.int32)) > 100) > RATE / 10)
        await asyncio.to_thread(encode_ogg, self.directory / "conversation.ogg", audio)
        return {"both_sides": all(audible.values()), "audible": audible,
                "duration_seconds": round(length / RATE, 3),
                "channels": {"left": "patient", "right": "office"},
                "timing": "approximate reverse arrival-deadline alignment",
                "origin_shift_seconds": timing_shifts, "errors": self.errors}
