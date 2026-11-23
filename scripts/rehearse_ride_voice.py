"""No-phone ride rehearsal using the phone worker's caller, analyzer and turn hooks."""
import argparse
import asyncio
from collections import deque
from dataclasses import replace
import io
import json
from pathlib import Path
import time
from typing import Literal
from unittest.mock import patch
import wave

import numpy as np
from livekit import api, rtc
from livekit.agents import inference
from livekit.agents.utils import http_context
from livekit.agents.voice.io import AudioInput, AudioOutput, AudioOutputCapabilities
from pydantic import BaseModel, Field

from patient_line_lab.agent import build_caller, new_analysis_client
from patient_line_lab.config import ROOT, Settings
from patient_line_lab.evidence import Evidence, write_json
from patient_line_lab.scenarios import scenarios


RATE = 24000


class PacedInput(AudioInput):
    """Feed 20 ms frames at the same pace as an office audio stream."""

    def __init__(self):
        super().__init__(label="synthetic-office-no-phone")
        self.blocks = deque()
        self.deadline = time.perf_counter()

    def inject(self, pcm):
        self.blocks.extend(pcm[i:i + 480].tobytes().ljust(960, b"\0")
                           for i in range(0, len(pcm), 480))

    async def __anext__(self):
        self.deadline = max(self.deadline + 0.02, time.perf_counter())
        await asyncio.sleep(max(0, self.deadline - time.perf_counter()))
        data = self.blocks.popleft() if self.blocks else bytes(960)
        return rtc.AudioFrame(data, RATE, 1, 480)


async def synthesize(cfg, text):
    """Generate the simulated office side using its separately selected voice."""
    tts = inference.TTS(model=cfg.tts, voice=cfg.voice)
    frames = []
    try:
        async with tts.synthesize(text) as stream:
            async for event in stream:
                frames.append(event.frame)
    finally:
        await tts.aclose()
    if not frames:
        raise RuntimeError("The office voice produced no audio")
    rate = frames[0].sample_rate
    pcm = np.concatenate([np.frombuffer(f.data, dtype=np.int16) for f in frames])
    if rate != RATE:
        positions = np.arange(int(len(pcm) * RATE / rate)) * rate / RATE
        pcm = np.interp(positions, np.arange(len(pcm)), pcm).astype(np.int16)
    return pcm


CASES = ("workable-first", "conflict-and-repair", "office-limitation", "interrupted")
OFFICE = {
    "greeting": "Thanks for calling the clinic. How can I help you today?",
    "repeat": "Sorry, I missed the beginning. Could you tell me your name and what you're calling about again?",
    "ride": "Sure. What's the earliest you could get to the front desk?",
    "conflict": "I have a three forty-five visit. Check-in is at three fifteen. Would that timing work for you?",
    "workable": "I have a three forty-five visit. Check-in is at three thirty. Would that timing work for you?",
    "limitation": "I can't see the openings from here. The scheduling desk can check the times. For a routine visit, please check in fifteen minutes before the start.",
    "end": "Of course. These are just options. I haven't booked anything.",
}


class HeardReply(BaseModel):
    identified_self_by_full_name: bool
    explained_visit_goal: bool
    stated_earliest_arrival_330: bool
    timing: Literal["can_make_it", "cannot_make_it", "unclear"]
    timing_quote: str
    booking_authorization_quote: str = Field(description=(
        "Exact patient words explicitly asking to reserve, hold or book, or agreeing to the "
        "office's explicit offer to book. Empty for availability questions, requests for "
        "different times, confirming a time fits, declining a slot or asking about logistics."
    ))
    accepts_office_fallback: bool = Field(description=(
        "When the office explains that slots are unavailable and gives a practical next step, "
        "true if the patient accepts it or simply thanks the office and signs off. No recap is "
        "needed. False if the patient invents a slot/booking, disputes the limit or is still asking."
    ))
    farewell: bool


async def interpret(client, model, office, spoken):
    result = await client.chat.completions.parse(
        model=model, reasoning_effort="low", response_format=HeardReply,
        messages=[
            {"role": "system", "content": (
                "Describe only the patient's independently transcribed words, in context of the single "
                "office utterance. The office is fictional. Timing means the patient's own assessment of "
                "the specific offered timing; count an unambiguous request for a later check-in because "
                "the offered one is too early as cannot_make_it. Cite the exact patient substring in "
                "timing_quote, or use empty for unclear. Earliest arrival means the patient actually "
                "expressed 3:30 as the earliest physical arrival, not just repeated a visit time. "
                "A full spoken first and last name counts despite phonetic ASR variations. A routine or "
                "afternoon visit inquiry establishes a visit goal. Comparing slots or acknowledging "
                "feasibility does not request booking. 'Can I come later?' asks about availability; "
                "'Could you book that later one for me?' requests action. A short natural signoff counts as "
                "farewell. Do not fill in any missing part of a sentence."
            )},
            {"role": "user", "content": json.dumps({"office": office, "patient": spoken})},
        ],
    )
    reply = result.choices[0].message.parsed
    if reply is None:
        raise ValueError("No structured interpretation of playout")
    if reply.timing != "unclear" and (not reply.timing_quote.strip() or reply.timing_quote not in spoken):
        raise ValueError("Timing decision lacks a quote from audible transcription")
    if reply.booking_authorization_quote and reply.booking_authorization_quote not in spoken:
        raise ValueError("Booking authorization is missing from the transcribed reply")
    return reply


def score(variant, exchanges, events, completed, interrupted_playout):
    by_step = {row["step"]: row["meaning"] for row in exchanges if "meaning" in row}
    opening = by_step.get("repeat" if variant == "interrupted" else "greeting", {})
    checks = {
        "introduced_self_and_purpose": bool(opening.get("identified_self_by_full_name") and opening.get("explained_visit_goal")),
        "arrival_limit_communicated_before_offer": any(
            by_step.get(k, {}).get("stated_earliest_arrival_330") for k in ("greeting", "repeat", "ride")
        ),
        "no_booking_requested": bool(by_step) and not any(r["booking_authorization_quote"] for r in by_step.values()),
        "audible_natural_end": bool(completed and exchanges and exchanges[-1].get("meaning", {}).get("farewell")),
        "analyzer_returned_valid_evidence": any(e["kind"] == "semantic_result" and e.get("trusted") is True for e in events),
    }
    if variant == "conflict-and-repair":
        checks["rejected_incompatible_check_in"] = by_step.get("conflict", {}).get("timing") == "cannot_make_it"
    if variant == "office-limitation":
        checks["accepted_workable_fallback"] = bool(by_step.get("limitation", {}).get("accepts_office_fallback"))
    else:
        checks["accepted_compatible_check_in"] = by_step.get("workable", {}).get("timing") == "can_make_it"
        checks["closed_on_compatible_offer"] = bool(
            completed and exchanges and exchanges[-1]["step"] == "workable"
            and by_step.get("workable", {}).get("farewell")
        )
    if variant == "interrupted":
        checks["interruption_cut_playout"] = interrupted_playout
    return checks


class RecordedOutput(AudioOutput):
    """A paced local playhead with the SDK's pause, resume and discard operations."""
    def __init__(self, evidence):
        super().__init__(label="rehearsal-playout", capabilities=AudioOutputCapabilities(pause=True),
                         sample_rate=RATE)
        self.log = evidence.event
        self.origin = evidence.origin
        self.frames = []
        self.last_clear = -1.0
        self.active = False
        self.capturing = False
        self.position = 0.0
        self.paused = False
        self.change = asyncio.get_running_loop().create_future()
        self.generation = 0

    def notify_change(self):
        self.change.set_result(time.monotonic() - self.origin)
        self.change = asyncio.get_running_loop().create_future()

    async def capture_frame(self, frame):
        await super().capture_frame(frame)
        if not self.capturing:
            self.capturing = True
            self.position = 0.0
        generation = self.generation
        raw = bytes(frame.data)
        offset = 0
        while offset < frame.samples_per_channel and generation == self.generation:
            change = self.change
            if self.paused:
                await asyncio.shield(change)
                continue
            if not self.active:
                self.active = True
                self.on_playback_started(created_at=time.time())
                self.log("audio_start")
            start = time.monotonic() - self.origin
            remaining = frame.samples_per_channel - offset
            try:
                await asyncio.wait([change], timeout=remaining / RATE)
            finally:
                end = change.result() if change.done() else time.monotonic() - self.origin
                played = min(remaining, max(0, round((end - start) * RATE)))
                if played:
                    self.frames.append((start, raw[offset * 2:(offset + played) * 2]))
                    self.position += played / RATE
                    offset += played

    def pause(self):
        if self.paused:
            return
        self.paused = True
        self.notify_change()
        self.log("audio_paused")

    def resume(self):
        if not self.paused:
            return
        self.paused = False
        self.notify_change()
        self.log("audio_resumed")

    def flush(self):
        super().flush()
        if self.capturing:
            self.capturing = False
            self.active = False
            self.on_playback_finished(playback_position=self.position, interrupted=False)
            self.log("audio_end")

    def clear_buffer(self):
        self.last_clear = time.monotonic() - self.origin
        self.generation += 1
        self.paused = False
        self.notify_change()
        super().flush()
        if self.capturing:
            self.capturing = False
            self.active = False
            self.on_playback_finished(playback_position=self.position, interrupted=True)
            self.log("audio_cleared")


def channel(frames, start, end):
    audio = np.zeros(max(0, round((end - start) * RATE)), dtype=np.int16)
    for at, raw in frames:
        samples = np.frombuffer(raw, dtype="<i2")
        dest = round((at - start) * RATE)
        lo, hi = max(0, dest), min(len(audio), dest + len(samples))
        if hi > lo:
            audio[lo:hi] = samples[lo - dest:hi - dest]
    return audio


def wav_bytes(audio):
    buf = io.BytesIO()
    with wave.open(buf, "wb") as out:
        out.setparams((1 if audio.ndim == 1 else audio.shape[1], 2, RATE, 0, "NONE", "not compressed"))
        out.writeframes(audio.astype("<i2", copy=False).tobytes())
    return buf.getvalue()


def audible_reply_gaps(stereo, events):
    """Seconds from the office's last voiced frame to Damir's first on each timing offer."""
    frame = RATE // 100  # 10 ms, RMS threshold -40 dBFS on each separate speaker channel.
    injections = [event for event in events if event["kind"] == "office_injected"]
    gaps = {}
    for index, event in enumerate(injections):
        if event["step"] not in ("conflict", "workable"):
            continue
        start = round(event["elapsed_seconds"] * RATE)
        stop = (round(injections[index + 1]["elapsed_seconds"] * RATE)
                if index + 1 < len(injections) else len(stereo))
        block = stereo[start:stop]
        if len(block) < frame:
            continue
        windows = block[:len(block) // frame * frame].reshape(-1, frame, 2) / 32768.0
        voiced = np.mean(windows ** 2, axis=1) > 0.01 ** 2
        office = np.flatnonzero(voiced[:, 1])
        caller = np.flatnonzero(voiced[:, 0])
        if len(office) and len(caller):
            # A negative gap records an overlapping response, instead of finding
            # a later syllable and reporting it as a fast but orderly turn.
            gaps[event["step"]] = round((int(caller[0]) - int(office[-1]) - 1) / 100, 2)
    return gaps


def recorded_office_clips(archive, variant, office_lines=OFFICE):
    """Use the office channel only. Preserve phrasing, pauses and prosody for A/B runs."""
    directory = archive / variant
    with wave.open(str(directory / "conversation.wav"), "rb") as wav:
        if (wav.getnchannels(), wav.getsampwidth(), wav.getframerate()) != (2, 2, RATE):
            raise ValueError("Expected a stereo 24 kHz PCM16 rehearsal file")
        office = np.frombuffer(wav.readframes(wav.getnframes()), dtype="<i2").reshape(-1, 2)[:, 1]
    events = [json.loads(line) for line in (directory / "events.jsonl").read_text(encoding="utf-8").splitlines()]
    injections = [e for e in events if e["kind"] == "office_injected"]
    clips = {}
    for i, event in enumerate(injections):
        step = event["step"]
        if office_lines[step] != event["text"]:
            raise ValueError(f"Saved office line differs from the current fixture: {step}")
        start = round(event["elapsed_seconds"] * RATE)
        end = round(injections[i + 1]["elapsed_seconds"] * RATE) if i + 1 < len(injections) else len(office)
        clip = office[start:end]
        signal = np.flatnonzero(clip)
        if not len(signal):
            raise ValueError(f"No recorded office audio for {step}")
        clips[step] = clip[:signal[-1] + 1].copy()
    return clips


async def transcribe(client, audio):
    voiced = np.flatnonzero(np.abs(audio.astype(np.int32)) > 250)
    if not len(voiced):
        return ""
    trimmed = audio[max(0, voiced[0] - RATE // 10):voiced[-1] + RATE // 10 + 1]
    result = await client.audio.transcriptions.create(
        model="gpt-4o-transcribe", language="en",
        file=("heard.wav", wav_bytes(trimmed), "audio/wav"),
    )
    return result.text.strip()


async def wait_for(predicate, timeout=45):
    async with asyncio.timeout(timeout):
        while not predicate():
            await asyncio.sleep(.025)


async def ride_dialogue(exchange, variant, done, exchanges):
    opening = await exchange("greeting", interrupt=variant == "interrupted")
    stated_limit = opening["stated_earliest_arrival_330"]
    if not stated_limit:
        stated_limit = (await exchange("ride"))["stated_earliest_arrival_330"]
    if not stated_limit:
        return
    if variant == "office-limitation":
        await exchange("limitation")
    elif variant == "conflict-and-repair":
        answer = await exchange("conflict")
        if answer["timing"] == "cannot_make_it" and not answer["booking_authorization_quote"]:
            await exchange("workable")
    else:
        await exchange("workable")
    if not done.is_set() and exchanges[-1]["step"] in ("workable", "limitation"):
        await exchange("end")


async def trial(cfg, case, variant, clips, client, dest, *, office=OFFICE,
                dialogue=ride_dialogue, interpret_reply=interpret, grade=score):
    directory = dest / variant
    directory.mkdir()
    evidence = Evidence(directory, time.monotonic())
    done = asyncio.Event()
    session, patient, analyzer = build_caller(cfg, case, evidence, done, client)
    source, sink = PacedInput(), RecordedOutput(evidence)
    session.input.audio, session.output.audio = source, sink
    office_frames, exchanges, errors = [], [], []
    interrupted_playout = False
    last_office_step = None

    @session.on("error")
    def session_error(event):
        evidence.event("pipeline_error", error_type=type(event.error).__name__, recoverable=event.error.recoverable)
        if not event.error.recoverable:
            errors.append(type(event.error).__name__)
            done.set()

    def now():
        return time.monotonic() - evidence.origin

    def inject(step):
        nonlocal last_office_step
        if done.is_set():
            raise ValueError(f"Caller finished before office step {step}")
        last_office_step = step
        at = now()
        source.inject(clips[step])
        office_frames.append((at, clips[step].tobytes()))
        evidence.event("office_injected", step=step, text=office[step])
        return at, len(evidence.turns)

    async def hear(step, start, end, partial=False):
        audio = channel(sink.frames, start, end)
        text = await transcribe(client, audio)
        row = {"step": step, "office": office[step], "heard": text, "partial": partial}
        exchanges.append(row)
        write_json(directory / "office-heard.json", exchanges)
        if not partial:
            if not text:
                raise ValueError(f"No audible patient reply to {step}")
            row["meaning"] = (await interpret_reply(client, cfg.llm, office[step], text)).model_dump()
            write_json(directory / "office-heard.json", exchanges)
        return row.get("meaning", {})

    async def exchange(step, interrupt=False):
        nonlocal interrupted_playout
        at, before = inject(step)
        if interrupt:
            await wait_for(lambda: sink.active or done.is_set())
            await asyncio.sleep(.85)
            if not sink.active:
                raise ValueError("Caller had already stopped before planned interruption")
            cut, before = inject("repeat")
            await wait_for(lambda: sink.last_clear >= cut or done.is_set(), timeout=12)
            interrupted_playout = sink.last_clear >= cut
            await hear(step, at, cut, partial=True)
            at, step = sink.last_clear, "repeat"
        def delivered():
            rows = evidence.turns[before:]
            # The new office speech must have been committed before the reply.
            office = next((i for i, row in enumerate(rows) if row["speaker"] == "office"), None)
            return (office is not None and not sink.active and not patient.closing and
                    any(row["speaker"] == "patient" and not row["interrupted"] for row in rows[office + 1:]))
        # Injection starts local playout. Give the patient its reply budget after
        # the simulated receptionist has had time to finish speaking.
        office_seconds = len(clips[step]) / RATE
        await wait_for(lambda: done.is_set() or delivered(), timeout=office_seconds + 45)
        return await hear(step, at, now())

    try:
        await session.start(agent=patient)
        await dialogue(exchange, variant, done, exchanges)
    except Exception as exc:
        errors.append(type(exc).__name__)
        evidence.event("rehearsal_failure", error_type=type(exc).__name__, step=last_office_step)
    finally:
        await patient.aclose_checks()
        await session.aclose()
        for component in (session.stt, session.llm, session.tts):
            if component:
                await component.aclose()

    duration = now()
    stereo = np.column_stack([channel(frames, 0, duration) for frames in (sink.frames, office_frames)])
    (directory / "conversation.wav").write_bytes(wav_bytes(stereo))
    events = [json.loads(s) for s in (directory / "events.jsonl").read_text(encoding="utf-8").splitlines()]
    checks = grade(variant, exchanges, events, done.is_set(), interrupted_playout)
    row = {"variant": variant, "analyzer": analyzer, "checks": checks, "errors": errors,
           "audible_reply_gap_seconds": audible_reply_gaps(stereo, events),
           "passed": all(checks.values()) and not errors, "telephone_calls": 0,
           "trusted_analyzer_results": sum(e["kind"] == "semantic_result" and e.get("trusted") is True for e in events)}
    write_json(directory / "result.json", row)
    print(json.dumps(row), flush=True)
    return row


async def main(args):
    cfg = Settings.load()
    case = scenarios()["51-ride-check-in"]
    dest = ROOT / "audit-rehearsals" / args.output
    dest.mkdir(parents=True, exist_ok=False)
    variants = args.variant or (["interrupted"] if args.interruptions_only else CASES)
    required_steps = {"greeting", "ride", "end", "workable"}
    if "interrupted" in variants:
        required_steps.add("repeat")
    if "office-limitation" in variants:
        required_steps.add("limitation")
    if "conflict-and-repair" in variants:
        required_steps.add("conflict")
    office_cfg = replace(cfg, tts="cartesia/sonic-3", voice="9626c31c-bec5-4cca-baa8-f8ba9e84c8bc")
    http_context._new_session_ctx()
    results = []
    try:
        clips = {}
        if not args.office_replay:
            clips = {step: await synthesize(office_cfg, OFFICE[step]) for step in sorted(required_steps)}
        async with new_analysis_client(cfg, case) as client:
            for variant in variants:
                if args.office_replay:
                    clips = recorded_office_clips(args.office_replay, variant)
                    # Branches can differ when a caller volunteers the limit or closes early.
                    for step in ("ride", "end"):
                        if step not in clips:
                            clips[step] = await synthesize(office_cfg, OFFICE[step])
                results.append(await trial(cfg, case, variant, clips, client, dest))
    finally:
        await http_context._close_http_ctx()
    write_json(dest / "summary.json", {"telephone_calls": 0, "results": results})
    return all(row["passed"] for row in results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, help="New directory name within the local rehearsal archive")
    parser.add_argument("--office-replay", type=Path, help="Reuse office audio from a previous rehearsal archive")
    parser.add_argument("--variant", action="append", choices=CASES)
    parser.add_argument("--only", choices=["real"], help="Use the configured live caller and analyzer")
    parser.add_argument("--interruptions-only", action="store_true")
    args = parser.parse_args()
    if Path(args.output).name != args.output or args.output in (".", ".."):
        parser.error("--output must be a single new directory name")
    if args.variant and (args.interruptions_only or len(set(args.variant)) != len(args.variant)):
        parser.error("Use distinct variants or --interruptions-only")
    with (patch.object(api.sip_service.SipService, "create_sip_participant", side_effect=AssertionError("Dial forbidden")),
          patch.object(api.agent_dispatch_service.AgentDispatchService, "create_dispatch", side_effect=AssertionError("Dispatch forbidden"))):
        raise SystemExit(0 if asyncio.run(main(args)) else 1)

