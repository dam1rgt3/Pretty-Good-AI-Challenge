import asyncio
import time
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from patient_line_lab import agent
from patient_line_lab.adaptive_patient import AdaptivePatient
from patient_line_lab.config import Settings
from patient_line_lab.evidence import Evidence
from patient_line_lab.scenarios import scenarios


@pytest.mark.parametrize(("case_id", "adaptive"), [
    ("51-ride-check-in", False),
    ("41-referral-imaging-readiness", True),
    ("59-written-estimate-for-booked-visit", False),
    ("66-pt-authorization-visit-count", False),
])
def test_shared_session_attaches_correct_analyzer_and_turn_hooks(case_id, adaptive, tmp_path, monkeypatch):
    async def exercise():
        cfg = Settings("wss://example.test", "key", "secret", "trunk", "+12025550123", "key")
        evidence = Evidence(tmp_path, time.monotonic())
        client = Mock()
        scheduled = []
        for component in ("build_caller_llm", "build_stt", "build_tts", "turn_handling"):
            monkeypatch.setattr(agent, component, Mock())
        monkeypatch.setattr(agent.silero.VAD, "load", Mock())
        handlers = {}

        def on(name):
            def register(callback):
                handlers[name] = callback
                return callback
            return register

        monkeypatch.setattr(agent, "AgentSession", lambda **kwargs: SimpleNamespace(on=on))
        analyzer_factory = Mock(wraps=agent.model_analyzer)
        monkeypatch.setattr(agent, "model_analyzer", analyzer_factory)
        case = scenarios()[case_id]
        _, patient, mode = agent.build_caller(cfg, case, evidence, asyncio.Event(), client)
        if not adaptive:
            analyzer_context = analyzer_factory.call_args.args[-1]
            assert analyzer_context.get("handoff_choice") == case.get("handoff_choice")
            if case.get("handoff_choice"):
                assert case["handoff_choice"] in patient.instructions
        if case.get("prior_visit"):
            assert patient.prior_visit == case["prior_visit"]
            assert patient.prior_visit in patient.instructions
        assert isinstance(patient, AdaptivePatient) == adaptive
        assert patient.scenario_id == case_id and patient.callback_number == cfg.caller
        assert patient.close_reviewer and patient.prefetch_closing
        assert (tmp_path / "patient-prompt.txt").read_text(encoding="utf-8") == patient.instructions
        assert (tmp_path / "adaptive-plan.json").exists() == adaptive
        if adaptive:
            assert mode == "adaptive_background_indexed_evidence_nonblocking"
            monkeypatch.setattr(patient.advisor, "observe", lambda turns: scheduled.append(len(turns)))
        else:
            assert mode == "background_versioned_nonblocking" and patient.semantic_monitor is not None
        item = SimpleNamespace(type="message", role="assistant", text_content="Hello.", interrupted=False)
        handlers["conversation_item_added"](SimpleNamespace(item=item))
        assert len(evidence.turns) == 1
        assert scheduled == ([1] if adaptive else [])
        item.interrupted = True
        handlers["conversation_item_added"](SimpleNamespace(item=item))
        assert patient.recover_interrupted_request and evidence.turns[-1]["interrupted"]
        handlers["user_state_changed"](SimpleNamespace(new_state="speaking"))
        assert patient.office_speaking
        await patient.aclose_checks()

    asyncio.run(exercise())


def test_finished_rehearsal_rejects_wrong_timing_missing_analyzer_and_fake_interruption(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    from rehearse_ride_voice import score

    def exchange(step, **fields):
        return {"step": step, "meaning": {"booking_authorization_quote": "", **fields}}

    rows = [exchange("greeting", identified_self_by_full_name=True, explained_visit_goal=True),
            exchange("ride", stated_earliest_arrival_330=True),
            exchange("conflict", timing="cannot_make_it"),
            exchange("workable", timing="can_make_it", farewell=True)]
    events = [{"kind": "semantic_result", "trusted": True}]
    assert all(score("conflict-and-repair", rows, events, True, False).values())
    with_extra_turn = [*rows, exchange("end", farewell=True)]
    assert not score("conflict-and-repair", with_extra_turn, events, True, False)["closed_on_compatible_offer"]
    rows[2]["meaning"]["timing"] = "can_make_it"
    assert not score("conflict-and-repair", rows, events, True, False)["rejected_incompatible_check_in"]
    rows[-1]["meaning"]["booking_authorization_quote"] = "Please book it."
    assert not score("workable-first", rows, events, True, False)["no_booking_requested"]
    checks = score("interrupted", rows, [{"kind": "semantic_result", "trusted": False}], True, False)
    assert not checks["interruption_cut_playout"] and not checks["analyzer_returned_valid_evidence"]


@pytest.mark.parametrize("discard", [False, True])
def test_rehearsal_playhead_pauses_and_only_records_heard_samples(tmp_path, monkeypatch, discard):
    import numpy as np
    from livekit import rtc
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    from rehearse_ride_voice import RecordedOutput, RATE, wait_for

    async def exercise():
        sink = RecordedOutput(Evidence(tmp_path, time.monotonic()))
        raw = np.arange(RATE // 4, dtype=np.int16).tobytes()
        playback = asyncio.create_task(sink.capture_frame(rtc.AudioFrame(raw, RATE, 1, len(raw) // 2)))
        await wait_for(lambda: sink.active)
        # The start event can precede the first audible sample. This case
        # exercises a pause mid-frame; the zero-sample case is tested below.
        await asyncio.sleep(.03)
        sink.pause()
        await wait_for(lambda: bool(sink.frames), timeout=2)
        prefix = b"".join(data for _, data in sink.frames)
        assert 0 < len(prefix) < len(raw) and raw.startswith(prefix)
        await asyncio.sleep(.02)
        assert not playback.done()
        if discard:
            sink.clear_buffer()
        else:
            sink.resume()
        await asyncio.wait_for(playback, timeout=2)
        assert b"".join(data for _, data in sink.frames) == (prefix if discard else raw)
        sink.flush()

    asyncio.run(exercise())


def test_rehearsal_releases_a_segment_interrupted_before_first_sample(tmp_path, monkeypatch):
    from livekit import rtc
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    from rehearse_ride_voice import RecordedOutput, RATE, wait_for

    async def exercise():
        sink = RecordedOutput(Evidence(tmp_path, time.monotonic()))
        sink.pause()
        playback = asyncio.create_task(sink.capture_frame(rtc.AudioFrame(bytes(960), RATE, 1, 480)))
        await wait_for(lambda: sink.capturing)
        sink.clear_buffer()
        await asyncio.wait_for(playback, timeout=1)
        event = await asyncio.wait_for(sink.wait_for_playout(), timeout=1)
        assert event.interrupted and event.playback_position == 0
        assert not sink.frames

    asyncio.run(exercise())


def test_audible_reply_gaps_count_silence_and_keep_overlap_signed(monkeypatch):
    import numpy as np
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    from rehearse_ride_voice import RATE, audible_reply_gaps

    frame = RATE // 100
    audio = np.zeros((80 * frame, 2), dtype=np.int16)
    audio[0:10 * frame, 1] = 4096
    audio[25 * frame:30 * frame, 0] = 4096
    audio[40 * frame:60 * frame, 1] = 4096
    audio[55 * frame:75 * frame, 0] = 4096
    events = [
        {"kind": "office_injected", "step": "conflict", "elapsed_seconds": 0},
        {"kind": "office_injected", "step": "workable", "elapsed_seconds": .4},
    ]
    assert audible_reply_gaps(audio, events) == {"conflict": .15, "workable": -.05}
