from dataclasses import replace
import json
import time

import pytest

from patient_line_lab.cli import run_lock
from patient_line_lab.config import DESTINATION, Settings, validate_destination
from patient_line_lab.evidence import Evidence, inspect_run
from patient_line_lab.scenarios import patient_prompt, scenarios


def config():
    return Settings("wss://example.livekit.cloud", "key", "secret", "ST_test", "+12025550123", "key", account_ready=True)


@pytest.mark.parametrize("number", ["+18054398009", "18054398008", "911", "", "+18054398008;other"])
def test_wrong_destination_rejected(number):
    with pytest.raises(ValueError):
        validate_destination(number)


def test_destination_and_config():
    assert validate_destination(DESTINATION) == DESTINATION
    assert config().errors() == []
    assert replace(config(), caller=DESTINATION).errors()
    assert replace(config(), llm="gpt-realtime").errors()
    assert replace(config(), max_seconds=999).errors()
    assert replace(config(), account_ready=False).errors()


def test_one_active_call_and_fixed_caller(tmp_path):
    with run_lock(tmp_path, "+12025550123"):
        with pytest.raises(FileExistsError):
            with run_lock(tmp_path, "+12025550123"):
                pass
    with pytest.raises(ValueError):
        with run_lock(tmp_path, "+12025550124"):
            pass
    assert not (tmp_path / "active.lock").exists()
    with run_lock(tmp_path, "+12025550123"):
        pass


def test_speaker_mapping_and_incomplete_call(tmp_path):
    evidence = Evidence(tmp_path, time.monotonic())
    evidence.turn("system", "internal instructions")
    evidence.turn("user", "How can I help?")
    evidence.turn("assistant", "An appointment please.", interrupted=True)
    rows = json.loads((tmp_path / "transcript.json").read_text())
    assert [row["speaker"] for row in rows] == ["office", "patient"]
    assert rows[-1]["interrupted"]
    assert not inspect_run(tmp_path)["ready_for_review"]


def test_non_message_sdk_items_do_not_break_transcript(tmp_path):
    from types import SimpleNamespace
    evidence = Evidence(tmp_path, time.monotonic())
    for kind in ("agent_handoff", "function_call", "function_call_output"):
        evidence.conversation_item(SimpleNamespace(type=kind))
    evidence.conversation_item(SimpleNamespace(type="message", role="user", text_content="Hello"))
    assert len(evidence.turns) == 1
    assert evidence.turns[0]["speaker"] == "office"


def test_scenarios_have_consistent_role():
    assert len(scenarios()) >= 10
    for case in scenarios().values():
        prompt = patient_prompt(case, config())
        assert "PATIENT role" in prompt
        assert case["goal"] in prompt
        if case.get("verify_contact_readback"):
            assert config().caller not in prompt
        else:
            assert config().caller in prompt


def test_next_week_calendar_context_crosses_week_boundary():
    from datetime import date
    case = scenarios()["01-schedule"]
    prompt = patient_prompt(case, config(), today=date(2026, 11, 5))
    assert "2026-11-09 through 2026-11-15" in prompt
    assert "June 15, 1988" in prompt
    sunday = patient_prompt(case, config(), today=date(2026, 11, 8))
    assert "2026-11-09 through 2026-11-15" in sunday
    monday = patient_prompt(case, config(), today=date(2026, 11, 9))
    assert "2026-11-16 through 2026-11-22" in monday
