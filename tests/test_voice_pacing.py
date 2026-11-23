import asyncio
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest
from patient_line_lab.config import Settings
from patient_line_lab import speech, conversation

def config():
    return Settings('wss://example.livekit.cloud','key','secret','trunk','+12025550123','key')

def test_cartesia_pace_reaches_provider(monkeypatch):
    factory=Mock();monkeypatch.setattr(speech.inference,'TTS',factory)
    speech.build_tts(replace(config(),tts_speed=.9))
    assert factory.call_args.kwargs['extra_kwargs']=={'speed':.9}

def test_eleven_requires_local_key_before_provider():
    with pytest.raises(ValueError,match='ELEVEN_API_KEY'):
        speech.build_tts(replace(config(),tts='elevenlabs/eleven_flash_v2_5'))

@pytest.mark.parametrize('speed',[0,float('nan'),2])
def test_invalid_speed_rejected(speed):
    with pytest.raises(ValueError):speech.build_tts(replace(config(),tts_speed=speed))

def test_borrowed_close_client_not_recreated_or_closed(monkeypatch):
    decision=conversation.CloseDecision(office_turn=1,unused_relevant_patient_fact='',
        reason='Answered',decision='finish',next_step='')
    parse=AsyncMock(return_value=SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(parsed=decision))]))
    client=SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(parse=parse)),close=AsyncMock())
    factory=Mock(side_effect=AssertionError('Must reuse client'))
    monkeypatch.setattr(conversation,'AsyncOpenAI',factory)
    turns=[{'speaker':'patient','text':'What should I bring?'},
           {'speaker':'office','text':'Bring your ID and insurance card.'}]
    asyncio.run(conversation.assess_close(config(),{'goal':'Preparation','finish':'Instructions','behavior':'Information only'},
        None,turns,'Instructions received','Thanks, goodbye.',client=client))
    parse.assert_awaited_once();factory.assert_not_called();client.close.assert_not_awaited()

def test_finish_adds_no_delay_after_completed_audio(monkeypatch):
    from patient_line_lab.agent import Patient
    async def run():
        patient=Patient('test',asyncio.Event(),SimpleNamespace(turns=[],event=Mock()))
        ctx=SimpleNamespace(wait_for_playout=AsyncMock(),session=SimpleNamespace(say=AsyncMock()))
        sleep=AsyncMock();monkeypatch.setattr(asyncio,'sleep',sleep)
        await patient.finish_call(ctx,'Resolved','Thanks, goodbye.')
        assert patient.done.is_set()
        ctx.session.say.assert_awaited_once();sleep.assert_not_awaited()
    asyncio.run(run())
