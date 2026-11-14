"""Agent hook/closure integration with mocked playback; no provider or telephone calls."""
import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock
from livekit.agents.llm import ChatContext
from patient_line_lab.agent import Patient


def test_collision_prevents_goodbye_then_one_correction_allows_honest_limit():
    async def exercise():
        turns=[]
        patient=Patient('test',asyncio.Event(),SimpleNamespace(turns=turns,event=Mock()))
        patient.callback_number='+16198152200'
        office='The main phone number is six one nine eight one five two two zero zero.'
        ctx=ChatContext()
        await patient.on_user_turn_completed(ctx,SimpleNamespace(text_content=office))
        assert 'your own verified callback' in ctx.items[-1].text_content
        playback=SimpleNamespace(wait_for_playout=AsyncMock(),session=SimpleNamespace(say=AsyncMock()))
        result=await patient.finish_call(playback,'Have contact','Goodbye.')
        assert 'DEFERRED' in result
        playback.session.say.assert_not_awaited()
        assert not patient.done.is_set()
        turns.extend([{'speaker':'office','text':office},
                      {'speaker':'patient','text':"That is my callback number. Please check the clinic number."}])
        ctx=ChatContext()
        await patient.on_user_turn_completed(ctx,SimpleNamespace(text_content=office))
        assert not ctx.items  # no repeated argument forced
        await patient.finish_call(playback,'Office contact remains unverified','I will wait for follow-up. Goodbye.')
        playback.session.say.assert_awaited_once()
        assert patient.done.is_set()
    asyncio.run(exercise())


def test_callback_confirmation_does_not_inject_correction():
    async def exercise():
        patient=Patient('test',asyncio.Event(),SimpleNamespace(turns=[],event=Mock()))
        patient.callback_number='+16198152200'
        ctx=ChatContext()
        await patient.on_user_turn_completed(ctx,SimpleNamespace(text_content='Is your callback number 619-815-2200?'))
        assert not ctx.items
    asyncio.run(exercise())
