"""Exercise real SDK component construction without connections or paid requests."""
import asyncio

from livekit import api
from livekit.agents import AgentSession, inference, room_io
from livekit.plugins import openai, silero
from datetime import timedelta


def test_pipeline_components_and_sip_request_construct():
    async def check():
        session = AgentSession(
            stt=inference.STT(model="deepgram/nova-3", language="en", api_key="test", api_secret="test"),
            llm=openai.LLM(model="gpt-5.4-mini", api_key="test", reasoning_effort="none"),
            tts=inference.TTS(model="cartesia/sonic-3", voice="9626c31c-bec5-4cca-baa8-f8ba9e84c8bc",
                              api_key="test", api_secret="test"),
            vad=silero.VAD.load(), preemptive_generation=False,
            turn_detection=inference.TurnDetector(version="v1", local_fallback=False,
                                                   api_key="test", api_secret="test"),
        )
        options = room_io.RoomOptions(participant_identity="office", close_on_disconnect=False)
        assert options.participant_identity == "office"
        request = api.CreateSIPParticipantRequest(
            sip_call_to="+18054398008", sip_number="+12025550123",
            ringing_timeout=timedelta(seconds=45), max_call_duration=timedelta(seconds=255),
        )
        assert request.max_call_duration.seconds == 255
        await session.aclose()
    asyncio.run(check())
