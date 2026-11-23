from dataclasses import dataclass
import os
from pathlib import Path
import re

from dotenv import load_dotenv

DESTINATION = "+18054398008"
AGENT_NAME = "patient-line-lab"
ROOT = Path(__file__).resolve().parents[2]


def validate_destination(number: str) -> str:
    if number != DESTINATION:
        raise ValueError("Only the assessment destination +18054398008 is allowed")
    return number


@dataclass(frozen=True)
class Settings:
    url: str
    api_key: str
    api_secret: str
    trunk_id: str
    caller: str
    openai_key: str
    llm: str = "gpt-5.4-mini"
    stt: str = "deepgram/nova-3"
    tts: str = "cartesia/sonic-3"
    voice: str = "9626c31c-bec5-4cca-baa8-f8ba9e84c8bc"
    max_seconds: int = 240
    patient_name: str = "Alex Morgan"
    patient_dob: str = "1988-06-15"
    account_ready: bool = False
    caller_model: str = ""
    tts_speed: float = 0.9
    eleven_key: str = ""

    @classmethod
    def load(cls):
        load_dotenv(ROOT / ".env", override=False)
        env = os.environ
        tts_model = env.get("TTS_MODEL", "cartesia/sonic-3")
        uses_elevenlabs = tts_model.startswith("elevenlabs/")
        return cls(
            url=env.get("LIVEKIT_URL", ""), api_key=env.get("LIVEKIT_API_KEY", ""),
            api_secret=env.get("LIVEKIT_API_SECRET", ""),
            trunk_id=env.get("SIP_OUTBOUND_TRUNK_ID", ""), caller=env.get("CALLER_NUMBER", ""),
            openai_key=env.get("OPENAI_API_KEY", ""),
            llm=env.get("LLM_MODEL", "gpt-5.4-mini"), stt=env.get("STT_MODEL", "deepgram/nova-3"),
            tts=tts_model,
            voice=env.get("TTS_VOICE", "" if uses_elevenlabs else "9626c31c-bec5-4cca-baa8-f8ba9e84c8bc"),
            max_seconds=int(env.get("MAX_CALL_SECONDS", "240")),
            patient_name=env.get("PATIENT_NAME", "Alex Morgan"),
            patient_dob=env.get("PATIENT_DOB", "1988-06-15"),
            account_ready=env.get("ASSESSMENT_ACCOUNT_READY", "false").lower() == "true",
            caller_model=env.get("CALLER_MODEL", ""),
            tts_speed=float(env.get("TTS_SPEED", "1.0" if uses_elevenlabs else "0.9")),
            eleven_key=env.get("ELEVEN_API_KEY", ""),
        )

    def errors(self):
        result = []
        if not 0.6 <= self.tts_speed <= 1.5:
            result.append("TTS_SPEED must be between 0.6 and 1.5")
        if (self.tts.startswith('elevenlabs/') or self.stt == 'elevenlabs/scribe_v2') and not self.eleven_key:
            result.append('Missing ELEVEN_API_KEY')
        if self.tts.startswith('elevenlabs/'):
            if not self.voice.strip():
                result.append('Missing TTS_VOICE for ElevenLabs')
            if not 0.7 <= self.tts_speed <= 1.2:
                result.append('ElevenLabs TTS_SPEED must be between 0.7 and 1.2')
        for field, name in [(self.url, "LIVEKIT_URL"), (self.api_key, "LIVEKIT_API_KEY"),
                            (self.api_secret, "LIVEKIT_API_SECRET"), (self.trunk_id, "SIP_OUTBOUND_TRUNK_ID"),
                            (self.caller, "CALLER_NUMBER"), (self.openai_key, "OPENAI_API_KEY")]:
            if not field or field.startswith("your-"):
                result.append(f"Missing {name}")
        if self.url and not self.url.startswith("wss://"):
            result.append("LIVEKIT_URL must start with wss://")
        if self.caller and not re.fullmatch(r"\+[1-9]\d{7,14}", self.caller):
            result.append("CALLER_NUMBER must be E.164, e.g. +1 followed by ten digits")
        if self.caller == DESTINATION:
            result.append("CALLER_NUMBER must be your owned number, not the destination")
        if not 60 <= self.max_seconds <= 300:
            result.append("MAX_CALL_SECONDS must be between 60 and 300")
        if any(x in self.llm.lower() for x in ("realtime", "audio", "live")):
            result.append("LLM_MODEL must be a text model, not a realtime/audio model")
        if self.caller_model and self.caller_model not in ("gpt-6.2-sol", "gpt-6.1-sol", "gpt-5.4-mini", "gpt-5.4"):
            result.append("CALLER_MODEL must be a supported text caller: gpt-6.2-sol, gpt-6.1-sol, gpt-5.4-mini, or gpt-5.4")
        if not self.account_ready:
            result.append("Create/inspect the assessment test account, then set ASSESSMENT_ACCOUNT_READY=true")
        return result
