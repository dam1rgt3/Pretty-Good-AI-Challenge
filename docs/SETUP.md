# Account and phone setup

Use the Python 3.12 Windows installation commands in the [README](../README.md). Install the editable project from the repository root so the CLI can find the scenario data.

1. Create the test patient in the challenge's designated demo account. Use the registered name and date of birth for scenarios that need a patient lookup. The example values in `.env.example` are placeholders.
2. Create a LiveKit Cloud project. Set `LIVEKIT_URL` to its WebSocket URL and fill `LIVEKIT_API_KEY` and `LIVEKIT_API_SECRET` locally.
3. Associate the single authorized Twilio voice number with an Elastic SIP Trunk. Configure its termination hostname and credential list. Create a LiveKit **outbound** SIP trunk with the same hostname, username and password. Set `SIP_OUTBOUND_TRUNK_ID` to the LiveKit trunk ID and `CALLER_NUMBER` to its E.164 number. The submitted calls used +16198152200. The local caller lock remembers the originating number across runs. [Twilio and LiveKit setup](https://docs.livekit.io/telephony/start/providers/twilio/)
4. Set `OPENAI_API_KEY` for the configured text models. The template selects `CALLER_MODEL=gpt-6.2-sol` for conversation and `LLM_MODEL=gpt-5.4-mini` for closing checks and review. Access to each chosen model depends on the provider account.
5. Set `ELEVEN_API_KEY` and a `TTS_VOICE` accessible to that key. The template uses ElevenLabs Scribe for streaming transcription and v4 Turbo for speech at its native pace. If reusing an earlier `.env`, set `STT_MODEL=elevenlabs/scribe_v2` to match the template. To reproduce the Deepgram path used in earlier recordings, set `STT_MODEL=deepgram/nova-3` on a LiveKit workspace with available inference capacity.
6. Set `ASSESSMENT_ACCOUNT_READY=true` after inspecting the test account. Use `PATIENT_PRIOR_VISIT` only for a visit established in an earlier conversation. Keep the worker on the machine running the launcher with local port 8081 available.
7. Download model files and run `.venv/Scripts/patient-lab.exe doctor`. This checks local settings. `.venv/Scripts/patient-lab.exe speech-check` makes paid speech-provider requests without using a phone number. `.venv/Scripts/patient-lab.exe call SCENARIO_ID` places one call and can initiate the actions permitted in that scenario.

For a fresh run, the README’s billing scenario supplies its own starting facts. Several follow-ups use a specific earlier call or appointment. Check the scenario’s assumptions against the demo account before running one of those.

Store credentials in the ignored `.env`. Recordings, runtime logs and patient configuration stay local until selected for a private evidence package.
