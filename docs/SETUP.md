# Account and SIP setup

1. Create/inspect the assessment test account at https://pgai.us/athena. Use the registered patient details in `.env`. The only test-call destination used by this application is +18054398008, not the number displayed by the demo confirmation page.
2. In a LiveKit Cloud project, obtain `LIVEKIT_URL`, `LIVEKIT_API_KEY` and `LIVEKIT_API_SECRET`. Ensure telephony and inference access/balance are available.
3. Use the original owned Twilio voice number +16198152200 for this assessment. Configure a Twilio Elastic SIP termination domain, attach a credential list and associate the number with the trunk. Outbound US dialing must be enabled; trial restrictions can block unverified destinations.
4. Create a LiveKit outbound trunk with the Twilio termination hostname and matching SIP credentials. Restrict its numbers list to the owned number. Put the LiveKit trunk ID in `SIP_OUTBOUND_TRUNK_ID`; it is not the Twilio trunk SID. Put the number in `CALLER_NUMBER`.
5. Set `OPENAI_API_KEY` and text model configuration. `LLM_MODEL=gpt-5.4-mini` is the default. Optional `CALLER_MODEL=gpt-6.1-sol` selects the low-reasoning caller used in later recorded tests, if available to your API account. Otherwise use a supported accessible text model. STT/TTS use the LiveKit credentials, not separate speech-provider keys.
6. Set patient name/DOB to the actual registered test profile. Leave `PATIENT_PRIOR_VISIT` blank unless a past conversation established the visit. Set `ASSESSMENT_ACCOUNT_READY=true` only after checking the account.
7. Follow the README install/download instructions, run `doctor` and tests. `doctor` does not authenticate online. `speech-check` checks paid speech services without dialing. A successful speech check does not prove carrier connectivity.

The `.env.example` contains blank credential fields and example patient details; it is intentionally not a ready-to-call configuration. Never commit `.env` or archived credentials. First-call identity is saved in ignored `runs/caller.json`. The original number must also be retained in a fresh checkout for this assessment.

The tested platform is Python 3.12 on Windows. Local sockets and outbound provider networking must be allowed. Port 8081 must be free. Native resamplers are warmed serially before startup as a workaround for the observed initialization race. Keep the worker process alive through call completion.

References: [Twilio provider setup](https://docs.livekit.io/telephony/start/providers/twilio/), [outbound trunks](https://docs.livekit.io/telephony/making-calls/outbound-trunk/), [LiveKit inference](https://docs.livekit.io/agents/models/inference/).
