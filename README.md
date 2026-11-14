# Patient Line Lab

A Python patient simulator for authorized voice-agent evaluation. LiveKit Agents connects a goal-driven caller to the assessment receptionist through Twilio SIP, using separate Deepgram speech-to-text, a text LLM and Cartesia text-to-speech.

## Review the submission

- [Twenty conversations: recordings, transcripts and comments](submission/final-20/README.md)
- [Bug report with timestamps and interpretation limits](submission/final-20/BUG_REPORT.md)
- [Scenario coverage and evaluation method](submission/final-20/COVERAGE.md)
- [Architecture and design tradeoffs](docs/ARCHITECTURE.md)
- [Project walkthrough — 2:59](https://www.loom.com/share/6abd7a0c16ce42308f9b3d0fed6b9fcf)
- [AI-assisted debugging — 3:21](https://www.loom.com/share/f2039a488c944f11a778d733e1180dad)

The evidence contains twenty complete calls totaling 57:36. Four recordings show error evidence across three finding families, including a qualified work-note recap; one records a usability limitation; fifteen are successful controls. Two calls demonstrate the same contact-number error with different recovery outcomes. These are conversational findings, not verified backend failures. Each comments file evaluates our caller and their receptionist separately and preserves caller limitations.

Recordings are complete stereo Opus in OGG: caller left, receptionist right. Download an OGG if the GitHub preview does not play it. Transcripts are automated; timestamps/alignment are approximate. Original bytes and source IDs are preserved in the evidence manifest and checksums. No synthetic rehearsal audio is included as a submitted call.

## Setup

Use Python 3.12 on Windows for the tested environment. Python 3.11+ is declared, but other operating systems/Python versions have not been independently verified. Clone the repository and run commands from its root. Use an editable installation: scenario data and generated evidence are located relative to the source checkout.

```powershell
python -m venv .venv
.venv/Scripts/python -m pip install -c requirements.lock.txt -e ".[dev]"
Copy-Item .env.example .env
```

Fill `.env` locally using [account and SIP setup](docs/SETUP.md). It requires LiveKit credentials, an outbound trunk, an owned caller number, an OpenAI API key with access to the configured text models and the registered test-patient details. Placeholder patient details are not an existing account. Keep credentials out of Git.

```powershell
.venv/Scripts/python -m patient_line_lab.agent download-files
./run.ps1 doctor
```

`doctor` checks local configuration only. Provider access, inference balance and SIP authentication must be available to make a call. No paid calling service or credentials are bundled.

## Make one call

After setup, this single command starts the worker, checks speech readiness, dispatches one call, saves evidence and stops the worker:

```powershell
./run.ps1 call 01-schedule
```

This is a real paid call and may schedule an appointment. Choose a scenario deliberately. The only allowed destination is **+18054398008**. Submitted calls all originated from **+16198152200**; keep that original owned number for this assessment. A persisted local caller identity prevents changing the number between runs. There is no automatic retry or bulk dialing.

```powershell
./run.ps1 scenarios      # List goals and scenario IDs, no network requests
./run.ps1 speech-check   # Paid STT/TTS readiness check; no phone call
./run.ps1 audit          # Local artifact checks, not a quality judgment
./run.ps1 review RUN_ID  # Paid text-model review of a saved run
```

Keep the terminal open. Local worker port 8081 must be available. `MAX_CALL_SECONDS` bounds each call (60–300 seconds; default 240). The launcher has additional startup/ringing deadlines and cleans up the room on exit. Provider errors are preserved in local logs. Runtime evidence goes to ignored `runs/<run-id>/`: recording, transcripts, scenario, model configuration, events and diagnostics.

## Models and analyzer engine

Speech uses `deepgram/nova-3` and `cartesia/sonic-3` through LiveKit Inference. The template defaults to `gpt-5.4-mini` for text generation/review. Set `CALLER_MODEL=gpt-6.1-sol` to use the recorded low-reasoning caller configuration when that model is available to your API account; `LLM_MODEL` still controls review/closing analysis. Historical per-call model selections are in the evidence manifest. Model access is account-dependent.

The analyzer engine runs alongside normal conversation, tracks facts and permissions and suggests follow-ups from observed replies. The caller chooses wording. Late/untrusted analysis cannot silently authorize actions. Closing checks are separate and can add latency. The pipeline does not use speech-to-speech/Realtime models or a hosted voice-agent builder. See the two-paragraph architecture note for tradeoffs.

## Tests and evidence checks

```powershell
.venv/Scripts/python -m pytest -q
.venv/Scripts/python -m pip check
.venv/Scripts/python scripts/verify_submission.py
```

The test suite exercises number restrictions, concurrency, extraction/permissions, follow-up and closing decisions, SDK construction and audio encoding. The submission verifier checks evidence hashes, complete audio decoding, both channels, all twenty source identities and local Markdown links. These checks do not place calls. The bundled short synthetic greeting is a required STT readiness fixture, clearly separate from the submitted recordings.

Known limits include interrupted acknowledgments, occasional analysis timeouts, approximate transcript timing and caller pauses disclosed in the comments. There is no general five-second silence watchdog. No claim is made that the caller is flawless or that a conversational confirmation proves a backend change. The final upload-copy check results are in [validation](docs/VALIDATION.md).
