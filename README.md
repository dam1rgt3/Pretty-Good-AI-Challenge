# Patient Line Lab

We built Patient Line Lab for the Pretty Good AI Challenge and ran the quality assurance (QA) session at no charge.

A Python caller tests a clinic's AI receptionist over the phone. Each scenario gives it a patient goal, relevant facts and permission boundaries. The caller listens to the office and decides what to ask next.

## Second submission

The current submission is on `main`. Start with the recordings below, or go straight to [setup and the one-call command](#run-the-caller) or the [two Loom videos](#videos).

This version uses a new voice and follows unfinished requests through the conversation. The caller can ask whether an update took effect during the call or needs staff follow-up. A background analyzer can suggest the next question while the caller prepares its reply. The current voice is ElevenLabs v4 Turbo and the text caller is GPT-6.2 Sol. Individual recordings retain the models used when they were made.

### Start here

- **A locked weight field.** The caller reported 180 pounds. The intake form showed 180 kilograms. Listen at **01:48** for the receptionist's answer when the caller asks whether to submit it. [Conversation 01](submission/conversation-01-locked-weight/comments.md)
- **Two calls about $400.** In the first call, the caller reports one posted transaction and one pending transaction. In the second, the office reads the note back before the caller repeats any numbers. Listen at **00:47** in the second recording. [Original report](submission/conversation-02-payment-original/comments.md) · [Follow-up and side-by-side comparison](submission/conversation-03-payment-readback/comments.md)
- **An unsigned intake form.** In a different case the office tells the caller to leave an inaccurate medical summary unsigned. Listen at **01:18** to compare the advice with the weight case. [Conversation 07](submission/conversation-07-family-history/comments.md)

[All 11 recordings, transcripts and reviews](submission/README.md) · [Bug report](submission/BUG_REPORT.md) · [Architecture and design choices](docs/ARCHITECTURE.md) · [Calling code](src/patient_line_lab/agent.py)

### One change you can replay

In the estimate call, the recognizer delivered the area code and the rest of a phone number in separate pieces. The caller finished without checking the number. The contact check now considers adjacent office turns together and stops at the next patient turn. The regression test replays that split input without dialing. The live recording preserves the original exchange. [Call and listening notes](submission/conversation-10-estimate-number/comments.md) · [Regression test](tests/test_contact_checks.py)

## Run the caller

Use Python 3.12 on Windows. From the repository root:

```powershell
python -m venv .venv
.venv/Scripts/python -m pip install -c requirements.lock.txt -e ".[dev,elevenlabs]"
Copy-Item .env.example .env
```

Fill in the provider settings and test patient from the [setup guide](docs/SETUP.md). The template uses Scribe for speech recognition. The walkthrough shows the Deepgram configuration used in earlier calls. Download the model assets once and check the configuration:

```powershell
.venv/Scripts/python -m livekit.agents download-files
.venv/Scripts/patient-lab.exe doctor
```

After setup, the following command places **one paid call** about the two $400 entries. It starts the worker, checks streaming speech, connects the call and saves both speakers under `runs/<run-id>/`. This scenario permits asking billing to review the reported entries. Use `.venv/Scripts/patient-lab.exe scenarios` to inspect other goals.

```powershell
.venv/Scripts/patient-lab.exe call 68-two-four-hundred-card-entries
```

The only destination is **+18054398008**. All 11 submitted calls came from **+16198152200**. A fresh installation needs provider credentials and an authorized outbound number on its SIP trunk. The launcher locks in the first caller number for subsequent runs. The billing readback in conversation 03 depends on the earlier interaction in conversation 02.

## Verify locally

```powershell
.venv/Scripts/python -m pytest -q
.venv/Scripts/python -m pip check
.venv/Scripts/python scripts/verify_submission.py
```

These checks run without a phone call. The verifier checks original file hashes, decodes both audio channels and checks local links. For each case the [listening index](submission/README.md) separates observations about the caller from what the office actually said.

Verified on Windows with Python 3.12. The test suite covers call dispatch, turn handling and evidence collection. The evidence check decoded 26 minutes 57 seconds across 11 calls and checked the original file hashes. Use `doctor` for local configuration checks. The launcher checks speech-provider availability before dialing.

## Videos

- [Project walkthrough](https://www.loom.com/share/58a00d52a0694185b743a36031a18742) · How the caller works, with a two-call billing example.
- [AI debugging session](https://www.loom.com/share/9d7f0b93a83f48a2a7f953e5267a2e15) · Tracing the interpreter call’s early goodbye to the scenario instructions.

The [first submission](https://github.com/dam1rgt3/patient-line-lab/tree/submission-v1) contains the earlier videos and recordings.
