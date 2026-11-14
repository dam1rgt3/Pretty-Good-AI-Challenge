# Upload-copy validation — November 13, 2026

This repository copy was installed as an editable package into the isolated audit environment. Python imports resolved to this upload copy, not the development checkout. The existing dependency environment had previously been installed from the pinned constraints on this Windows/Python 3.12 machine.

- Full test suite against this copy: **197 passed in 11.76 seconds**.
- Dependency check: **no broken requirements**.
- Scenario loading: **49 scenarios** from this copy.
- Installed CLI: unconfigured checkout correctly reports missing settings; local `doctor` passes with dummy values without authenticating or calling a provider. Agent `--help` loads successfully.
- Required local STT readiness fixture: present in this copy.
- Twenty complete call recordings, with original transcripts and per-call comments, copied unchanged from the validated final evidence package.
- Complete package verification checks hashes, unique recordings, stereo decoding, nonzero audio on each channel, source destination/caller values and local document links.
- Upload contents are explicitly allowlisted: application source, tests/fixture, scenario library, setup files, documentation, verifier and the final evidence package. Raw runs, credentials, environments, logs and historical duplicate packages are excluded.
- Final evidence verifier: **20 unique calls, 66 evidence hashes verified, zero broken local links**. All recordings decode completely with two nonzero channels.
- Upload scan: **139 files**, no byte-identical duplicates, no exact known credentials from the local current/archive environment files, and no matches for the checked common credential/private-key patterns. The scan is bounded and is not a guarantee against every possible sensitive value. Evidence intentionally retains the test identity and contact details needed to assess the calls; keep the repository private.

No live call or upload was made for this check. Provider credentials and credits are required to run calls and are intentionally absent. A prior read-only trunk check and historical completed calls support readiness, but do not certify a new carrier connection. Tests do not certify clinical or financial advice or the evaluated receptionist's backend behavior.

The application source and tests are byte-identical to the development source used for the final local audit. The upload README/setup instructions are self-contained; the PowerShell wrapper uses only this checkout's `.venv` and does not fall back to the author's development environment.

Run `python scripts/verify_submission.py` after installing dependencies to repeat the offline evidence/link checks. Per-call models, source run IDs and original artifact hashes are retained in `submission/final-20/manifest.json`. Video links are in the root README and evidence package.
