import argparse
import asyncio
from contextlib import contextmanager
import json
from pathlib import Path
import subprocess
import sys
import time
from uuid import uuid4
from urllib.request import urlopen

from .config import AGENT_NAME, DESTINATION, ROOT, Settings
from .caller_llm import caller_model
from .evidence import inspect_run, write_json
from .scenarios import scenarios
from .speech_readiness import check_speech, require_speech_ready


@contextmanager
def run_lock(root: Path, caller: str):
    root.mkdir(parents=True, exist_ok=True)
    lock = root / "active.lock"
    with lock.open("x", encoding="utf-8") as stream:
        stream.write("A call is active. Do not remove this lock until the call/worker has stopped.\n")
    try:
        identity = root / "caller.json"
        if identity.exists():
            original = json.loads(identity.read_text(encoding="utf-8"))["caller"]
            if original != caller:
                raise ValueError("Caller number differs from the project's first call. Use the original number.")
        else:
            write_json(identity, {"caller": caller})
        yield
    finally:
        lock.unlink(missing_ok=True)


async def dispatch_call(cfg, scenario, directory, process=None):
    # A healthy worker HTTP endpoint does not establish STT/TTS availability.
    # Run a fresh audio check before creating the dispatch that can dial SIP.
    await require_speech_ready(cfg, directory)
    from livekit import api
    room = "patient-lab-" + directory.name
    client = api.LiveKitAPI(url=cfg.url, api_key=cfg.api_key, api_secret=cfg.api_secret)
    try:
        await client.agent_dispatch.create_dispatch(api.CreateAgentDispatchRequest(
            agent_name=AGENT_NAME, room=room,
            metadata=json.dumps({"run_id": directory.name, "scenario": scenario, "destination": DESTINATION}),
        ))
        deadline = time.monotonic() + cfg.max_seconds + 150
        dial_deadline = time.monotonic() + 90
        connection_seen = False
        while not (directory / "finished").exists():
            if process is not None and process.poll() is not None:
                raise RuntimeError(f"Worker exited unexpectedly with code {process.returncode}; see worker.log")
            now = time.monotonic()
            if now > deadline:
                raise TimeoutError("Worker did not finish; inspect logs. Room cleanup will stop the call.")
            if now > dial_deadline and not connection_seen:
                # The worker atomically replaces this file. Windows can briefly deny reads
                # during replacement; only a readable status can establish a dial timeout.
                try:
                    state = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
                except (PermissionError, FileNotFoundError):
                    state = None
                if state is not None:
                    if state.get("status") in ("queued", "starting", "dialing"):
                        raise TimeoutError("Call did not connect within 90 seconds; stopping this attempt")
                    connection_seen = True
            await asyncio.sleep(1)
    finally:
        try:
            try:
                await client.room.delete_room(api.DeleteRoomRequest(room=room))
            except api.TwirpError as exc:
                if exc.code != "not_found":
                    raise
        finally:
            await client.aclose()


def run_call(cfg, scenario, external_worker=False):
    with run_lock(ROOT / "runs", cfg.caller):
        directory = ROOT / "runs" / uuid4().hex
        directory.mkdir()
        write_json(directory / "manifest.json", {"status": "queued", "scenario": scenario, "caller": cfg.caller})
        process = None
        with (directory / "worker.log").open("w", encoding="utf-8") as log:
            try:
                if not external_worker:
                    process = subprocess.Popen([sys.executable, "-X", "faulthandler", "-m", "patient_line_lab.agent", "start"],
                                               cwd=ROOT, stdout=log, stderr=subprocess.STDOUT)
                    deadline = time.monotonic() + 90
                    while True:
                        if process.poll() is not None:
                            raise RuntimeError(f"Worker exited; see {directory / 'worker.log'}")
                        try:
                            with urlopen("http://127.0.0.1:8081/", timeout=1) as response:
                                if response.status == 200:
                                    break
                        except OSError:
                            pass
                        if time.monotonic() > deadline:
                            raise TimeoutError("Worker did not become healthy within 90 seconds")
                        time.sleep(0.5)
                print(f"Checking speech providers before calling {DESTINATION}; scenario {scenario}", flush=True)
                print(f"Evidence: {directory}", flush=True)
                asyncio.run(dispatch_call(cfg, scenario, directory, process))
            except BaseException as exc:
                manifest_path = directory / "manifest.json"
                manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
                if manifest.get("status") in ("queued", "starting", "dialing", "connected"):
                    manifest.update(status="launcher_failed", error_type=type(exc).__name__)
                    write_json(manifest_path, manifest)
                raise
            finally:
                if process:
                    process.terminate()
                    try:
                        process.wait(timeout=15)
                    except subprocess.TimeoutExpired:
                        process.kill()
                        process.wait()
        print(json.dumps(inspect_run(directory), indent=2))


def main():
    parser = argparse.ArgumentParser(description="Patient Line Lab: one explicit call at a time")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("doctor", help="Check configuration without calling external services")
    sub.add_parser("speech-check", help="Check STT/TTS with short audio; paid provider requests, no phone or room")
    sub.add_parser("scenarios", help="List patient scenarios")
    sub.add_parser("audit", help="Inspect local call artifacts; does not certify conversation quality")
    review = sub.add_parser("review", help="Use the text LLM to flag evidence-linked candidates (paid API request)")
    review.add_argument("run_id", help="32-character local run ID")
    call = sub.add_parser("call", help="Start the worker and make ONE real paid call")
    call.add_argument("scenario", choices=list(scenarios()))
    call.add_argument("--external-worker", action="store_true", help="Use an already-running local worker")
    args = parser.parse_args()
    if args.command == "scenarios":
        for case in scenarios().values():
            print(f"{case['id']}: {case['goal']}")
        return
    if args.command == "audit":
        rows = [inspect_run(p) for p in sorted((ROOT / "runs").glob("*")) if p.is_dir()]
        print(json.dumps({"calls": rows, "ready_for_human_review": sum(r["ready_for_review"] for r in rows),
                          "minimum_required": 10}, indent=2))
        return
    cfg = Settings.load()
    if args.command == "review":
        from .review import review_run
        import re
        if not re.fullmatch(r"[a-f0-9]{32}", args.run_id):
            parser.error("Invalid run ID")
        if not cfg.openai_key:
            parser.error("Missing OPENAI_API_KEY")
        print(json.dumps(review_run(ROOT / "runs" / args.run_id, cfg), indent=2))
        return
    errors = cfg.errors()
    if args.command in ("doctor", "call"):
        print(f"Configured pipeline: {cfg.stt} -> {caller_model(cfg)} -> {cfg.tts}", flush=True)
    if args.command == "doctor":
        print(f"Allowed destination: {DESTINATION}")
        print(f"Scenarios: {len(scenarios())}; pipeline: STT -> text LLM -> TTS")
        print("\n".join(errors) if errors else "Local configuration is complete. Credentials have NOT been verified online.")
        raise SystemExit(1 if errors else 0)
    if errors:
        parser.error("Configuration incomplete:\n" + "\n".join(errors))
    if args.command == "speech-check":
        result = asyncio.run(check_speech(cfg))
        (ROOT / 'campaign' / 'stt-readiness').mkdir(parents=True, exist_ok=True)
        write_json(ROOT / 'campaign' / 'stt-readiness' / 'latest.json', result)
        print(json.dumps(result, indent=2))
        raise SystemExit(0 if result['ok'] else 1)
    try:
        run_call(cfg, args.scenario, args.external_worker)
    except (ValueError, FileExistsError, RuntimeError, TimeoutError) as exc:
        parser.exit(1, str(exc) + "\n")


if __name__ == "__main__":
    main()
