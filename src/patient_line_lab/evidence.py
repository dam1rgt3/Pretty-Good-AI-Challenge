"""Persist evidence incrementally; never infer a passing call from its duration."""
import json
from pathlib import Path
import time


def write_json(path: Path, data):
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(data, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    temporary.replace(path)


class Evidence:
    def __init__(self, directory: Path, origin: float):
        self.directory = directory
        self.origin = origin
        self.turns = []

    def conversation_item(self, item):
        # LiveKit also emits handoffs and function calls without message fields.
        if getattr(item, "type", None) == "message":
            self.turn(item.role, item.text_content or "", getattr(item, "interrupted", False))

    def event(self, kind: str, **data):
        row = {"elapsed_seconds": round(time.monotonic() - self.origin, 3), "kind": kind, **data}
        with (self.directory / "events.jsonl").open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(row, ensure_ascii=False, default=str) + "\n")
        return row

    def turn(self, role: str, text: str, interrupted: bool = False):
        if role not in ("user", "assistant") or not text.strip():
            return
        row = self.event("turn", speaker="office" if role == "user" else "patient",
                         text=text, interrupted=interrupted)
        self.turns.append(row)
        write_json(self.directory / "transcript.json", self.turns)
        lines = ["Timestamps are conversation-event receipt times relative to recording start.",
                 "They are approximate, NOT word-aligned. Verify quotations against audio.", ""]
        for turn in self.turns:
            minutes, seconds = divmod(turn["elapsed_seconds"], 60)
            flag = " [interrupted]" if turn["interrupted"] else ""
            lines.append(f"[{int(minutes):02}:{seconds:06.3f}] {turn['speaker']}{flag}: {turn['text']}")
        (self.directory / "transcript.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")


def inspect_run(directory: Path):
    problems = []
    manifest_file = directory / "manifest.json"
    if not manifest_file.exists():
        return {"run": directory.name, "ready_for_review": False, "problems": ["No manifest"]}
    manifest = json.loads(manifest_file.read_text(encoding="utf-8"))
    transcript_file = directory / "transcript.json"
    turns = json.loads(transcript_file.read_text(encoding="utf-8")) if transcript_file.exists() else []
    for speaker in ("office", "patient"):
        if sum(t["speaker"] == speaker for t in turns) < 2:
            problems.append(f"Fewer than two {speaker} turns")
    audio = directory / "conversation.ogg"
    if not audio.exists() or audio.stat().st_size < 1000:
        problems.append("Missing or tiny conversation.ogg")
    if manifest.get("status") not in ("ended",):
        problems.append(f"Call status: {manifest.get('status', 'unknown')}")
    if not manifest.get("recording", {}).get("both_sides"):
        problems.append("Audio from both participants not verified")
    if manifest.get("recording", {}).get("errors"):
        problems.append("Recording errors require investigation")
    return {"run": directory.name, "scenario": manifest.get("scenario"),
            "ready_for_review": not problems, "problems": problems,
            "human_audio_review_required": True}
