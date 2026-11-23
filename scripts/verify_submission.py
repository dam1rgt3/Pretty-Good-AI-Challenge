"""Verify the curated recordings, transcripts, model manifest and reviewer links locally."""
import hashlib
import json
from pathlib import Path
import re
from urllib.parse import unquote

import av
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
EVIDENCE = ROOT / "submission"


def verify_audio(path, expected_seconds):
    energy = np.zeros(2)
    cross_product = 0.0
    duration = 0.0
    with av.open(str(path)) as container:
        stream = container.streams.audio[0]
        for frame in container.decode(stream):
            if len(frame.layout.channels) != 2:
                raise ValueError(f"Expected stereo audio: {path.name}")
            values = frame.to_ndarray().astype(np.float64)
            channels = values if frame.format.is_planar else values.reshape(-1, 2).T
            energy += np.sum(channels * channels, axis=1)
            cross_product += np.dot(channels[0], channels[1])
            duration += frame.samples / frame.sample_rate
    if min(energy) <= 0 or abs(duration - expected_seconds) > 0.3:
        raise ValueError(f"Silent channel or unexpected duration: {path}")
    # Two copies of one track can differ slightly after Opus encoding.
    similarity = abs(cross_product) / np.sqrt(energy[0] * energy[1])
    if similarity > 0.99999:
        raise ValueError(f"Duplicated audio channels: {path}")
    return duration


def main():
    records = json.loads((EVIDENCE / "manifest.json").read_text(encoding="utf-8"))
    if len(records) < 10 or len({r["source_run"] for r in records}) != len(records):
        raise ValueError("The package needs ten or more distinct original conversations.")
    if [r["number"] for r in records] != list(range(1, len(records) + 1)):
        raise ValueError("Conversation numbering is inconsistent.")
    audio_hashes = set()
    total = 0.0
    for record in records:
        folder = EVIDENCE / record["folder"]
        if {p.name for p in folder.iterdir()} != {"conversation.ogg", "transcript.txt", "comments.md"}:
            raise ValueError(f"Incomplete conversation folder: {folder}")
        if (record["status"], record["caller"], record["destination"]) != (
            "ended", "+16198152200", "+18054398008"
        ):
            raise ValueError(f"Unexpected call metadata: {folder}")
        for filename in ("conversation.ogg", "transcript.txt"):
            actual = hashlib.sha256((folder / filename).read_bytes()).hexdigest()
            if actual != record["evidence"][filename]:
                raise ValueError(f"Hash mismatch: {folder / filename}")
        digest = record["evidence"]["conversation.ogg"]
        if digest in audio_hashes:
            raise ValueError(f"Duplicate recording: {folder}")
        audio_hashes.add(digest)
        transcript = (folder / "transcript.txt").read_text(encoding="utf-8-sig")
        for speaker in ("office", "patient"):
            if not re.search(r"^\[\d+:\d+\.\d+\]\s+" + speaker + r":\s+\S", transcript, re.M):
                raise ValueError(f"Missing {speaker} turns: {folder}")
        total += verify_audio(folder / "conversation.ogg", record["recording_seconds"])

    docs = [ROOT / "README.md", *(ROOT / "docs").rglob("*.md"), *EVIDENCE.rglob("*.md")]
    local_links = 0
    for document in docs:
        for link in re.findall(r"\]\(([^)]+)\)", document.read_text(encoding="utf-8")):
            if link.startswith(("https://", "http://", "#")):
                continue
            relative = unquote(link.split("#", 1)[0])
            if not (document.parent / relative).exists():
                raise ValueError(f"Broken link in {document.name}: {link}")
            local_links += 1
    print(f"{len(records)} unique calls; {total:.1f} seconds of stereo audio; {local_links} local links verified.")


if __name__ == "__main__":
    main()
