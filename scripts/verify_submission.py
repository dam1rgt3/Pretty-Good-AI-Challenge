"""Offline submission integrity check. No provider, Git or telephone requests."""
import hashlib
import json
from pathlib import Path
import re
import av
import numpy as np

ROOT = Path(__file__).resolve().parents[1]

def main():
    evidence = ROOT / 'submission/final-20'
    hashes = json.loads((evidence / 'SHA256.json').read_text(encoding='utf-8'))
    for name, expected in hashes.items():
        assert hashlib.sha256((evidence / name).read_bytes()).hexdigest() == expected, name
    manifest = json.loads((evidence / 'manifest.json').read_text(encoding='utf-8'))
    assert len(manifest) == len({x['run_id'] for x in manifest}) == 20
    assert [x['number'] for x in manifest] == list(range(1, 21))
    seen = set()
    duration = 0
    for item in manifest:
        source = item['source_manifest']
        assert source['status'] == 'ended'
        assert source['caller'] == '+16198152200' and source['destination'] == '+18054398008'
        for key, path in item['files'].items():
            actual = hashlib.sha256((evidence / path).read_bytes()).hexdigest()
            assert actual == item['sha256'][key]
            if key == 'recording':
                assert actual not in seen, 'Duplicate recording'
                seen.add(actual)
        peaks = None
        samples = 0
        with av.open(str(evidence / item['files']['recording'])) as container:
            stream = container.streams.audio[0]
            assert len(stream.codec_context.layout.channels) == 2
            for frame in container.decode(stream):
                samples += frame.samples
                current = np.max(np.abs(frame.to_ndarray().astype(np.float64)), axis=1)
                peaks = current if peaks is None else np.maximum(peaks, current)
            duration += samples / stream.codec_context.sample_rate
        assert peaks is not None and len(peaks) == 2 and all(peaks > 0)
        assert len(item['speaker_turns']) >= 2 and all(n > 0 for n in item['speaker_turns'].values())
        assert len(list((evidence / item['files']['recording']).parent.iterdir())) == 3
    missing = []
    for md in ROOT.rglob('*.md'):
        if any(part.startswith('.') for part in md.relative_to(ROOT).parts[:-1]):
            continue
        for target in re.findall(r'\]\(([^)]+)\)', md.read_text(encoding='utf-8')):
            if target.startswith(('https://', 'http://', '#')):
                continue
            if not (md.parent / target.split('#')[0]).exists():
                missing.append(f'{md.relative_to(ROOT)}: {target}')
    assert not missing, missing
    print(json.dumps({'status': 'passed', 'unique_calls': 20, 'conversation_files': 60,
                      'evidence_hashes': len(hashes), 'duration_seconds': round(duration, 3),
                      'broken_local_links': 0}, indent=2))

if __name__ == '__main__':
    main()
