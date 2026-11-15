"""Verify the released experiment files without downloading data or dependencies."""
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
manifest = json.loads((ROOT / 'results/provenance.json').read_text())
for name, record in manifest['files'].items():
    path = ROOT / name
    assert path.stat().st_size == record['bytes'], name
    assert hashlib.sha256(path.read_bytes()).hexdigest() == record['sha256'], name
print(f"PASS: {len(manifest['files'])} archived files match their SHA256 records")
