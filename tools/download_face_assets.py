"""Restore pinned public model assets. This never reads or uploads user images."""
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import urllib.request

ROOT = Path(__file__).resolve().parents[1]
manifest = json.loads((ROOT / 'public/models/face/provenance.json').read_text(encoding='utf-8'))
for item in manifest['downloads']:
    destination = (ROOT / item['file']).resolve()
    if not destination.is_relative_to(ROOT.resolve()):
        raise ValueError('Model destination must be inside FITSCENE.')
    if destination.exists() and hashlib.sha256(destination.read_bytes()).hexdigest() == item['sha256']:
        print('Ready:', item['file'])
        continue
    if not item['url'].startswith('https://raw.githubusercontent.com/Saganaki22/GNM-Studio/'):
        raise ValueError('Unexpected model source.')
    print('Downloading:', item['file'])
    with urllib.request.urlopen(item['url'], timeout=60) as response:
        data = response.read(40 * 1024 * 1024)
    if hashlib.sha256(data).hexdigest() != item['sha256']:
        raise ValueError('Model checksum did not match; no file was installed.')
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_bytes(data)
subprocess.run([sys.executable, str(ROOT / 'tools/prepare_face_assets.py')], check=True)
print('All face assets are ready. Run npm run build to refresh dist.')
