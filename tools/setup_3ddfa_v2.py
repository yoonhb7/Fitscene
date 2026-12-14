"""Download the open-source 3DDFA_V2 MobileNet ONNX weight into models/3ddfa_v2/.

Upstream project: https://github.com/cleardusk/3DDFA_V2 (MIT License)
ONNX conversion mirror: https://huggingface.co/medicreal/FE_Models (mb1_120x120.onnx)
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import urllib.request

ROOT = Path(__file__).resolve().parents[1]
DEST_DIR = ROOT / 'models' / '3ddfa_v2'
DEST = DEST_DIR / 'mb1_120x120.onnx'
PROVENANCE = DEST_DIR / 'provenance.json'
URL = 'https://huggingface.co/medicreal/FE_Models/resolve/main/mb1_120x120.onnx'


def main() -> None:
    DEST_DIR.mkdir(parents=True, exist_ok=True)
    if DEST.exists():
        digest = hashlib.sha256(DEST.read_bytes()).hexdigest()
        print(f'3DDFA_V2 ONNX already exists: {DEST} (sha256={digest[:16]}...)')
        return

    print(f'Downloading 3DDFA_V2 ONNX from {URL} ...')
    tmp = DEST.with_suffix('.download')
    try:
        with urllib.request.urlopen(URL, timeout=90) as resp, tmp.open('wb') as out:
            while chunk := resp.read(1024 * 1024):
                out.write(chunk)
        digest = hashlib.sha256(tmp.read_bytes()).hexdigest()
        tmp.replace(DEST)
        PROVENANCE.write_text(
            json.dumps(
                {
                    'model': '3DDFA_V2 mb1_120x120.onnx',
                    'upstream': 'https://github.com/cleardusk/3DDFA_V2',
                    'license': 'MIT',
                    'download_url': URL,
                    'sha256': digest,
                },
                indent=2,
                ensure_ascii=False,
            ),
            encoding='utf-8',
        )
        print(f'Downloaded and saved: {DEST}')
        print(f'SHA-256: {digest}')
    except Exception as exc:
        if tmp.exists():
            tmp.unlink(missing_ok=True)
        raise SystemExit(
            f'Download failed: {exc}\n'
            'Alternatively, clone https://github.com/cleardusk/3DDFA_V2, export mb1_120x120.onnx, '
            f'and place it at: {DEST}'
        ) from exc


if __name__ == '__main__':
    main()
