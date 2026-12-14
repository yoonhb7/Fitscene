"""Download only the pinned ONNX data file, and verify its digest; run no remote code."""
from pathlib import Path
import hashlib
import urllib.request

ROOT=Path(__file__).resolve().parents[1]
DEST=ROOT/'models'/'fashion.onnx'
REVISION='670bd8b4a9a94c687c85df0b1376497c40a3759b'
EXPECTED='485bc106721febbd82fe24297e12a9fb49a435a552afff1e6b76308716555f76'
URL=f'https://huggingface.co/HasanKabir23/Yolov26s-DeepFashion2/resolve/{REVISION}/best.onnx'

def main():
    if DEST.exists():
        if hashlib.sha256(DEST.read_bytes()).hexdigest()==EXPECTED:
            print('Verified model already exists:',DEST)
            return
        raise SystemExit('An existing model has a different digest. Move it aside before downloading.')
    DEST.parent.mkdir(parents=True,exist_ok=True)
    temporary=DEST.with_suffix('.download')
    with urllib.request.urlopen(URL,timeout=90) as response,temporary.open('wb') as output:
        while chunk:=response.read(1024*1024):output.write(chunk)
    if hashlib.sha256(temporary.read_bytes()).hexdigest()!=EXPECTED:
        raise SystemExit('Model digest mismatch; the downloaded file will not be loaded.')
    temporary.replace(DEST)
    print('Downloaded and verified:',DEST)

if __name__=='__main__':main()
