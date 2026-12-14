"""Derive a compact static mesh from the pinned Apache-2.0 GNM Studio GLB.

No user data is used. Original sources and checksums live in vendor/gnm-studio.
"""
import gzip
import json
from pathlib import Path
import shutil
import struct

ROOT = Path(__file__).resolve().parents[1]
DEST = ROOT / 'public/models/face'
source_glb = ROOT / 'vendor/gnm-studio/assets/gnm_head_runtime.glb'
if not source_glb.exists():
    source_glb.parent.mkdir(parents=True, exist_ok=True)
    shutil.move(str(DEST / 'gnm_head_runtime.glb'), str(source_glb))
raw = source_glb.read_bytes()
length = struct.unpack_from('<I', raw, 12)[0]
doc = json.loads(raw[20:20 + length])
binary = raw[28 + length:]

def accessor(index):
    item = doc['accessors'][index]
    view = doc['bufferViews'][item['bufferView']]
    components = {'VEC3': 3, 'VEC2': 2, 'SCALAR': 1}[item['type']]
    size = item['count'] * components * 4
    start = view.get('byteOffset', 0) + item.get('byteOffset', 0)
    return binary[start:start + size]

vertex_count = doc['accessors'][0]['count']
index_count = doc['accessors'][3]['count']
compact = b'FSM1' + struct.pack('<II', vertex_count, index_count)
compact += accessor(0) + accessor(1) + accessor(2) + accessor(3)
(DEST / 'gnm_mesh.bin.gz').write_bytes(gzip.compress(compact, mtime=0))
wasm = ROOT / 'node_modules/@mediapipe/tasks-vision/wasm'
(DEST / 'wasm').mkdir(exist_ok=True)
for file in wasm.iterdir():
    if file.is_file():
        shutil.copy2(file, DEST / 'wasm' / file.name)

source = ROOT / 'vendor/gnm-studio/src'
target = ROOT / 'src/face/upstream'
target.mkdir(parents=True, exist_ok=True)
for name in ['customHeadGeometryFit.ts', 'customHeadMeasurements.ts', 'customHeadTypes.ts']:
    text = (source / 'features/customHead' / name).read_text(encoding='utf-8')
    text = text.replace('"../../types"', '"./types"')
    header = '// Adapted from Saganaki22/GNM-Studio, Apache-2.0. See vendor/gnm-studio/LICENSE.\n'
    (target / name).write_text(header + text, encoding='utf-8')
text = (source / 'lib/webIdentityRuntime.ts').read_text(encoding='utf-8')
(target / 'webIdentityRuntime.ts').write_text(header + text, encoding='utf-8')
(target / 'types.ts').write_text('export type Landmark = {x:number;y:number;z:number};\nexport type Blendshape = {name:string;score:number};\nexport type EyeColor = "green"|"blue"|"light_brown"|"dark_brown";\n', encoding='utf-8')
text = (source / 'lib/gnmEyes.ts').read_text(encoding='utf-8').replace('"../types"', '"./types"')
(target / 'gnmEyes.ts').write_text(header + text, encoding='utf-8')
text = (source / 'lib/gnmAnatomy.ts').read_text(encoding='utf-8').replace('import { assetUrl } from "./assets.ts";', 'const assetUrl = (path:string) => `/models/face/${path.split("/").pop()}`;')
(target / 'gnmAnatomy.ts').write_text(header + text, encoding='utf-8')
print(f'Prepared GNM mesh: {vertex_count} vertices, {index_count // 3} triangles; local MediaPipe WASM.')
