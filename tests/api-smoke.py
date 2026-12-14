"""Exercise the running localhost API, deleting only the backup this test creates."""
import base64
import io
import json
import urllib.error
import urllib.request
from PIL import Image

BASE='http://127.0.0.1:8787'
def request(path,payload=None,method=None,origin=None):
    headers={'Content-Type':'application/json'}
    if origin:headers['Origin']=origin
    req=urllib.request.Request(BASE+path,data=json.dumps(payload).encode() if payload is not None else None,headers=headers,method=method)
    try:
        with urllib.request.urlopen(req,timeout=10) as r:return r.status,json.load(r)
    except urllib.error.HTTPError as e:return e.code,json.load(e)

status,health=request('/api/health');assert status==200 and health['status']=='ok'
buffer=io.BytesIO();Image.new('RGB',(16,16),'#ff0000').save(buffer,format='PNG')
image='data:image/png;base64,'+base64.b64encode(buffer.getvalue()).decode()
status,data=request('/api/analyze',{'image':image});assert status==200 and data['colors'][0]['hex']=='#ff0000'
status,_=request('/api/analyze',{'image':'not an image'});assert status==400
status,_=request('/api/analyze',{'image':image},origin='https://untrusted.example');assert status==403
status,data=request('/api/detect',{'image':image});assert status in (200,503)
if health.get('onnx'):
    sample='data:image/png;base64,'+base64.b64encode(open('public/assets/closet.png','rb').read()).decode()
    status,detected=request('/api/detect',{'image':sample})
    assert status==200 and detected['boxes'] and detected['model'].startswith('YOLO')
    assert all(0<=b['x']<100 and 0<=b['y']<100 and 0<b['w']<=100 and 0<b['h']<=100 and b['cutout'].startswith('data:image/png;base64,') for b in detected['boxes'])
    print('PASS: actual ONNX garment inference and instance mask crop:',len(detected['boxes']),'regions')
state={'version':1,'items':[],'plans':[],'test_only':True}
status,backup=request('/api/backups',state);assert status==200
try:
    status,restored=request('/api/backups/'+str(backup['id']));assert status==200 and restored==state
finally:
    status,deleted=request('/api/backups/'+str(backup['id']),method='DELETE');assert status==200 and deleted['deleted']
status,_=request('/api/backups/'+str(backup['id']));assert status==404
print('PASS: health, image palette, invalid input, origin boundary, honest YOLO status, SQLite save/read/delete')
