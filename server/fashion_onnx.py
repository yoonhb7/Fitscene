"""YOLO end-to-end instance segmentation using ONNX Runtime, without PyTorch.

Input/output contracts are checked against the pinned model's actual metadata.
The web UI intentionally exposes only the garment categories it supports.
"""
from __future__ import annotations
import ast
import base64
import io
import threading
from pathlib import Path
import numpy as np
from PIL import Image
import onnxruntime as ort
from server.attributes import analyze_garment_attributes

LOW_CONFIDENCE_THRESHOLD = 0.55

LABELS={
    'short_sleeve_top':'반팔',
    'long_sleeve_top':'긴팔',
    'short_sleeve_outwear':'아우터',
    'long_sleeve_outwear':'아우터',
    'vest':'반팔',
    'sling':'반팔',
    'shorts':'반바지',
    'trousers':'긴바지',
    'skirt':'치마',
    'short_sleeve_dress':'치마',
    'long_sleeve_dress':'치마',
    'vest_dress':'치마',
    'sling_dress':'치마',
}

class FashionDetector:
    def __init__(self, weights: Path):
        options=ort.SessionOptions()
        options.intra_op_num_threads=2
        options.inter_op_num_threads=1
        self.session=ort.InferenceSession(str(weights),sess_options=options,providers=['CPUExecutionProvider'])
        self.input=self.session.get_inputs()[0]
        self.size=int(self.input.shape[-1])
        self.names=ast.literal_eval(self.session.get_modelmeta().custom_metadata_map['names'])
        self.lock=threading.Lock()

    def predict(self,image: Image.Image, threshold:float=.30):
        size=self.size
        ratio=min(size/image.width,size/image.height)
        w,h=round(image.width*ratio),round(image.height*ratio)
        pad_x,pad_y=(size-w)//2,(size-h)//2
        padded=Image.new('RGB',(size,size),(114,114,114))
        padded.paste(image.resize((w,h),Image.Resampling.BILINEAR),(pad_x,pad_y))
        tensor=np.asarray(padded,dtype=np.float32).transpose(2,0,1)[None]/255
        with self.lock: outputs=self.session.run(None,{self.input.name:tensor})
        detections=outputs[0][0]
        if detections.ndim!=2 or detections.shape[1]!=38:
            raise ValueError('The configured ONNX file has an unsupported output contract.')
        prototypes=outputs[1][0]
        boxes=[]
        for row in sorted(detections,key=lambda r:float(r[4]),reverse=True):
            score=float(row[4])
            if score<threshold:continue
            raw_label=self.names.get(int(row[5]),'')
            label=LABELS.get(raw_label)
            if not label:continue
            mx1,my1,mx2,my2=map(float,row[:4])
            x1=max(0,min(image.width,(mx1-pad_x)/ratio));y1=max(0,min(image.height,(my1-pad_y)/ratio))
            x2=max(0,min(image.width,(mx2-pad_x)/ratio));y2=max(0,min(image.height,(my2-pad_y)/ratio))
            if x2-x1<8 or y2-y1<8:continue
            # YOLO26 is end-to-end but NMS + same-class containment prevents duplicate UI boxes.
            duplicate=False
            area=(x2-x1)*(y2-y1)
            for previous in boxes:
                a=previous['_pixels']
                inter=max(0,min(x2,a[2])-max(x1,a[0]))*max(0,min(y2,a[3])-max(y1,a[1]))
                prev_area=(a[2]-a[0])*(a[3]-a[1])
                union=area+prev_area-inter
                iou=inter/union if union else 0.0
                contain=inter/max(min(area,prev_area),1e-6)
                if iou>0.45 or (previous['label']==label and contain>0.75):
                    duplicate=True;break
            if duplicate:continue
            item={
                'x':round(x1/image.width*100,3),
                'y':round(y1/image.height*100,3),
                'w':round((x2-x1)/image.width*100,3),
                'h':round((y2-y1)/image.height*100,3),
                'label':label,
                'class_name':raw_label,
                'confidence':round(score,3),
                'low_confidence':score<LOW_CONFIDENCE_THRESHOLD,
                '_pixels':[x1,y1,x2,y2],
            }
            # Reconstruct the instance mask in original image coordinates.
            logits=np.tensordot(row[6:38],prototypes,axes=(0,0))
            mask=Image.fromarray((logits>0).astype(np.uint8)*255).resize((size,size),Image.Resampling.BILINEAR)
            mask=mask.crop((pad_x,pad_y,pad_x+w,pad_y+h)).resize(image.size,Image.Resampling.BILINEAR)
            bounds=(int(x1),int(y1),int(x2),int(y2))
            mask_crop=mask.crop(bounds)
            mask_coverage=float((np.asarray(mask_crop)>=128).mean()) if mask_crop.width and mask_crop.height else 0.0
            if mask_coverage>=0.08:
                crop=image.crop(bounds).convert('RGBA')
                crop.putalpha(mask_crop)
            else:
                crop=image.crop(bounds).convert('RGB')
            attrs=analyze_garment_attributes(crop)
            item.update(attrs)
            crop.thumbnail((500,650),Image.Resampling.LANCZOS)
            buffer=io.BytesIO();crop.save(buffer,format='PNG',optimize=True)
            item['cutout']='data:image/png;base64,'+base64.b64encode(buffer.getvalue()).decode()
            boxes.append(item)
            if len(boxes)>=20:break
        for b in boxes:b.pop('_pixels',None)
        return boxes
