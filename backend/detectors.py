"""Pinned V5.1 Hybrid inference. Run one job at a time on a worker."""
from functools import lru_cache
from pathlib import Path
import hashlib
import os
import math
import cv2
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
YOLO = ROOT/'models/ubms-bubble-v4.pt'
UNET = ROOT/'models/ubms-unet-v51.pt'
YOLO_SHA = 'a4bfc1c8835a6b62bfc3791a1c0d0ba8fd956e69628e12a80a34629cdc1bdea6'
UNET_SHA = '97f1e29e26c522fba4687ee2efe54aaeb42f0bcf391cd1834450006d840050e1'
IMAGE_SIZE = 1280
MAX_DET = 100
NMS_IOU = .7
NAME = 'UBMS V5.1 Hybrid'
os.environ.update(YOLO_OFFLINE='true', YOLO_AUTOINSTALL='false')
os.environ.setdefault('YOLO_CONFIG_DIR',str(ROOT/'runtime/yolo'))
Path(os.environ['YOLO_CONFIG_DIR']).mkdir(parents=True,exist_ok=True)
cv2.setNumThreads(2)
torch.set_num_threads(3)


def device_name():
    return 'cuda:0' if os.getenv('UBMS_DEVICE','auto')!='cpu' and torch.cuda.is_available() else 'cpu'


@lru_cache(maxsize=1)
def networks():
    from .unet import load_unet
    for path,expected in ((YOLO,YOLO_SHA),(UNET,UNET_SHA)):
        if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest()!=expected:
            raise ValueError(f'Check model file {path.name}.')
    device = device_name()
    return Segmenter(device), load_unet(UNET,device)[0], device


def load_detector(exclude_divers):
    from .hybrid import Hybrid
    from .exclusions import person_model, COCO
    instances, unet, device = networks()
    person = person_model() if exclude_divers else None
    net = Hybrid(instances, unet, person, device)
    info = dict(detector='hybrid-v51',device=device,
                device_name='CPU' if device=='cpu' else torch.cuda.get_device_name(0),
                checkpoint=YOLO.name, sha256=YOLO_SHA, input_size=IMAGE_SIZE,
                semantic=dict(checkpoint=UNET.name, sha256=UNET_SHA, input_size=960,
                              diver_filter=COCO if exclude_divers else None),
                separation='components_watershed_v1', area_method='mask_pixels')
    return net,info


def mask_hit(mask, score, minimum, offset=(0,0)):
    """Measure the full binary instance, including disjoint parts and excluding holes."""
    moments = cv2.moments(mask, binaryImage=True)
    area = int(moments['m00'])
    diameter = 2 * math.sqrt(area / math.pi)
    if not area or diameter < minimum:
        return None
    contours, _ = cv2.findContours(mask, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE, offset=offset)
    rings = [c.reshape(-1, 2).tolist() for c in sorted(contours, key=cv2.contourArea, reverse=True)
             if len(c) >= 3]
    if not rings:
        return None
    # Translate the integer pixel sums before division to preserve centroid rounding.
    hit = dict(x=round((moments['m10']+offset[0]*area)/area, 2),
               y=round((moments['m01']+offset[1]*area)/area, 2),
               diameter=round(diameter, 3), area=area, score=round(score, 4), outline=rings[0])
    if len(rings) > 1:
        hit['extra_outlines'] = rings[1:]
    return hit


class Segmenter:
    def __init__(self, device):
        from ultralytics import YOLO as Model
        self.model = Model(str(YOLO))
        if self.model.task!='segment' or self.model.names!={0:'bubble'}:
            raise ValueError('Invalid bubble model.')
        self.device = device

    @torch.inference_mode()
    def instances(self, bgr, threshold):
        return self.unpack(self.predict(bgr, threshold)[0], bgr)

    @torch.inference_mode()
    def predict(self, images, threshold, predictor=None):
        try:
            return self.model.predict(
                source=images, predictor=predictor, device=self.device, half=self.device != 'cpu',
                imgsz=IMAGE_SIZE, conf=threshold, iou=NMS_IOU, max_det=MAX_DET,
                rect=True, retina_masks=True, augment=False, verbose=False, save=False,
            )
        except torch.cuda.OutOfMemoryError as exc:
            raise ValueError('GPU memory full. Try CPU mode.') from exc
        except Exception as exc:
            raise ValueError('YOLO11n-seg inference failed. Check the detector runtime.') from exc

    @staticmethod
    def unpack(result, bgr):
        if result.masks is None:
            return []
        if tuple(result.masks.data.shape[1:]) != bgr.shape[:2]:
            raise ValueError('Mask dimensions differ from the source frame.')
        masks = result.masks.data.to(torch.uint8).cpu().numpy()
        return zip(masks, result.boxes.conf.tolist(), strict=True)
