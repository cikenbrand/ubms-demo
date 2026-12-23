"""Local diver and equipment exclusion support."""
import hashlib
from functools import lru_cache
import cv2 as cv
import numpy as np
from .detectors import ROOT

COCO='55ed65c56c91713d23e8402371c6c49a6fd84f257f7dce452e8d70e41dcbe152'

def disk(r):
    return cv.getStructuringElement(cv.MORPH_ELLIPSE,(r*2+1,r*2+1))


@lru_cache(1)
def person_model():
    path=ROOT/'models/yolo11n-seg.pt'
    if hashlib.sha256(path.read_bytes()).hexdigest()!=COCO:
        raise ValueError('Unexpected COCO segmentation checkpoint.')
    from ultralytics import YOLO
    return YOLO(path)


def equipment(im):
    """Dive recording only. Connect dark wetsuits, warm rope, hands and coloured fins."""
    b,g,r=cv.split(im.astype(np.int16))
    gear=((b<110)&(g<60)&(r>g-16))|((b<153)&(g<53))|((r>g+18)&(b<r+9)&(r>105))
    gear|=(b<169)&(g<82)&(b>g*2.46)&(r<g*.49)
    gear|=(r>g-7)&(g<83)&(r>49)&(b>120)
    # The camera switches to warm white balance close to the surface.
    if np.mean(r>g+8)>.22:
        gear=((g<39)&(b<83))|((r>g+43)&(r>b+20))
    gear=cv.morphologyEx(np.uint8(gear),cv.MORPH_OPEN,disk(2))
    gear=cv.morphologyEx(gear,cv.MORPH_CLOSE,disk(7))
    n,lab,stats,_=cv.connectedComponentsWithStats(gear)
    take=stats[:,4]>110
    take[0]=False
    out=np.uint8(take[lab])*255
    # Cover glints inside a silhouette without spanning water between limbs.
    for contour in cv.findContours(out,cv.RETR_CCOMP,cv.CHAIN_APPROX_SIMPLE)[0]:
        if cv.contourArea(contour)<5000:
            cv.drawContours(out,[contour],-1,255,-1)
    return cv.dilate(out,disk(7))
