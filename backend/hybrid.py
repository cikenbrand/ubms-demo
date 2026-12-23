"""Hybrid inference, lossless per-sample masks and review rendering."""
import csv
import io
from zipfile import ZipFile, ZIP_STORED
from collections import deque

import cv2 as cv
import numpy as np
import torch

from .unet import predict_pixels, predict_batch
from .detectors import mask_hit
from .exclusions import disk, equipment
from .separation import separate_bubbles


def diver_guard(image, model, device):
    """Protect people and nearby gear without relying on training footage IDs or Studio caches."""
    return _guard(image, _people(image, model, device)[0])


def _people(images, model, device, predictor=None):
    return model.predict(source=images, predictor=predictor, classes=[0], conf=.16, imgsz=896, device=device,
                         half=device!='cpu', retina_masks=True, save=False, verbose=False, max_det=12)


def _guard(image, result):
    h, w = image.shape[:2]
    side = min(908, w)
    size = side, max(1, round(h*side/w))
    if result.masks is None:
        return None
    people = np.zeros(size[::-1], np.uint8)
    for mask in result.masks.data.byte().cpu().numpy():
        people |= cv.resize(mask, size, interpolation=cv.INTER_NEAREST)
    gear = equipment(cv.resize(image,size,interpolation=cv.INTER_AREA))
    # Work locally so a blue or purple background cannot suppress a whole recording.
    n, labels, stats, _ = cv.connectedComponentsWithStats(people)
    support = np.bincount(labels.ravel(),weights=(gear!=0).ravel(),minlength=n)
    use = (stats[:,4] >= people.size*.002) & ((support >= .04*stats[:,4]) | (stats[:,4] >= people.size*.04))
    use[0] = False
    if not use.any():
        return None
    people = cv.dilate(np.uint8(use[labels]), disk(4))
    near = cv.dilate(people,cv.getStructuringElement(cv.MORPH_RECT,(81,81)))
    # Keep a rope or hose connected to the diver, even if it crosses the frame.
    n, labels, stats, _ = cv.connectedComponentsWithStats(gear)
    use = (np.bincount(labels.ravel(),weights=near.ravel(),minlength=n)>0) & (stats[:,4] < people.size*.5)
    use[0] = False
    protected = people | np.uint8(use[labels])
    return cv.resize(protected,(w,h),interpolation=cv.INTER_NEAREST)


def reef_support(image):
    """Glint test for bright bubbles in clear blue water above a textured reef.

    Apply the strict blue-water test only in scenes with reef-like texture.
    Otherwise the blue-channel requirement rejects even clear bubbles in green water.
    """
    h,w = image.shape[:2]
    scale = min(1., 960/max(h,w))
    size = max(1,round(w*scale)), max(1,round(h*scale))
    small = cv.resize(image,size,interpolation=cv.INTER_AREA)
    blue,green,_ = cv.split(small)
    water = cv.subtract(cv.blur(blue,(41,41)),cv.blur(green,(41,41)))
    # Sample the centre for scene classification only. Apply the test at full extent.
    sh,sw = green.shape
    detail = cv.blur(cv.absdiff(green,cv.blur(green,(7,7))),(31,31))
    textured = (detail>=4) & (green<130) & (water>=10)
    centre = textured[sh//5:4*sh//5,sw//10:9*sw//10]
    if centre.size == 0 or centre.mean() < .08:
        return np.ones((h,w),np.uint8)
    bright = cv.subtract(green,cv.blur(green,(15,15)))
    neutral = cv.subtract(bright,cv.subtract(blue,cv.blur(blue,(15,15))))
    # Strong neutral glints can also stand out against a darker background.
    glints = ((blue>=240) & (green>=195) & (bright>=15) & (water>=16) &
              (neutral>=6) & ((cv.blur(blue,(25,25))>=185) | (neutral>=20)))
    count = cv.boxFilter(glints.astype(np.uint8),cv.CV_16U,(25,25),
                         normalize=False,borderType=cv.BORDER_CONSTANT)
    support = cv.dilate(np.uint8(count>=6),disk(6))
    return cv.resize(support,(w,h),interpolation=cv.INTER_NEAREST)


class Hybrid:
    def __init__(self, instances, unet, person, device):
        self.instances = instances
        self.unet = unet
        self.person = person
        self.device = device

    @torch.inference_mode()
    def detect_layers(self, bgr, minimum, threshold, plume_threshold, exclude_reef=False):
        guard = diver_guard(bgr, self.person, self.device) if self.person is not None else None
        instances = self.instances.instances(bgr,threshold)
        return self._combine(bgr, guard, instances, minimum, plume_threshold, exclude_reef)

    @torch.inference_mode()
    def detect_batch(self, images, minimum, threshold, plume_threshold, exclude_reef=False, engines=None):
        """Batch neural inference only. Keep mask geometry and temporal processing frame-local."""
        if not images or any(im.shape != images[0].shape for im in images):
            raise ValueError('Expected a non-empty batch of equally sized frames.')
        if self.person is not None:
            people = _people(images, self.person, self.device, engines.person if engines else None)
            guards = [_guard(im, res) for im, res in zip(images, people, strict=True)]
        else:
            guards = [None] * len(images)
        results = self.instances.predict(images, threshold, engines.bubble if engines else None)
        probs = predict_batch(self.unet, images, engines.unet if engines else None)
        return [self._combine(im, guard, self.instances.unpack(res, im), minimum,
                              plume_threshold, exclude_reef, prob)
                for im, guard, res, prob in zip(images, guards, results, probs, strict=True)]

    def _combine(self, bgr, guard, instances, minimum, plume_threshold, exclude_reef, probability=None):
        blocked = guard.copy() if guard is not None else np.zeros(bgr.shape[:2], np.uint8)
        hits = []
        for mask, score in instances:
            # Bound the entire instance, including disconnected parts. Keep coordinates
            # in source pixels while measuring and compositing only its occupied region.
            x,y,w,h = cv.boundingRect(mask)
            if not w or not h:
                continue
            region = np.s_[y:y+h,x:x+w]
            part = mask[region]
            hit = mask_hit(part,score,minimum,offset=(x,y))
            if hit is None:
                continue
            if guard is not None and cv.countNonZero(cv.bitwise_and(guard[region],part)) >= .35*hit['area']:
                continue
            hit['origin'] = 'yolo'
            cv.bitwise_or(blocked[region],part,dst=blocked[region])
            hits.append(hit)
        if probability is None:
            probability = predict_pixels(self.unet,bgr)
        if not np.isfinite(probability).all():
            raise ValueError('Non-finite U-Net output.')
        mask = np.uint8(probability>=plume_threshold)*255
        if guard is not None:
            mask[guard!=0] = 0
        hits.extend(separate_bubbles(mask, probability, blocked, minimum, plume_threshold))
        if exclude_reef:
            support = reef_support(bgr)
            hits = [obj for obj in hits if support[int(obj['y']),int(obj['x'])]]
            mask[support==0] = 0
        return hits, mask


def encode(mask):
    ok, buf = cv.imencode('.png',mask,[cv.IMWRITE_PNG_COMPRESSION,2,cv.IMWRITE_PNG_BILEVEL,1])
    if not ok:
        raise ValueError('Cannot encode the plume mask.')
    return buf.tobytes()


class Plumes:
    """Hold compressed masks in memory until the tracker has decided which instances survive."""

    def __init__(self, stack, archive, *, packed=False):
        self.masks = deque()
        self.packed = packed
        self.archive = stack.enter_context(ZipFile(archive,'w',compression=ZIP_STORED))

    def spool(self, mask):
        # The cloud container can hold the entire clip at one bit per pixel.
        # Keep PNG staging for lower-memory local deployments.
        if self.packed:
            self.masks.append((np.packbits(mask), mask.shape))
        else:
            self.masks.append(encode(mask))

    def render(self, index, row, image=None):
        if self.packed:
            bits, (h,w) = self.masks.popleft()
            mask = np.unpackbits(bits,count=h*w).reshape(h,w)
            mask *= 255
        else:
            mask = cv.imdecode(np.frombuffer(self.masks.popleft(),np.uint8),cv.IMREAD_GRAYSCALE)
        if mask is None:
            raise ValueError('Missing plume mask.')
        # Only remove outlines that will be displayed. A rejected short track may still be plume.
        for obj in row['hits']:
            rings = [np.asarray(r,np.int32) for r in [obj['outline'], *obj.get('extra_outlines',[])]]
            cv.drawContours(mask,rings,-1,0,cv.FILLED)
        count = cv.countNonZero(mask)
        blob = encode(mask)
        name = f'masks/{index:08d}.png'
        self.archive.writestr(name,blob)
        # ZIP_STORED on a seekable local file keeps each PNG contiguous. The viewer requests
        # only the byte ranges around the selected frame, including on very long recordings.
        start = self.archive.fp.tell()-len(blob)
        row['plume'] = dict(pixels=count, coverage_pct=round(100*count/mask.size,6), file=name,
                            offset=start, length=len(blob))
        if image is not None and count:
            h,w = image.shape[:2]
            alpha = cv.resize(mask,(w,h),interpolation=cv.INTER_AREA).astype(np.float32)[:,:,None]*(.72/255.)
            image[:] = image*(1-alpha) + np.array([161,31,255],np.float32)*alpha

    def finish(self, timeline):
        out = io.StringIO(newline='')
        writer = csv.writer(out)
        writer.writerow(['sample_index','source_time_s','plume_pixels','plume_coverage_pct','instances','mask_file'])
        for i,row in enumerate(timeline):
            p = row['plume']
            writer.writerow([i,row['time'],p['pixels'],p['coverage_pct'],len(row['hits']),p['file']])
        data = out.getvalue().encode()
        self.archive.writestr('plume.csv',data)
        return data
