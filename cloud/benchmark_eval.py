"""Resident-worker validation for UBMS. Return aggregate metrics only."""
import io
import json
import math
import statistics
import time
from zipfile import ZipFile

import av
import cv2
import numpy as np
import torch
from scipy.optimize import linear_sum_assignment

from backend.analysis import analyse, Options, frames
from backend.detectors import load_detector


def fixture(count=120):
    """Repeatable 1080p H.264 workload with ground-truth filled bubble silhouettes."""
    rng = np.random.default_rng(95)
    y, x = np.ogrid[:1080, :1920]
    base = np.zeros((1080, 1920, 3), np.uint8)
    base[:, :, 0] = 179 - y * .035 + 11 * np.sin(x / 290.)
    base[:, :, 1] = 100 - y * .048 + 8 * np.sin(x / 260.)
    base[:, :, 2] = 28 - y * .012
    bubbles = [(int(rng.integers(75, 1845)), int(rng.integers(0, 1200)),
                int(rng.integers(4, 39)), int(rng.integers(3, 10))) for _ in range(42)]
    buf, truth = io.BytesIO(), []
    with av.open(buf, 'w', format='mp4') as writer:
        stream = writer.add_stream('libx264', rate=30)
        stream.width, stream.height, stream.pix_fmt = 1920, 1080, 'yuv420p'
        stream.options = {'preset': 'veryfast', 'threads': '3', 'crf': '20'}
        for n in range(count):
            frame = base.copy()
            truth.append([])
            for label, (cx, cy, r, speed) in enumerate(bubbles):
                p = cx + int(10 * np.sin(n / 9 + cx)), (cy - n * speed) % 1200 - 60
                a = r, max(2, int(.79 * r))
                cv2.ellipse(frame, p, a, 0, 0, 360, (210, 140, 46), -1, cv2.LINE_AA)
                cv2.ellipse(frame, p, a, 0, 0, 360, (222, 188, 97), 1, cv2.LINE_AA)
                cv2.ellipse(frame, p, a, 0, 190, 279, (255, 253, 242), max(1, r//5), cv2.LINE_AA)
                truth[-1].append((label, p, a))
            for packet in stream.encode(av.VideoFrame.from_ndarray(frame, format='bgr24')):
                writer.mux(packet)
        for packet in stream.encode():
            writer.mux(packet)
    return buf.getvalue(), truth


def _region(mask, x=0, y=0):
    u, v, w, h = cv2.boundingRect(mask)
    return (x+u, y+v, mask[v:v+h, u:u+w].copy(), cv2.countNonZero(mask))


def _rings(rings):
    contours = [np.asarray(r, np.int32).reshape(-1, 2) for r in rings]
    x, y, w, h = cv2.boundingRect(np.concatenate(contours))
    canvas = np.zeros((h, w), np.uint8)
    cv2.drawContours(canvas, contours, -1, 255, cv2.FILLED, offset=(-x, -y))
    return _region(canvas, x, y)


def _intersection(a, b):
    ax, ay, am, _ = a
    bx, by, bm, _ = b
    x, y = max(ax, bx), max(ay, by)
    w = min(ax + am.shape[1], bx + bm.shape[1]) - x
    h = min(ay + am.shape[0], by + bm.shape[0]) - y
    if min(w, h) <= 0:
        return 0
    return cv2.countNonZero(cv2.bitwise_and(am[y-ay:y-ay+h, x-ax:x-ax+w], bm[y-by:y-by+h, x-bx:x-bx+w]))


def _synthetic_truth(ellipses, minimum):
    # Draw in render order. A nearer ellipse hides the intersecting part of a previous one.
    ids = np.zeros((1080, 1920), np.uint8)
    for label, p, a in ellipses:
        cv2.ellipse(ids, p, a, 0, 0, 360, label + 1, -1)
    regions = {}
    for label, (cx, cy), (rx, ry) in ellipses:
        x, y = max(0, cx-rx-1), max(0, cy-ry-1)
        end = min(1080, cy+ry+2)
        if end <= y:
            continue
        crop = ids[y:end, x:cx+rx+2]
        region = _region(cv2.inRange(crop, label+1, label+1), x, y)
        if region[3] >= math.pi * minimum**2 / 4:
            regions[label] = region
    return regions, cv2.inRange(ids, 1, 255)


class Metrics:
    """One-to-one instance matching at mask IoU >= .50. Pixel scores include plume."""
    def __init__(self):
        self.tp = self.fp = self.fn = self.cover = self.predicted = self.labelled = 0
        self.errors, self.ious = [], []
        self.n = self.linked = self.switches = 0
        self.previous = {}

    def score(self, actual, truth, hits, mask):
        self.n += 1
        objects = [_rings([h['outline'], *h.get('extra_outlines', [])]) for h in hits]
        union = mask.copy()
        iou = np.zeros((len(objects), len(actual)))
        for i, pred in enumerate(objects):
            x, y, part, area = pred
            target = union[y:y+part.shape[0], x:x+part.shape[1]]
            cv2.bitwise_or(target, part, dst=target)
            for j, ref in enumerate(actual.values()):
                overlap = _intersection(pred, ref)
                iou[i, j] = overlap / (area + ref[3] - overlap)
        self.cover += cv2.countNonZero(cv2.bitwise_and(union, truth))
        self.predicted += cv2.countNonZero(union)
        self.labelled += cv2.countNonZero(truth)
        # Maximise the number of valid matches first, then total IoU.
        rows, cols = linear_sum_assignment(np.where(iou >= .5, 1 + min(iou.shape) + iou, 0), maximize=True)
        matched = {}
        for i, j in zip(rows, cols):
            if iou[i, j] < .5:
                continue
            key = list(actual)[j]
            self.ious.append(float(iou[i, j]))
            self.errors.append(abs(hits[i]['diameter'] - 2 * math.sqrt(actual[key][3] / math.pi)))
            matched[key] = hits[i].get('track')
            if matched[key] is not None and key in self.previous:
                self.linked += 1
                self.switches += int(matched[key] != self.previous[key])
        self.previous = matched
        self.tp += len(matched)
        self.fp += len(objects) - len(matched)
        self.fn += len(actual) - len(matched)

    def summary(self):
        def ratio(a, b):
            return round(a / b, 6) if b else None
        return dict(frames=self.n, tp=self.tp, fp=self.fp, fn=self.fn,
                    precision=ratio(self.tp, self.tp+self.fp), recall=ratio(self.tp, self.tp+self.fn),
                    f1=ratio(2*self.tp, 2*self.tp+self.fp+self.fn),
                    diameter_mae_px=ratio(sum(self.errors), self.tp), matched_iou=ratio(sum(self.ious), self.tp),
                    union_dice=ratio(2*self.cover, self.predicted+self.labelled),
                    union_iou=ratio(self.cover, self.predicted+self.labelled-self.cover),
                    consecutive_matches=self.linked, track_changes=self.switches)


def score_clip(files, truth, minimum):
    result = json.loads(files['results.json'])
    stats = Metrics()
    with ZipFile(io.BytesIO(files['plume.zip'])) as archive:
        for row, labels in zip(result['frames'], truth, strict=True):
            data = archive.read(row['plume']['file'])
            mask = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_GRAYSCALE)
            stats.score(*_synthetic_truth(labels, minimum), row['hits'], mask)
    return dict(tracks=len(result['tracks']), **stats.summary())


def decode_test(samples):
    result = []
    for image, mask, polygons in samples:
        frame = cv2.imdecode(np.frombuffer(image, np.uint8), cv2.IMREAD_COLOR)
        target = cv2.imdecode(np.frombuffer(mask, np.uint8), cv2.IMREAD_GRAYSCALE)
        assert frame.shape == (1080, 1920, 3) and target.shape == frame.shape[:2]
        result.append((frame, {i: _rings(parts) for i, parts in enumerate(polygons)}, target))
    return result


def detect(net, images, opts, batch, engines):
    args = opts.minimum, opts.threshold, opts.plume_threshold, opts.exclude_reef
    if batch == 1 and engines is None:
        return [net.detect_layers(images[0], *args)]
    return net.detect_batch(images, *args, engines=engines)


def clear(net):
    net.instances.model.predictor = None
    if net.person is not None:
        net.person.predictor = None


def score_test(net, samples, opts, batch, engines):
    stats = Metrics()
    clear(net)
    try:
        for start in range(0, len(samples), batch):
            group = samples[start:start+batch]
            result = detect(net, [item[0] for item in group], opts, batch, engines)
            for (_, objects, truth), (hits, mask) in zip(group, result, strict=True):
                stats.score(objects, truth, hits, mask)
        return stats.summary()
    finally:
        clear(net)


def time_test(net, samples, opts, batch, engines):
    """Detector wall time for independent images, excluding disk I/O, scoring and tracking."""
    clear(net)
    try:
        times = []
        groups = [[entry[0] for entry in samples[i:i+batch]] for i in range(0, len(samples), batch)]
        detect(net, groups[0], opts, batch, engines)
        for _ in range(3):
            torch.cuda.synchronize()
            start = time.perf_counter()
            for group in groups:
                detect(net, group, opts, batch, engines)
            torch.cuda.synchronize()
            times.append(round(time.perf_counter()-start, 4))
        return times
    finally:
        clear(net)


@torch.inference_mode()
def neural_time(net, images, opts, batch, engines):
    """Same three model forwards, no decoding, preprocessing, NMS or CPU mask work."""
    clear(net)
    try:
        detect(net, images[:batch], opts, batch, engines)
        bubble, person = net.instances.model.predictor, net.person.predictor
        a = bubble.preprocess(images[:batch])
        b = person.preprocess(images[:batch])
        c = torch.zeros((batch, 3, 960, 960), device=net.device).to(memory_format=torch.channels_last)
        def forward():
            person.inference(b)
            bubble.inference(a)
            (engines.unet if engines else net.unet)(c)
        for _ in range(3):
            forward()
        times = []
        for _ in range(3):
            torch.cuda.synchronize()
            start = time.perf_counter()
            for _ in range(48 // batch):
                forward()
            torch.cuda.synchronize()
            times.append(round(1000 * (time.perf_counter()-start) / 48, 4))
        return times
    finally:
        clear(net)


def benchmark(samples, trt_batches, repeats):
    from backend.accelerator import Engines
    import tensorrt
    import ultralytics
    net, info = load_detector(True)
    assert 'L40S' in info['device_name']
    data = decode_test(samples)
    opts = Options()
    payload, truth = fixture()
    warmup, _ = fixture(8)
    images = [frame.to_ndarray(format='bgr24') for _, frame in frames(warmup)]
    results = {}
    modes = {'torch1': (1, None), 'torch4': (4, None), 'torch8': (8, None)}
    build, reload_times = {}, {}
    for batch in trt_batches:
        compiled = Engines(net, batch)
        build[batch] = compiled.build_seconds
        # Exercise the serving path from serialized plan bytes. No weights or media on a volume.
        plans = {k: bytes(p.engine.serialize()) for k, p in compiled.plans.items()}
        del compiled
        start = time.perf_counter()
        modes[f'trt{batch}'] = batch, Engines(None, batch, prepared=plans)
        reload_times[batch] = round(time.perf_counter()-start, 4)
        del plans
    def process(batch, engines, source):
        return analyse(source, opts, lambda *_: None, batch_size=batch, engines=engines)
    for name, (batch, engines) in modes.items():
        record = results[name] = dict(batch=batch, seconds=[], build_s=build[batch] if engines else {})
        if engines:
            record['reload_s'] = reload_times[batch]
        process(batch, engines, warmup)
        record['forward_ms_per_frame'] = neural_time(net, images, opts, batch, engines)
        if data:
            record['rov'] = score_test(net, data, opts, batch, engines)
            record['rov_detection_seconds'] = time_test(net, data, opts, batch, engines)
        print(name, 'forward', record['forward_ms_per_frame'], 'ROV', record.get('rov'), flush=True)
    order = list(modes)
    for rep in range(repeats):
        for name in order:
            batch, engines = modes[name]
            torch.cuda.synchronize()
            start = time.perf_counter()
            files = process(batch, engines, payload)
            torch.cuda.synchronize()
            elapsed = time.perf_counter() - start
            record = results[name]
            record['seconds'].append(round(elapsed, 4))
            print(name, rep+1, 'elapsed', round(elapsed, 4), flush=True)
            if not rep:
                record['synthetic'] = score_clip(files, truth, opts.minimum)
                print(name, 'synthetic', record['synthetic'], flush=True)
            del files
        order = order[2:] + order[:2]
    for name, (batch, engines) in modes.items():
        record = results[name]
        if engines:
            record['execution'] = engines.counts()
            # Each branch forwards 8 warmup + 1 setup batch + 3 warmup batches
            # + 3*48 timed examples + the labelled frames and the full videos.
            expected = 8 + 4*batch + 144 + len(data) + repeats*len(truth)
            if data:
                expected += min(batch, len(data)) + 3 * len(data)
            if any(c['accelerated'] != expected or c['fallback'] for c in record['execution'].values()):
                raise RuntimeError(f'Incomplete acceleration: {record["execution"]}, expected {expected}')
        record['median_s'] = statistics.median(record['seconds'])
        record['fps'] = round(len(truth)/record['median_s'], 3)
        record['time_saved_pct'] = round(100*(1-record['median_s']/results['torch1']['median_s']), 2)
    return dict(device=info['device_name'], torch=str(torch.__version__), trt=tensorrt.__version__,
                ultralytics=ultralytics.__version__, options=opts.model_dump(), frames=len(truth),
                width=1920, height=1080, fps=30, results=results)
