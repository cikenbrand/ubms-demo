"""Decode by presentation time, analyse source pixels and encode review movies."""
import io
import csv
import time
from fractions import Fraction
import json
import statistics
from collections import defaultdict
from contextlib import ExitStack
from typing import Literal
import av
import cv2
import numpy as np
from pydantic import BaseModel, ConfigDict, Field

from .detectors import NAME, load_detector
from .tracker import Tracker
from .hybrid import Plumes

MAX_SECONDS = 30
MAX_BYTES = 50 * 1024**2
MAX_PIXELS = 4_194_304
MAX_FRAMES = 900


class Options(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)
    minimum: float = Field(default=18, ge=2, le=2000)
    px_per_mm: float | None = Field(default=None, ge=.000001, le=1e6)
    exclude_divers: bool = True
    exclude_hud: Literal[False] = False
    exclude_reef: bool = True
    threshold: float = Field(default=.5,ge=.05,le=1)
    plume_threshold: float = Field(default=.5,ge=.05,le=1)
    min_hits: int = Field(default=2, ge=1, le=30)


def open_video(path):
    header = path[:16]
    if header.startswith(b'\x1aE\xdf\xa3'):
        fmt = 'matroska'
    elif header.startswith(b'RIFF') and header[8:12]==b'AVI ':
        fmt = 'avi'
    elif header[4:8] in (b'ftyp', b'wide', b'free', b'moov', b'mdat'):
        fmt = 'mov'
    else:
        raise ValueError('Unsupported container. Choose MP4, MOV, MKV, WebM or AVI.')
    return av.open(io.BytesIO(path), format=fmt, options={'protocol_whitelist':'file', 'enable_drefs':'0'})


def fps_of(s):
    return float(s.average_rate or s.guessed_rate or 30)


def inspect_video(path):
    with open_video(path) as source:
        stream = source.streams.video[0]
        duration = float(stream.duration*stream.time_base) if stream.duration else source.duration/av.time_base if source.duration else None
        if not duration or not 0<duration<=MAX_SECONDS+.001:
            raise ValueError('Select a clip with a readable duration of up to 30 seconds.')
        if not 0<fps_of(stream)<=120 or duration*fps_of(stream)>MAX_FRAMES+.5:
            raise ValueError('Use up to 900 frames at 120 fps or less.')
        if stream.width*stream.height>MAX_PIXELS:
            raise ValueError('Use a video up to 4 megapixels per frame.')
        f = next(source.decode(stream))
        width,height = f.width,f.height
        if width<16 or height<16 or width*height>MAX_PIXELS or max(width,height)>4096:
            raise ValueError('Unsupported frame dimensions.')
        return dict(width=width,height=height,fps=round(fps_of(stream),5),duration=duration,
                    codec=stream.codec_context.name)


def frames(path):
    with open_video(path) as source:
        stream = source.streams.video[0]
        fps = fps_of(stream)
        t0 = stream.start_time or 0
        for n,frame in enumerate(source.decode(stream)):
            t = float((frame.pts-t0)*stream.time_base) if frame.pts is not None else n/fps
            if n>=MAX_FRAMES or t>MAX_SECONDS+.001:
                raise ValueError('Video exceeds the frame or duration limit.')
            yield max(t,0.),frame


def add_stream(stack, target, w, h, rate):
    out = stack.enter_context(av.open(target,'w',format='mp4'))
    video = out.add_stream('libx264',rate=rate)
    video.width,video.height=w,h
    video.pix_fmt='yuv420p'
    video.options={'preset':'veryfast','crf':'18','g':'24','threads':'3'}

    def write(frame=None):
        for packet in video.encode(frame):
            out.mux(packet)
    return write


def projection(record,scale):
    d = record['diameter']
    return dict(track_id=record['track'],model_score=record['score'],x_px=record['x'],y_px=record['y'],
                area_px2=record['area'],diameter_px=d,
                area_mm2=round(record['area']/scale**2,6) if scale else None,
                diameter_mm=round(d/scale,6) if scale else None)


def _place_label(occupied, bounds, full, short):
    """Reserve a clear slot near the contour, falling back to the ID in tight groups."""
    height,width = occupied.shape
    x,y,w,h = bounds
    cx,cy = x+w//2,y+h//2
    for label in (full, short):
        length = cv2.getTextSize(label,cv2.FONT_HERSHEY_SIMPLEX,.43,1)[0][0]+9
        for gap in (5,28,51):
            for top in (y-20-gap, y+h+gap, cy-10):
                if not 0 <= top <= height-20:
                    continue
                for left in (cx-length//2, x+w+gap, x-gap-length):
                    left = max(0,min(left,width-length))
                    if length > width or cv2.countNonZero(occupied[top:top+20,left:left+length]):
                        continue
                    cv2.rectangle(occupied,(left-2,top-2),(left+length+1,top+21),1,-1)
                    return label,left,top,length
    return None


def annotate(image, hits, scale, px_per_mm):
    # In V5 a frame can contain many more IDs. Protect all bubbles before placing
    # the first label, then draw connectors underneath the text and contours.
    layout = bool(hits and 'origin' in hits[0])
    if layout:
        occupied = np.zeros(image.shape[:2],np.uint8)
        for obj in hits:
            for ring in [obj['outline'], *obj.get('extra_outlines', [])]:
                x,y,w,h = cv2.boundingRect(np.rint(np.asarray(ring)*scale).astype(np.int32))
                cv2.rectangle(occupied,(x-2,y-2),(x+w+2,y+h+2),1,-1)
    labels = []
    for obj in hits:
        lines=[np.rint(np.asarray(ring)*scale).astype(np.int32)
               for ring in [obj['outline'], *obj.get('extra_outlines', [])]]
        color=(142,236,106) if obj.get('origin') in ('component','watershed') else (243,241,65)
        cv2.polylines(image,lines,True,color,2,cv2.LINE_AA)
        x,y=map(int,lines[0].min(axis=0))
        size = f"{obj['diameter']/px_per_mm:.2f} mm" if px_per_mm else f"{obj['diameter']:.1f} px"
        label=f"#{obj['track']}  {size}"
        if layout:
            bounds = cv2.boundingRect(lines[0])
            placement = _place_label(occupied,bounds,label,f"#{obj['track']}")
            if placement:
                text,left,top,length = placement
                cx,cy = np.rint(np.array([obj['x'],obj['y']])*scale).astype(int)
                end = (min(max(cx,left),left+length),min(max(cy,top),top+20))
                if abs(end[0]-cx)>bounds[2]/2+8 or abs(end[1]-cy)>bounds[3]/2+8:
                    nearest = min(lines[0],key=lambda pt:(pt[0]-end[0])**2+(pt[1]-end[1])**2)
                    cv2.line(image,tuple(nearest),end,color,1,cv2.LINE_AA)
                labels.append((text,left,top,length,color))
            continue
        x=min(x,max(0,image.shape[1]-128))
        y=max(22,y)
        cv2.rectangle(image,(x,y-21),(x+125,y-2),(20,27,33),-1)
        cv2.putText(image,label,(x+3,y-7),cv2.FONT_HERSHEY_SIMPLEX,.43,color,1,cv2.LINE_AA)
    for text,left,top,length,color in labels:
        cv2.rectangle(image,(left,top),(left+length-1,top+19),(20,27,33),-1)
        cv2.putText(image,text,(left+4,top+14),cv2.FONT_HERSHEY_SIMPLEX,.43,color,1,cv2.LINE_AA)


def analyse(source, opts: Options, progress):
    """Produce downloadable artifacts without writing media to the filesystem."""
    meta = inspect_video(source)
    started = time.perf_counter()
    net, info = load_detector(opts.exclude_divers)
    try:
        return _run(source, meta, opts, net, info, progress, started)
    finally:
        # Ultralytics caches its last frame and masks on the predictor.
        net.instances.model.predictor = None
        if net.person is not None:
            net.person.predictor = None


def _run(source, meta, opts, net, info, progress, started):
    w,h = meta['width'],meta['height']
    scale = min(1.,1280/w,900/h)
    ow,oh = max(2,2*round(w*scale/2)),max(2,2*round(h*scale/2))
    rate = Fraction(meta['fps']).limit_denominator(10000)
    tracker = Tracker()
    counts = defaultdict(int)
    timeline = []
    masks, review, annotated = io.BytesIO(), io.BytesIO(), io.BytesIO()
    observations, tracks_csv = io.StringIO(newline=''), io.StringIO(newline='')
    fields = ['sample_index','source_time_s','track_id','model_score','x_px','y_px','area_px2',
              'diameter_px','area_mm2','diameter_mm','model','origin','score_type']
    table = csv.DictWriter(observations,fieldnames=fields)
    table.writeheader()
    series = defaultdict(list)
    separated = defaultdict(int)
    with ExitStack() as outer:
        plumes = Plumes(outer,masks)
        with ExitStack() as stack:
            write = add_stream(stack,review,ow,oh,rate)
            for i,(t,frame) in enumerate(frames(source)):
                progress(min(.79,.79*t/meta['duration']),i)
                if (frame.width,frame.height)!=(w,h):
                    raise ValueError('The video resolution changes during playback.')
                bgr = frame.to_ndarray(format='bgr24')
                hits,mask = net.detect_layers(bgr,opts.minimum,opts.threshold,opts.plume_threshold,
                                              exclude_reef=opts.exclude_reef)
                tracker.step(i,hits)
                for obj in hits:
                    counts[obj['track']] += 1
                timeline.append(dict(time=round(t,6),hits=hits))
                plumes.spool(mask)
                proxy = frame.reformat(width=ow,height=oh,format='yuv420p')
                proxy.pts,proxy.time_base = i,1/rate
                write(proxy)
            write()
        if not timeline:
            raise ValueError('No decodable frames.')
        display = {}
        review.seek(0)
        with ExitStack() as stack:
            reader = stack.enter_context(av.open(review,format='mp4'))
            write = add_stream(stack,annotated,ow,oh,rate)
            for i,(row,picture) in enumerate(zip(timeline,reader.decode(video=0),strict=True)):
                progress(.8+.19*i/len(timeline),len(timeline))
                row['hits'] = [o for o in row['hits'] if counts[o['track']]>=opts.min_hits]
                for obj in row['hits']:
                    tid = obj['track'] = display.setdefault(obj['track'],len(display)+1)
                    series[tid].append((i,obj['diameter']))
                    from_mask = obj['origin']!='yolo'
                    separated[tid] += int(from_mask)
                    table.writerow(dict(sample_index=i,source_time_s=row['time'],model=NAME,
                        origin=obj['origin'],score_type='mean_unet_probability' if from_mask else 'yolo_confidence',
                        **projection(obj,opts.px_per_mm)))
                image = picture.to_ndarray(format='bgr24')
                plumes.render(i,row,image)
                annotate(image,row['hits'],np.array([ow/w,oh/h]),opts.px_per_mm)
                encoded = av.VideoFrame.from_ndarray(image,format='bgr24')
                encoded.pts,encoded.time_base = i,1/rate
                write(encoded)
            write()
        coverage = plumes.finish(timeline)
    tracks = []
    summary = csv.writer(tracks_csv)
    summary.writerow(['track_id','first_time_s','last_time_s','hits','median_diameter_px',
                      'median_diameter_mm','model','separated_hits'])
    for tid,values in series.items():
        first,last = values[0][0],values[-1][0]
        median = round(statistics.median(v for _,v in values),3)
        tracks.append(dict(id=tid,count=len(values),first=first,last=last,median=median,separated_hits=separated[tid]))
        summary.writerow([tid,timeline[first]['time'],timeline[last]['time'],len(values),median,
                          round(median/opts.px_per_mm,6) if opts.px_per_mm else None,NAME,separated[tid]])
    info['elapsed_s'] = round(time.perf_counter()-started,2)
    report = dict(model=NAME,inference=info,source='Video',width=w,height=h,review_fps=float(rate),
                  options=dict(detector='hybrid-v51',step=1,**opts.model_dump()),tracks=tracks,frames=timeline)
    return {'review.mp4':review.getvalue(),'annotated.mp4':annotated.getvalue(),
            'results.json':json.dumps(report,separators=(',',':'),allow_nan=False).encode(),
            'tracks.csv':tracks_csv.getvalue().encode(),'measurements.csv':observations.getvalue().encode(),
            'plume.zip':masks.getvalue(),'plume.csv':coverage}

