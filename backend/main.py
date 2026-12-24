"""One process, one inference worker. All job state and media are volatile."""
import asyncio
import io
import json
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager, suppress
from dataclasses import dataclass, field
import logging
import os
import re
import threading
import time

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import Response, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import ValidationError
from starlette.middleware.trustedhost import TrustedHostMiddleware

from .analysis import Options, analyse
from .detectors import NAME, ROOT, device_name

WEB = ROOT / 'frontend/dist'
TTL = 90
MAX_JOBS = int(os.environ.get('UBMS_MAX_JOBS','3'))
PROCESS_SECONDS = int(os.environ.get('UBMS_PROCESS_SECONDS','0'))
TYPES = {'mp4':'video/mp4','json':'application/json','zip':'application/zip','csv':'text/csv'}
REVIEW_STREAM = 'application/vnd.ubms.review'
REVIEW_FILES = ('review.mp4','plume.zip','results.json')
log = logging.getLogger('uvicorn.error')


@dataclass
class Job:
    status: str = 'receiving'
    progress: float = 0
    phase_progress: float | None = None
    frames: int = 0
    seen: float = field(default_factory=time.monotonic)
    cancel: threading.Event = field(default_factory=threading.Event)
    files: dict = field(default_factory=dict)
    error: str = ''
    source: bytes = b''
    upload: io.BytesIO = field(default_factory=io.BytesIO)
    total: int | None = None
    writing: bool = False
    options: Options | None = None


class Stopped(Exception):
    pass


def process(job, options):
    started = time.monotonic()
    def notify(phase, done, total):
        if job.cancel.is_set():
            raise Stopped
        if PROCESS_SECONDS and time.monotonic()-started >= PROCESS_SECONDS:
            raise ValueError('Processing time limit reached. Try a shorter clip.')
        if phase=='preparing':
            job.status = phase
            return
        # Video metadata can underestimate the final frame count. Only mark
        # a phase complete once the next phase starts.
        fraction = min(.9999, done/total)
        job.frames = done if phase=='analysing' else total
        job.phase_progress = fraction
        # Preserve overall progress for clients using the JSON polling API.
        job.progress = .8*fraction if phase=='analysing' else .8+.2*fraction
        job.status = phase

    try:
        notify('preparing',0,0)
        source,job.source = job.source,b''
        output = analyse(source,options,notify)
        if not job.cancel.is_set():
            job.files = output
            job.progress = 1
            job.phase_progress = 1
            job.status = 'complete'
    except Stopped:
        pass
    except ValueError as exc:
        job.error = str(exc)
        job.status = 'failed'
    except Exception as exc:
        log.warning('Analysis failed (%s)',type(exc).__name__)
        job.error = 'Unable to process this video. Try a shorter H.264 MP4 clip.'
        job.status = 'failed'
    finally:
        job.source = b''
        if job.cancel.is_set():
            job.files.clear()


def discard(jobs,key):
    job = jobs.pop(key,None)
    if job:
        job.cancel.set()
        job.upload.close()
        job.source = b''
        job.files.clear()


def expire(jobs):
    for key,job in list(jobs.items()):
        if time.monotonic()-job.seen>TTL:
            discard(jobs,key)


async def reap(jobs):
    while True:
        await asyncio.sleep(3)
        expire(jobs)


@asynccontextmanager
async def lifespan(app):
    app.state.jobs = {}
    pool = app.state.pool = ThreadPoolExecutor(max_workers=1)
    task = asyncio.create_task(reap(app.state.jobs))
    try:
        yield
    finally:
        task.cancel()
        with suppress(asyncio.CancelledError):
            await task
        for key in list(app.state.jobs):
            discard(app.state.jobs,key)
        pool.shutdown(wait=True,cancel_futures=True)


app = FastAPI(title='UBMS Demo',docs_url=None,redoc_url=None,openapi_url=None,lifespan=lifespan)
app.add_middleware(TrustedHostMiddleware,allowed_hosts=['localhost','127.0.0.1','testserver',
    *filter(None,os.environ.get('UBMS_HOSTS','').split(','))])


@app.middleware('http')
async def session_headers(request, call_next):
    if request.url.path.startswith('/api/') and request.headers.get('sec-fetch-site')=='cross-site':
        return JSONResponse({'detail':'Use the same origin.'},status_code=403)
    response = await call_next(request)
    response.headers['Cache-Control'] = 'private, no-store'
    response.headers['X-Content-Type-Options'] = 'nosniff'
    response.headers['X-Frame-Options'] = 'DENY'
    response.headers['Referrer-Policy'] = 'no-referrer'
    return response


def get_job(key):
    job = app.state.jobs.get(key)
    if not job:
        raise HTTPException(404,'This session ended. Upload the video again.')
    job.seen = time.monotonic()
    return job


@app.get('/api/health')
async def health():
    return dict(model=NAME,device='GPU' if device_name()!='cpu' else 'CPU')


@app.post('/api/jobs/{key}',status_code=202)
async def submit(key:str,request:Request):
    if not re.fullmatch('[a-f0-9]{32}',key) or request.headers.get('x-ubms')!='demo':
        raise HTTPException(400,'Invalid upload request.')
    try:
        options = Options.model_validate_json(request.headers.get('x-options','{}'))
    except ValidationError:
        raise HTTPException(422,'Check the analysis settings.')
    jobs = app.state.jobs
    # Without both headers the original single-request API still works.
    offset = request.headers.get('x-upload-offset')
    total = request.headers.get('x-upload-total')
    if offset is None and total is None:
        offset = 0
    elif not all(re.fullmatch('[0-9]{1,16}',v or '') for v in (offset,total)):
        raise HTTPException(400,'Invalid upload range.')
    else:
        offset, total = int(offset), int(total)
        if total<16 or offset>=total:
            raise HTTPException(400,'Invalid upload range.')
    if offset:
        job = get_job(key)
        if (job.status!='receiving' or job.writing or job.total!=total or
                job.options!=options or job.upload.tell()!=offset):
            raise HTTPException(409,'Unexpected upload position or settings.')
    else:
        if key in jobs:
            raise HTTPException(409,'This analysis has already started.')
        if len(jobs)>=MAX_JOBS:
            raise HTTPException(429,'The analysis queue is full. Please try again shortly.')
        job = jobs[key] = Job(total=total,options=options)
    job.writing = True
    try:
        async for chunk in request.stream():
            if job.cancel.is_set():
                raise HTTPException(410,'Upload cancelled.')
            if total is not None and job.upload.tell()+len(chunk)>total:
                raise HTTPException(422,'Upload exceeds declared size.')
            job.seen = time.monotonic()
            job.upload.write(chunk)
        received = job.upload.tell()
        if received==offset or (total is None and received<16):
            raise HTTPException(422,'Empty or incomplete file.')
        if total is not None and received<total:
            return {'accepted':False,'received':received}
        job.source = job.upload.getvalue()
        job.upload.close()
        job.status = 'queued'
        app.state.pool.submit(process,job,options)
        return {'accepted':True,'received':received}
    except BaseException:
        if jobs.get(key) is job:
            discard(jobs,key)
        raise
    finally:
        job.writing = False


def snapshot(job):
    return dict(status=job.status,progress=job.progress,phase_progress=job.phase_progress,
                frames=job.frames,error=job.error)


async def updates(job, include_review=False):
    # A connected viewer keeps the job alive. Send a heartbeat while the model
    # is loading and stop on completion, cancellation or client disconnect.
    previous = None
    started = time.monotonic()
    sent = 0
    while not job.cancel.is_set():
        now = time.monotonic()
        state = snapshot(job)
        if include_review and state['status']=='complete':
            # Frame the binary tail with a final JSON line. Keep all three
            # downloads on the container holding this job's in-memory files.
            files = [job.files[name] for name in REVIEW_FILES]
            state['sizes'] = [len(data) for data in files]
            yield json.dumps(state)+'\n'
            for data in files:
                for offset in range(0,len(data),256*1024):
                    if job.cancel.is_set():
                        return
                    job.seen = time.monotonic()
                    yield data[offset:offset+256*1024]
            return
        # Renew the cloud request and its ownership lease during long analyses.
        if include_review and state['status']!='failed' and now-started>=60:
            job.seen = now
            yield json.dumps(dict(state,resume=True))+'\n'
            return
        if state!=previous or now-sent>=5:
            job.seen = sent = now
            yield json.dumps(state)+'\n'
            previous = state
        if state['status'] in ('complete','failed'):
            return
        await asyncio.sleep(.1)


@app.get('/api/jobs/{key}')
async def progress(key:str,request:Request):
    job = get_job(key)
    if request.headers.get('accept')==REVIEW_STREAM:
        return StreamingResponse(updates(job,include_review=True),media_type=REVIEW_STREAM)
    if request.headers.get('accept')=='application/x-ndjson':
        return StreamingResponse(updates(job),media_type='application/x-ndjson')
    return snapshot(job)


@app.post('/api/jobs/{key}/close',status_code=204)
async def close(key:str):
    # Idempotent for explicit cancel, the final download and pagehide beacons.
    discard(app.state.jobs,key)
    return Response(status_code=204)


@app.get('/api/jobs/{key}/{filename}')
async def artifact(key:str,filename:str):
    job = get_job(key)
    if job.status!='complete' or filename not in job.files:
        raise HTTPException(404,'Output unavailable.')
    return Response(job.files[filename],media_type=TYPES[filename.split('.')[-1]])


if WEB.is_dir():
    app.mount('/',StaticFiles(directory=WEB,html=True))
