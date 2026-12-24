"""In-memory API regression checks. No recordings or network service required."""
import asyncio
import csv
from contextlib import ExitStack
import io
import json
from fractions import Fraction
import threading
import time
import unittest
from unittest.mock import patch
from zipfile import ZipFile

import av
import cv2 as cv
import numpy as np
from fastapi.testclient import TestClient

from backend import main
from backend.analysis import Options, analyse, add_stream, frames, inspect_video
from backend.detectors import mask_hit
from backend.hybrid import Hybrid, Plumes, reef_support

KEY = 'b'*32
URL = '/api/jobs/'+KEY
HEADERS = {'X-UBMS':'demo'}


def clip(count=4):
    buf = io.BytesIO()
    with av.open(buf, 'w', format='mp4') as video:
        stream = video.add_stream('libx264',rate=10)
        stream.width,stream.height,stream.pix_fmt = 320,180,'yuv420p'
        for i in range(count):
            frame = np.full((180,320,3),(154,76,36),np.uint8)
            cv.circle(frame,(100+i,100-i),12,(240,250,255),-1)
            avframe = av.VideoFrame.from_ndarray(frame,format='bgr24')
            avframe.pts,avframe.time_base = i,Fraction(1,10)
            for packet in stream.encode(avframe):
                video.mux(packet)
        for packet in stream.encode():
            video.mux(packet)
    return buf.getvalue()


class SessionTests(unittest.TestCase):
    def setUp(self):
        self.client=TestClient(main.app,headers=HEADERS)
        self.client.__enter__()

    def tearDown(self):
        self.client.__exit__(None,None,None)

    def test_cloud_processing_deadline(self):
        job = main.Job(source=b'video')
        def delayed(source, options, notify):
            notify('analysing',1,10)
            self.fail('The deadline should stop inference at the next frame')
        with patch.object(main,'PROCESS_SECONDS',120), patch.object(main,'analyse',delayed), \
                patch.object(main.time,'monotonic',side_effect=[0,0,121]):
            main.process(job,Options())
        self.assertEqual(job.status,'failed')
        self.assertIn('time limit',job.error)
        self.assertEqual(job.source,b'')
        self.assertEqual(job.files,{})

    def test_progress_stream_and_polling(self):
        def fake(source,options,notify):
            notify('analysing',2,4)
            time.sleep(.25)
            notify('rendering',1,4)
            time.sleep(.25)
            return {}
        with patch('backend.main.analyse',fake):
            self.assertEqual(self.client.post(URL,content=clip()).status_code,202)
            result=self.client.get(URL,headers={'Accept':'application/x-ndjson'})
        self.assertEqual(result.headers['content-type'],'application/x-ndjson')
        states=[json.loads(line) for line in result.text.splitlines()]
        self.assertIn(('analysing',.5),[(s['status'],s['phase_progress']) for s in states])
        self.assertIn(('rendering',.25),[(s['status'],s['phase_progress']) for s in states])
        self.assertEqual(states[-1]['status'],'complete')
        self.assertEqual(self.client.get(URL).json(),states[-1])
        self.assertEqual(states[-1]['progress'],1)
        self.assertEqual(states[-1]['phase_progress'],1)
        self.client.post(URL+'/close')
        self.assertEqual(self.client.get(URL,headers={'Accept':'application/x-ndjson'}).status_code,404)

    def wait(self):
        for _ in range(400):
            state=self.client.get(URL).json()
            if state['status'] in ('complete','failed'):
                return state
            time.sleep(.02)
        self.fail('Job did not finish')

    def test_session_and_exports(self):
        class MovingBubble:
            index=0
            person=None
            instances=type('Detector',(),{'model':type('Model',(),{'predictor':None})()})()
            def detect_layers(self,bgr,*args,**kw):
                x=100+self.index
                self.index+=1
                mask=np.zeros(bgr.shape[:2],np.uint8)
                cv.rectangle(mask,(x,90),(x+19,109),255,-1)
                # Keep both the top patch and the centre patch in the plume mask.
                cv.rectangle(mask,(17,3),(26,12),255,-1)
                cv.rectangle(mask,(70,50),(79,59),255,-1)
                return [dict(x=x+9.5,y=99.5,outline=[[x,90],[x+19,90],[x+19,109],[x,109]],
                             score=.84,diameter=22.568,area=400,origin='component')],mask

        with patch('backend.analysis.load_detector',return_value=(MovingBubble(),{})):
            response=self.client.post(URL,content=clip(),headers={'X-Options':'{"px_per_mm":4}'})
            self.assertEqual(response.status_code,202)
            self.assertEqual(self.wait()['status'],'complete')
        self.assertEqual(main.app.state.jobs[KEY].source,b'')
        self.assertEqual(self.client.get('/api/jobs').status_code,404)
        self.assertEqual(self.client.get('/api/jobs/'+'c'*32+'/results.json').status_code,404)
        self.assertEqual(self.client.get(URL+'/source').status_code,404)
        self.assertEqual(self.client.post(URL,content=clip()).status_code,409)
        def get(name):
            result=self.client.get(URL+'/'+name)
            self.assertIn('no-store',result.headers['Cache-Control'])
            return result.content
        report=json.loads(get('results.json'))
        bundle=self.client.get(URL,headers={'Accept':main.REVIEW_STREAM})
        self.assertEqual(bundle.headers['content-type'],main.REVIEW_STREAM)
        header,tail=bundle.content.split(b'\n',1)
        files=[get(name) for name in main.REVIEW_FILES]
        self.assertEqual(json.loads(header)['sizes'],list(map(len,files)))
        self.assertEqual(tail,b''.join(files))
        self.assertIs(report['options']['exclude_hud'],False)
        for key in ('exclude_divers','exclude_reef'):
            self.assertIs(report['options'][key],True)
        self.assertEqual(len(report['tracks']),1)
        self.assertEqual(report['tracks'][0]['count'],4)
        self.assertTrue(all(r['plume']['pixels']==200 for r in report['frames']))
        measurements=list(csv.DictReader(get('measurements.csv').decode().splitlines()))
        self.assertEqual(len(measurements),4)
        self.assertEqual(float(measurements[0]['area_mm2']),25.)
        self.assertAlmostEqual(float(measurements[0]['diameter_mm']),5.642)
        self.assertEqual(len(list(csv.DictReader(get('tracks.csv').decode().splitlines()))),1)
        with ZipFile(io.BytesIO(get('plume.zip'))) as z:
            self.assertEqual(get('plume.csv'),z.read('plume.csv'))
        for name in ('review.mp4','annotated.mp4'):
            with av.open(io.BytesIO(get(name))) as video:
                self.assertEqual(len(list(video.decode(video=0))),4)
        for _ in range(2):
            self.assertEqual(self.client.post(URL+'/close').status_code,204)
            self.assertEqual(self.client.get(URL+'/review.mp4').status_code,404)
        self.assertFalse(main.app.state.jobs)

    def test_full_frame_tracks_and_masks(self):
        centres=[(20,21),(160,11),(295,27),(20,168),(160,154),(295,158)]
        class EdgeBubbles:
            person=None
            instances=type('Detector',(),{'model':type('Model',(),{'predictor':None})()})()
            def detect_layers(self,bgr,*args,exclude_reef):
                mask=np.zeros(bgr.shape[:2],np.uint8)
                mask[[0,-1],:]=255
                hits=[dict(x=x,y=y,outline=[[x-9,y-9],[x+9,y-9],[x+9,y+9],[x-9,y+9]],
                           score=.93,diameter=21.44,area=361,origin='yolo') for x,y in centres]
                return hits,mask

        with patch('backend.analysis.load_detector',return_value=(EdgeBubbles(),{})):
            output=analyse(clip(),Options(),lambda *_:None)
        with patch.dict('os.environ',UBMS_REVIEW_ONLY='1'), \
             patch('backend.analysis.load_detector',return_value=(EdgeBubbles(),{})), \
             patch('backend.analysis.add_stream',wraps=add_stream) as encoder, \
             patch('backend.analysis.annotate',side_effect=AssertionError('Unused cloud export')):
            cloud=analyse(clip(),Options(),lambda *_:None)
        self.assertEqual(encoder.call_count,1)
        self.assertEqual(set(cloud),{'review.mp4','results.json','plume.zip'})
        self.assertEqual(cloud['review.mp4'],output['review.mp4'])
        report=json.loads(output['results.json'])
        cloud_report=json.loads(cloud['results.json'])
        for field in ('frames','tracks','options','review_fps'):
            self.assertEqual(cloud_report[field],report[field])
        self.assertEqual(len(report['tracks']),len(centres))
        with ZipFile(io.BytesIO(output['plume.zip'])) as masks:
            for frame in report['frames']:
                self.assertCountEqual([(h['x'],h['y']) for h in frame['hits']],centres)
                data=masks.read(frame['plume']['file'])
                offset=frame['plume']['offset']
                self.assertEqual(data,cloud['plume.zip'][offset:offset+len(data)])
                mask=cv.imdecode(np.frombuffer(data,np.uint8),cv.IMREAD_GRAYSCALE)
                self.assertTrue(np.all(mask[[0,-1],:]==255))

    def test_batched_order_tail_progress_and_limits(self):
        sizes = []
        class BatchNet:
            person = None
            instances = type('Detector', (), {'model': type('Model', (), {'predictor': None})()})()
            def detect_batch(self, images, *args, **kwargs):
                sizes.append(len(images))
                return [([], np.uint8(im[:, :, 0] > 200) * 255) for im in images]
            def detect_layers(self, im, *args, **kwargs):
                return [], np.uint8(im[:, :, 0] > 200) * 255

        source = clip()
        updates = []
        with patch('backend.analysis.load_detector', return_value=(BatchNet(), {})):
            expected = analyse(source, Options(), lambda *_: None)
            got = analyse(source, Options(), lambda *event: updates.append(event), batch_size=3)
            self.assertEqual(sizes, [3, 1])
            self.assertEqual(updates, [(p, i, 4) for p in ('analysing', 'rendering') for i in range(4)])
            self.assertEqual(json.loads(got['results.json'])['frames'], json.loads(expected['results.json'])['frames'])
            self.assertEqual(got['review.mp4'], expected['review.mp4'])
            for size in [0, 9, True, 1.5]:
                with self.assertRaises(ValueError):
                    analyse(source, Options(), lambda *_: None, batch_size=size)
            with patch.object(BatchNet, 'detect_batch', return_value=[]), self.assertRaises(ValueError):
                analyse(source, Options(), lambda *_: None, batch_size=4)

    def test_engine_counters_exclude_previous_sessions(self):
        class Plans:
            batch_size = 8
            total = 17
            def counts(self):
                return dict(unet=dict(accelerated=self.total, fallback=0),
                            bubble=dict(accelerated=8, fallback=self.total-8))
        class Net:
            device = 'cuda:0'
            person = None
            instances = type('Detector', (), {'model': type('Model', (), {'predictor': None})()})()
            def detect_batch(self, images, *args, engines, **kwargs):
                engines.total += len(images)
                return [([], np.zeros(im.shape[:2], np.uint8)) for im in images]

        with patch.dict('os.environ', UBMS_REVIEW_ONLY='1', UBMS_BATCH_SIZE='8', UBMS_TENSORRT='1'), \
             patch('backend.accelerator.load_prepared', return_value=Plans()), \
             patch('backend.analysis.load_detector', return_value=(Net(), {})):
            for _ in range(2):
                output = analyse(clip(), Options(), lambda *_: None)
                info = json.loads(output['results.json'])['inference']
                self.assertEqual(info['runtime'], 'TensorRT')
                self.assertTrue(info['fp16_enabled'])
                self.assertEqual(info['batch_size'], 8)
                self.assertEqual(info['execution']['unet'], dict(accelerated=4, fallback=0))
                self.assertEqual(info['execution']['bubble'], dict(accelerated=0, fallback=4))

    def test_real_cpu_batch(self):
        with patch.dict('os.environ', UBMS_DEVICE='cpu', UBMS_REVIEW_ONLY='1', UBMS_BATCH_SIZE='3'):
            output = analyse(clip(), Options(), lambda *_: None)
        result = json.loads(output['results.json'])
        self.assertEqual(result['inference']['batch_size'], 3)
        self.assertEqual(result['inference']['runtime'], 'PyTorch')
        self.assertEqual(len(result['frames']), 4)
        self.assertEqual([row['time'] for row in result['frames']], [0, .1, .2, .3])
        self.assertEqual(len(ZipFile(io.BytesIO(output['plume.zip'])).namelist()), 4)

    def test_packed_plume_matches_png_staging(self):
        # Both dimensions are odd so the last byte includes padding bits.
        source=np.random.default_rng(47).integers(0,2,size=(145,273),dtype=np.uint8)*255
        expected=source.copy()
        expected[2:11,3:18]=0
        for packed in (False,True):
            buf=io.BytesIO()
            row={'hits':[{'outline':[[3,2],[17,2],[17,10],[3,10]]}]}
            with ExitStack() as stack:
                plumes=Plumes(stack,buf,packed=packed)
                plumes.spool(source)
                plumes.render(0,row)
            with ZipFile(buf) as archive:
                data=archive.read(row['plume']['file'])
            out=cv.imdecode(np.frombuffer(data,np.uint8),cv.IMREAD_GRAYSCALE)
            np.testing.assert_array_equal(out,expected)
            self.assertEqual(row['plume']['pixels'],cv.countNonZero(expected))

    def test_cropped_instances_preserve_global_geometry_and_guard(self):
        shape=(145,273)
        mask=np.zeros(shape,np.uint8)
        cv.ellipse(mask,(152,101),(17,12),32,0,360,1,-1)
        cv.circle(mask,(152,101),3,0,-1)
        mask[-5:,-12:]=1
        guard=np.zeros(shape,np.uint8)
        guard[:50,240:]=1
        expected=mask_hit(mask,.9,18)
        expected['origin']='yolo'
        detector=type('Detector',(),{'instances':lambda *_:[(mask,.9),(guard,.95),(np.zeros_like(mask),.8)]})()
        hybrid=Hybrid(detector,None,object(),'cpu')
        with patch('backend.hybrid.diver_guard',return_value=guard), \
             patch('backend.hybrid.predict_pixels',return_value=np.zeros(shape,np.float32)), \
             patch('backend.hybrid.separate_bubbles',return_value=[]) as separate:
            hits,_=hybrid.detect_layers(np.zeros((*shape,3),np.uint8),18,.5,.5)
        self.assertEqual(hits,[expected])
        np.testing.assert_array_equal(separate.call_args.args[2],mask|guard)

    def test_disconnected_client(self):
        old=main.Job(source=b'source',files={'result':b'processed'},seen=time.monotonic()-main.TTL-1)
        live=main.Job()
        jobs={KEY:old,'other':live}
        main.expire(jobs)
        self.assertTrue(old.cancel.is_set())
        self.assertFalse(old.source or old.files)
        self.assertEqual(jobs,{'other':live})

    def test_cancel_during_inference(self):
        started,stopped=threading.Event(),threading.Event()
        def fake(source,options,notify):
            started.set()
            try:
                for _ in range(200):
                    notify('analysing',1,3)
                    time.sleep(.01)
            finally:
                stopped.set()
        with patch('backend.main.analyse',fake):
            self.client.post(URL,content=clip())
            self.assertTrue(started.wait(2))
            self.client.post(URL+'/close')
            self.assertTrue(stopped.wait(1))
        self.assertEqual(self.client.get(URL).status_code,404)

    def test_review_renews_without_restarting_analysis(self):
        async def run():
            job=main.Job(status='analysing',frames=1200)
            with patch.object(main,'time') as clock:
                clock.monotonic.side_effect=[1,62]
                lines=[json.loads(line) async for line in main.updates(job,include_review=True)]
            self.assertTrue(lines[0]['resume'])
            self.assertEqual(job.seen,62)
            self.assertFalse(job.cancel.is_set())
            job.files={name:b'data' for name in main.REVIEW_FILES}
            job.status='complete'
            parts=[part async for part in main.updates(job,include_review=True)]
            self.assertEqual(json.loads(parts[0])['frames'],1200)
            self.assertEqual(b''.join(parts[1:]),b'data'*3)
        asyncio.run(run())

    def test_long_video(self):
        data=clip(901)
        meta=inspect_video(data)
        self.assertGreater(meta['duration'],30)
        self.assertEqual(meta['frame_count'],901)
        self.assertEqual(sum(1 for _ in frames(data)),901)

    def test_multipart_video(self):
        part=b'a'*(16*1024**2)
        total=4*len(part)+1
        def send(offset,body):
            return self.client.post(URL,content=body,headers={
                'X-Upload-Offset':str(offset),'X-Upload-Total':str(total)})
        with patch('backend.main.analyse',return_value={}) as process:
            self.assertEqual(send(1,b'b').status_code,404)
            for n in range(4):
                self.assertEqual(send(n*len(part),part).json(),{'accepted':False,'received':(n+1)*len(part)})
                self.assertEqual(send(1,b'x').status_code,409)
                self.assertEqual(self.client.get(URL).json()['status'],'receiving')
                process.assert_not_called()
            self.assertEqual(send(total-1,b'b').json(),{'accepted':True,'received':total})
            self.assertEqual(self.wait()['status'],'complete')
            process.assert_called_once()
            data=process.call_args.args[0]
            self.assertEqual((len(data),data[-2:]),(total,b'ab'))
            self.assertEqual(send(total-1,b'b').status_code,409)

    def test_incomplete_upload(self):
        headers={'X-Upload-Offset':'0','X-Upload-Total':'17'}
        self.assertEqual(self.client.post(URL,content=b'a'*18,headers=headers).status_code,422)
        self.assertFalse(main.app.state.jobs)
        self.assertEqual(self.client.post(URL,content=b'a'*16,headers=headers).status_code,202)
        job=main.app.state.jobs[KEY]
        self.client.post(URL+'/close')
        self.assertTrue(job.upload.closed)
        headers['X-Upload-Offset']='16'
        self.assertEqual(self.client.post(URL,content=b'b',headers=headers).status_code,404)

    def test_limits_and_errors(self):
        for contents,headers,expected in [(b'',{},422),(b'a'*32,{'X-Options':'{"minimum":0}'},422),
                (b'a'*32,{'Sec-Fetch-Site':'cross-site'},403)]:
            self.assertEqual(self.client.post(URL,content=contents,headers=headers).status_code,expected)
        self.assertFalse(main.app.state.jobs)
        self.assertEqual(self.client.post(URL,content=b'0'*2048).status_code,202)
        self.assertEqual(self.wait()['status'],'failed')
        self.assertFalse(main.app.state.jobs[KEY].source)
        self.client.post(URL+'/close')

    def test_reef_filter_scene_support(self):
        water=np.full((180,320,3),(145,162,40),np.uint8)
        cv.circle(water,(160,90),14,(207,218,165),-1)
        self.assertEqual(reef_support(water)[90,160],1)
        reef=np.full_like(water,(175,100,30))
        reef[::2,:,1]=60
        cv.circle(reef,(160,90),5,(255,240,210),-1)
        support=reef_support(reef)
        self.assertEqual(support[90,160],1)
        self.assertEqual(support[50,50],0)

    def test_real_cpu_models(self):
        # The fixture exercises inference. Artificial circles are not reference labels.
        updates=[]
        with patch.dict('os.environ',UBMS_DEVICE='cpu'):
            output=analyse(clip(),Options(),lambda *event:updates.append(event))
        self.assertEqual(updates,[(phase,i,4) for phase in ('analysing','rendering') for i in range(4)])
        result=json.loads(output['results.json'])
        self.assertEqual(len(result['frames']),4)
        self.assertEqual(result['inference']['device'],'cpu')
        self.assertEqual(result['inference']['checkpoint'],'ubms-bubble-v4.pt')
        self.assertEqual(result['inference']['semantic']['checkpoint'],'ubms-unet-v51.pt')


if __name__=='__main__':
    unittest.main()
