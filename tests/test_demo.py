"""In-memory API regression checks. No recordings or network service required."""
import csv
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
from backend.analysis import Options, analyse
from backend.hybrid import reef_support

KEY = 'b'*32
URL = '/api/jobs/'+KEY
HEADERS = {'X-UBMS':'demo'}


def clip():
    buf = io.BytesIO()
    with av.open(buf, 'w', format='mp4') as video:
        stream = video.add_stream('libx264',rate=10)
        stream.width,stream.height,stream.pix_fmt = 320,180,'yuv420p'
        for i in range(4):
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
        report=json.loads(output['results.json'])
        self.assertEqual(len(report['tracks']),len(centres))
        with ZipFile(io.BytesIO(output['plume.zip'])) as masks:
            for frame in report['frames']:
                self.assertCountEqual([(h['x'],h['y']) for h in frame['hits']],centres)
                data=masks.read(frame['plume']['file'])
                mask=cv.imdecode(np.frombuffer(data,np.uint8),cv.IMREAD_GRAYSCALE)
                self.assertTrue(np.all(mask[[0,-1],:]==255))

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
                    notify(.3,1)
                    time.sleep(.01)
            finally:
                stopped.set()
        with patch('backend.main.analyse',fake):
            self.client.post(URL,content=clip())
            self.assertTrue(started.wait(2))
            self.client.post(URL+'/close')
            self.assertTrue(stopped.wait(1))
        self.assertEqual(self.client.get(URL).status_code,404)

    def test_limits_and_errors(self):
        for contents,headers,expected in [(b'',{},422),(b'a'*32,{'X-Options':'{"minimum":0}'},422),
                (b'a'*32,{'Sec-Fetch-Site':'cross-site'},403)]:
            self.assertEqual(self.client.post(URL,content=contents,headers=headers).status_code,expected)
        with patch('backend.main.MAX_BYTES',24):
            self.assertEqual(self.client.post(URL,content=b'a'*25).status_code,413)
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
        with patch.dict('os.environ',UBMS_DEVICE='cpu'):
            output=analyse(clip(),Options(),lambda *_:None)
        result=json.loads(output['results.json'])
        self.assertEqual(len(result['frames']),4)
        self.assertEqual(result['inference']['device'],'cpu')
        self.assertEqual(result['inference']['checkpoint'],'ubms-bubble-v4.pt')
        self.assertEqual(result['inference']['semantic']['checkpoint'],'ubms-unet-v51.pt')


if __name__=='__main__':
    unittest.main()
