"""Check the serving image in a private one-off GPU function before deployment."""
import modal

app = modal.App("ubms-release-check")
if modal.is_local():
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from cloud.modal_app import GPU, image
else:
    GPU, image = "L40S", None


@app.function(image=image, gpu=GPU, cpu=4, memory=12288, max_containers=1, timeout=150, retries=0)
def check():
    import io
    import json
    import av
    import cv2
    import numpy as np
    from backend.analysis import Options, analyse
    from backend.main import MAX_JOBS, PROCESS_SECONDS

    assert MAX_JOBS == 1 and PROCESS_SECONDS == 0
    for width, height, frames in ((1920, 1080, 13), (640, 480, 3), (1280, 720, 8)):
        video = io.BytesIO()
        with av.open(video, 'w', format='mp4') as out:
            stream = out.add_stream('libx264', rate=30)
            stream.width, stream.height, stream.pix_fmt = width, height, 'yuv420p'
            for i in range(frames):
                im = np.full((height, width, 3), (180, 100, 30), np.uint8)
                cv2.circle(im, (width//2, height//2-i*4), 33, (241, 200, 128), 3)
                for packet in stream.encode(av.VideoFrame.from_ndarray(im, format='bgr24')):
                    out.mux(packet)
            for packet in stream.encode():
                out.mux(packet)
        files = analyse(video.getvalue(), Options(), lambda *_: None)
        assert set(files) == {'review.mp4', 'results.json', 'plume.zip'}
        result = json.loads(files['results.json'])
        info = result['inference']
        assert info['runtime'] == 'TensorRT' and info['batch_size'] == 8 and info['fp16_enabled']
        assert len(result['frames']) == frames and 'L40S' in info['device_name']
        assert set(info['execution']) == {'unet', 'bubble', 'person'}
        for name, counts in info['execution'].items():
            fallback = frames if width == 640 and name != 'unet' else 0
            assert counts == {'accelerated': frames - fallback, 'fallback': fallback}, counts
        print(width, height, info['execution'], flush=True)


@app.local_entrypoint()
def main():
    check.remote()
