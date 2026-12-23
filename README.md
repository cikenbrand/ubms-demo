# UBMS · Underwater Bubble Measurement System

Upload a short underwater video, run V5.1 Hybrid and inspect bubble tracks, projected diameters and plume coverage. The web interface and inference service run together. There is no recording library or sample footage. Bring your own clip.

## Run with Docker Compose

Use Docker with Linux containers and Docker Compose v2. The first build downloads the dependencies. CPU inference is the default and can take longer than the recording. Start with a short MP4.

```sh
git clone https://github.com/cikenbrand/ubms-demo.git
cd ubms-demo
docker compose up --build
```

Open [http://127.0.0.1:8080](http://127.0.0.1:8080). To change the host port, copy `.env.example` to `.env` and edit `UBMS_PORT`. Stop the app with `docker compose down` from the project folder.

For a machine with a compatible NVIDIA driver and GPU support enabled in Docker, use the CUDA override.

```sh
docker compose -f compose.yaml -f compose.gpu.yaml up --build
```

GPU mode uses the CUDA 12.8 PyTorch packages. The app falls back to CPU when CUDA is unavailable.

## Analyse a clip

1. Select a file or drop it on the page. Use MP4, MOV, MKV, AVI or WebM. The limits are 50 MiB, 30 seconds, 900 frames, 120 fps, 4,194,304 pixels per frame and 4,096 pixels per side. H.264 MP4 is the easiest to preview. Some containers only play after analysis.
2. Set a minimum equivalent diameter in source pixels. If a scale is available, enter pixels per millimetre or pause a preview and mark a known length with the ruler. Use a reference at the bubble depth. Leave calibration empty for pixel units.
3. The demo analyses the full frame, including the edges and corners. It filters divers and nearby equipment and checks for reef textures. The reef filter applies a stricter highlight test when dark, textured regions with a blue cast cover at least 8% of the central image area. This can hide dim bubbles. Visible telemetry may produce false detections.
4. Choose **Start**. Keep this tab open. The player shows bubble contours, track IDs, equivalent diameters and the plume automatically. Select a track to jump to its first observation. Where labels would overlap, click a contour to read its diameter.
5. Choose **Stop** to cancel analysis and keep the current input. Use **×** beside the filename to clear the clip and results, then choose another video.

## Session lifetime

The selected file stays in the tab until analysis starts. The client sends video bytes and settings to the local API without the original filename. Each run uses a new random identifier. The worker operates in memory, including video decoding, mask storage and exports. There is no media directory, database, browser storage or job listing. API responses use `Cache-Control: private, no-store`.

The browser fetches only the preview, plume masks and analysis data, then releases the server job. The player uses in-memory copies in the tab. Clearing, closing or refreshing the tab discards the review. Reopening requires another upload.

On cancellation or page exit, the browser requests immediate cancellation. The worker checks for cancellation between frames. If the browser exits without signalling, the service expires idle jobs after 90 seconds, checked every three seconds. Restarting the process loses all jobs. Use one worker, as jobs and model instances live in that process. The service accepts up to three live jobs and runs one inference at a time.

## Method and interpretation

V5.1 Hybrid uses YOLO11n-seg instance masks and a binary U-Net. Connected components and conservative watershed separation recover eligible individuals. The remaining positive pixels form the plume. The tracker uses predicted centre position, size and linear assignment. The default acceptance criteria are an 18 px minimum diameter, 0.50 thresholds and two track observations.

- **Tracks** are estimated paths. Occlusion, merging and splitting can change IDs.
- **Detections** count retained individual observations across frames. A bubble in ten frames contributes ten measurements.
- **Equivalent diameter** is `2 × sqrt(A / π)` for projected mask area A. The mean, median and histogram include all retained observations. A single scale cannot account for changing distance to the camera.
- **Plume coverage** is the remaining foreground area divided by frame area. Overlapping or unresolved bubbles do not receive an individual diameter. Plume area is not an estimate of gas volume.

### Included weights

| File | Use |
|---|---|
| `models/ubms-bubble-v4.pt` | Original V5 instance detector, 1280 px input |
| `models/ubms-unet-v51.pt` | Refined V5.1 semantic model, 960 px input |
| `models/yolo11n-seg.pt` | COCO person and gear exclusion |

The weight filenames reflect their training versions. The loader checks SHA-256 digests before use. The app needs no training directory, API key, external inference service or workstation installation.

## Development

Use Python 3.11 and Node.js 22. Activate a clean virtual environment, then run these commands from the repository root.

```sh
python -m pip install --index-url https://download.pytorch.org/whl/cpu torch==2.8.0 torchvision==0.23.0
python -m pip install -r requirements.txt
npm --prefix frontend ci
npm --prefix frontend run build
python -m uvicorn backend.main:app --host 127.0.0.1 --port 8080 --workers 1 --no-access-log
```

For native NVIDIA acceleration replace `cpu` in the wheel URL with `cu128`. Stop the foreground server with Ctrl+C. Use `npm --prefix frontend run dev` to rebuild frontend assets on source changes.

### Checks

```sh
python -m pip install httpx==0.28.1
python -m unittest discover -s tests -v
```

The checks generate a short fixture in memory. They cover expiry, cancellation, validation, calibration, exports, mask separation and a CPU inference pass with the real checkpoints.

## Scope

This build serves a local demo, bound to loopback by Compose. It has no public login or cloud configuration. For remote hosting, protect both the web app and the API, disable media caching and keep each job on the same worker.

[Third-party software and model notes](THIRD_PARTY.md)
