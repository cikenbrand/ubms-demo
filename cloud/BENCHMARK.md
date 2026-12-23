# UBMS V5.1 inference benchmark

The Modal demo uses TensorRT FP16 with batch 8. The local Docker demo defaults to single-frame PyTorch. The benchmark uses a separate ephemeral Modal app with one L40S, four CPU cores and 12 GiB of host RAM. It has no HTTP endpoint or storage volume. Running it consumes Modal credits and leaves the website unchanged.

## Reproduce

From the demo repository, use the environment that contains the authenticated Modal CLI.

```powershell
.\.venv\Scripts\python.exe -m modal run cloud/benchmark.py --batches 4,8 --repeats 3
```

The default test generates the clip inside the worker. Results go to `runtime/bench-synthetic.json`. The optional `--test-set` argument sends the fixed set of 21 labelled ROV frames to Modal as function arguments. Only use that flag with clearance for the recording. The local evaluation below keeps those files on the workstation and requires the regular UBMS model dependencies.

```powershell
python -m cloud.benchmark_data D:\UBMS\datasets\processed\bubble_v4
```

For a Markdown report, run `python -m cloud.benchmark_report runtime/bench-synthetic.json`. For runs with approved ROV samples, use `runtime/bench-rov.json` instead. Both commands write an adjacent Markdown file.

## Method

- Warm each configuration on eight frames. Time all three model forwards separately using 48 examples per repeat with CUDA synchronization. The U-Net forward uses a zero tensor. The YOLO forwards use preprocessed clip frames.
- Time the entire backend on the same 120-frame, 1920 × 1080 H.264 clip at 30 fps. The scene has 42 moving ellipse trajectories. Each run includes decoding, exclusion, model inference, postprocessing, tracking, measurement, review MP4 generation, plume compression and JSON serialization. The benchmark rotates the mode order between runs. Network transfer, container startup and engine builds are excluded.
- The first timed output supplies accuracy metrics. Synthetic ground truth uses visible filled ellipses after occlusion. Individual targets must have an equivalent diameter of at least 18 px. The combined mask score includes all visible sizes. Actual footage can differ substantially from this synthetic scene.
- Match predicted and reference instance masks one-to-one using IoU ≥ 0.50. Compute micro precision, recall and F1. Diameter error is the mean absolute difference in equivalent circular diameter for matched instances only. The union Dice score covers all retained outlines and plume pixels. Track changes count different IDs for the same synthetic bubble matched on adjacent frames.
- ROV labels are 24 reference polygons and their union on 21 test frames from one recording. Evaluate each frame separately before filtering short tracks. The ROV detector timer covers preprocessing, all networks, exclusion and mask separation on decoded images. Take the median of three warm runs. These labels do not support track accuracy or an independent evaluation of dense plumes.
- Each TensorRT plan is serialized and loaded from memory before testing. Reload time covers deserialization and execution context creation in a warm worker. A new container also needs to start, import packages, initialize CUDA and load model files.
- The benchmark checks actual TensorRT execution counts for all three networks. YOLO uses 736 × 1280 for bubbles and 512 × 896 for people. U-Net uses 960 × 960. Other aspect ratios use native PyTorch for any YOLO branch whose input shape differs. Only the last partial batch is padded and those extra outputs are discarded before tracking.

## Serving configuration

`cloud/modal_app.py` sets `UBMS_BATCH_SIZE=8` and `UBMS_TENSORRT=1`. The API accepts no runtime or engine path from uploaded requests. To test batching alone in a separate worker, disable TensorRT and set the batch size to 4 or 8.

Modal runs `python -m backend.accelerator --batch-size 8` on an L40S at image build time. The image includes the three plans under `models/plans/b8` and their integrity manifest. The build and service use the same pinned dependencies and weights. Requests never trigger compilation. Keep plans out of Git. See [cloud deployment](README.md) for preflight and browser checks.

Remove the two settings to return to PyTorch batch 1. The worker must run one analysis at a time because the cached execution contexts are shared.
