"""Private GPU origin with L40S plans built before the new image goes live."""
from pathlib import Path
import modal

root = Path(__file__).resolve().parents[1]
app = modal.App("ubms-demo")
BATCH_SIZE = 8
GPU = "L40S"
image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("libgl1", "libglib2.0-0", "libgomp1", "libsm6", "libxext6", "libxrender1")
    .pip_install("torch==2.8.0", "torchvision==0.23.0",
                 index_url="https://download.pytorch.org/whl/cu128")
    .pip_install_from_requirements(str(root / "requirements.txt"))
    .pip_install("onnx==1.18.0", "tensorrt-cu12==10.9.0.34",
                 extra_index_url="https://pypi.nvidia.com")
    .env({"UBMS_MAX_JOBS": "1", "UBMS_PROCESS_SECONDS": "120", "UBMS_REVIEW_ONLY": "1",
          "UBMS_HOSTS": "*.modal.run", "YOLO_CONFIG_DIR": "/tmp/ubms-yolo",
          "YOLO_OFFLINE": "true", "YOLO_AUTOINSTALL": "false"})
)
# Isolate the build inputs so changes to the API and video pipeline reuse the cached plans.
for module in ("__init__", "accelerator", "detectors", "unet", "exclusions", "hybrid", "separation"):
    image = image.add_local_file(root / "backend" / f"{module}.py", f"/root/backend/{module}.py", copy=True)
for name in ("ubms-bubble-v4.pt", "ubms-unet-v51.pt", "yolo11n-seg.pt"):
    image = image.add_local_file(root / "models" / name, "/root/models/" + name, copy=True)
image = image.run_commands(
    f"cd /root && python -m backend.accelerator --batch-size {BATCH_SIZE}", gpu=GPU
)
# Override the build image deadline for serving. Keep the cached GPU plans.
image = image.env({"UBMS_BATCH_SIZE": str(BATCH_SIZE), "UBMS_TENSORRT": "1", "UBMS_PROCESS_SECONDS": "0"})
for module in ("analysis", "tracker", "main"):
    image = image.add_local_file(root / "backend" / f"{module}.py", f"/root/backend/{module}.py")


@app.function(image=image, gpu=GPU, cpu=4, memory=12288, min_containers=0,
              max_containers=1, scaledown_window=15, timeout=150)
@modal.concurrent(max_inputs=8)
@modal.asgi_app(requires_proxy_auth=True)
def api():
    from backend.main import app as backend
    return backend
