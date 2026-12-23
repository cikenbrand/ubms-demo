"""Private, ephemeral L40S benchmark. No public endpoint, credentials or persistent volumes."""
from pathlib import Path
import json
import modal

root = Path(__file__).resolve().parents[1]
app = modal.App("ubms-v51-benchmark")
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
for path in sorted((root / "backend").glob("*.py")):
    image = image.add_local_file(path, "/root/backend/" + path.name)
for name in ("ubms-bubble-v4.pt", "ubms-unet-v51.pt", "yolo11n-seg.pt"):
    image = image.add_local_file(root / "models" / name, "/root/models/" + name)
image = image.add_local_file(root / "cloud/benchmark_eval.py", "/root/benchmark_eval.py")


@app.function(image=image, gpu="L40S", cpu=4, memory=12288, max_containers=1,
              timeout=900, retries=0)
def run(samples, trt_batches, repeats):
    from benchmark_eval import benchmark
    return benchmark(samples, trt_batches, repeats)


@app.local_entrypoint()
def main(test_set: str = "", repeats: int = 3, batches: str = "4,8"):
    trt_batches = tuple(dict.fromkeys(int(i) for i in batches.split(",")))
    if not set(trt_batches) <= {4, 8} or not 1 <= repeats <= 5:
        raise ValueError("Use batch 4 or 8 and 1-5 timing repeats.")
    samples = []
    if test_set:
        import sys
        sys.path.insert(0, str(root))
        from cloud.benchmark_data import read_test
        samples = read_test(test_set)
    summary = run.remote(samples, trt_batches, repeats)
    output = root / "runtime" / ("bench-rov.json" if samples else "bench-synthetic.json")
    output.parent.mkdir(exist_ok=True)
    output.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(output)
