"""Optional TensorRT accelerator for the single-job GPU worker.

Build on the target GPU. Request handlers only load prebuilt plans.
The regular CPU and CUDA paths do not import ONNX or TensorRT.
"""
import copy
from functools import lru_cache
import hashlib
import io
import json
import time
import warnings

import torch


def _identity(batch_size):
    from .detectors import UNET_SHA, YOLO_SHA
    from .exclusions import COCO
    import tensorrt as trt
    return dict(version=1, gpu=torch.cuda.get_device_name(0), tensorrt=trt.__version__,
                torch=str(torch.__version__), batch=batch_size, models=[UNET_SHA, YOLO_SHA, COCO])


def _directory(batch_size):
    from .detectors import ROOT
    return ROOT / 'models' / 'plans' / f'b{batch_size}'


def _compile(model, shape, *, yolo=False):
    import tensorrt as trt

    module = copy.deepcopy(model).eval().float().cuda()
    if yolo:
        module.fuse(verbose=False)
        head = module.model[-1]
        head.export, head.format, head.dynamic = True, 'onnx', False
        # Rebuild anchors at the exact stride-aligned inference dimensions.
        head.shape = None
    sample = torch.zeros(shape, dtype=torch.float32, device='cuda:0')
    names = ['detections', 'prototypes'] if yolo else ['logits']
    buffer = io.BytesIO()
    with torch.no_grad(), warnings.catch_warnings():
        warnings.simplefilter('ignore', torch.jit.TracerWarning)
        module(sample)
        torch.onnx.export(module, sample, buffer, input_names=['images'], output_names=names,
                          opset_version=17, dynamo=False, do_constant_folding=True)
    logger = trt.Logger(trt.Logger.ERROR)
    builder = trt.Builder(logger)
    network = builder.create_network(0)
    parser = trt.OnnxParser(network, logger)
    if not parser.parse(buffer.getvalue()):
        raise RuntimeError('\n'.join(str(parser.get_error(i)) for i in range(parser.num_errors)))
    config = builder.create_builder_config()
    config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 2 << 30)
    config.set_flag(trt.BuilderFlag.FP16)
    config.builder_optimization_level = 2
    plan = builder.build_serialized_network(network, config)
    if plan is None:
        raise RuntimeError('TensorRT failed to build the inference plan.')
    return _Plan(logger, plan, shape, names)


class _Plan:
    """Static batch, float32 I/O, FP16 tactics. Only pad an incomplete final batch."""
    def __init__(self, logger, plan, shape, names):
        import tensorrt as trt
        self.logger = logger
        self.runtime = trt.Runtime(logger)
        self.engine = self.runtime.deserialize_cuda_engine(plan)
        self.context = self.engine.create_execution_context()
        self.shape = shape
        self.outputs = {key: tuple(self.engine.get_tensor_shape(key)) for key in names}
        self.frames = self.fallback_frames = 0
        if (tuple(self.engine.get_tensor_shape('images')) != shape or
                any(self.engine.get_tensor_dtype(key) != trt.float32 for key in ['images', *names]) or
                any(dims[0] != shape[0] or min(dims) < 1 for dims in self.outputs.values())):
            raise RuntimeError('Unexpected TensorRT binding layout.')

    def __call__(self, tensor):
        n = len(tensor)
        if not tensor.is_cuda or not 1 <= n <= self.shape[0] or tuple(tensor.shape[1:]) != self.shape[1:]:
            raise ValueError('TensorRT input outside the configured profile.')
        data = tensor.float().contiguous()
        if n < self.shape[0]:
            data = torch.cat((data, data[-1:].expand(self.shape[0] - n, -1, -1, -1)))
        outputs = {k: data.new_empty(size) for k, size in self.outputs.items()}
        for key, value in [('images', data), *outputs.items()]:
            if not self.context.set_tensor_address(key, value.data_ptr()):
                raise RuntimeError('Unable to bind TensorRT input or output.')
        if not self.context.execute_async_v3(torch.cuda.current_stream(data.device).cuda_stream):
            raise RuntimeError('TensorRT execution failed.')
        self.frames += n
        return tuple(value[:n] for value in outputs.values())


def _predictor(plan):
    from ultralytics.models.yolo.segment.predict import SegmentationPredictor

    class Accelerated(SegmentationPredictor):
        # Retain native letterboxing, NMS, retina masks and class selection.
        def inference(self, im, *args, **kwargs):
            if tuple(im.shape[1:]) != plan.shape[1:]:
                plan.fallback_frames += len(im)
                return super().inference(im, *args, **kwargs)
            return plan(im)

    return Accelerated


class Engines:
    """16:9 profile. Other aspect ratios keep native YOLO when padding differs."""
    def __init__(self, net, batch_size, *, prepared=None):
        from .unet import SIZE
        if batch_size not in (1, 2, 4, 8):
            raise ValueError('Use batch 1, 2, 4 or 8.')
        if prepared is None and (net.device == 'cpu' or net.person is None):
            raise ValueError('Build using a CUDA hybrid detector with diver filtering.')
        self.batch_size = batch_size
        self.plans, self.build_seconds = {}, {}
        for name, h, w in [('unet', SIZE, SIZE), ('bubble', 736, 1280), ('person', 512, 896)]:
            start = time.perf_counter()
            shape = (batch_size, 3, h, w)
            if prepared is None:
                module = {'unet': net.unet, 'bubble': net.instances.model.model, 'person': net.person.model}[name]
                plan = _compile(module, shape, yolo=name != 'unet')
            else:
                import tensorrt as trt
                names = ['logits'] if name == 'unet' else ['detections', 'prototypes']
                plan = _Plan(trt.Logger(trt.Logger.ERROR), prepared[name], shape, names)
            self.build_seconds[name] = round(time.perf_counter() - start, 3)
            self.plans[name] = plan
            setattr(self, name, plan if name == 'unet' else _predictor(plan))
            if prepared is None:
                print(f'TensorRT B{batch_size} {name} built in {self.build_seconds[name]}s', flush=True)

    def counts(self):
        return {k: dict(accelerated=p.frames, fallback=p.fallback_frames) for k, p in self.plans.items()}

    def save(self):
        folder = _directory(self.batch_size)
        folder.mkdir(parents=True, exist_ok=True)
        manifest = dict(identity=_identity(self.batch_size), digests={})
        for key, plan in self.plans.items():
            data = bytes(plan.engine.serialize())
            (folder / f'{key}.plan').write_bytes(data)
            manifest['digests'][key] = hashlib.sha256(data).hexdigest()
        (folder / 'manifest.json').write_text(json.dumps(manifest), encoding='utf-8')


@lru_cache(maxsize=1)
def load_prepared(batch_size):
    """Only read the trusted, immutable build directory. No runtime compilation."""
    folder = _directory(batch_size)
    manifest = json.loads((folder / 'manifest.json').read_bytes())
    if manifest['identity'] != _identity(batch_size):
        raise RuntimeError('TensorRT plans do not match the current model, GPU or runtime.')
    prepared = {}
    for key in ('unet', 'bubble', 'person'):
        payload = (folder / f'{key}.plan').read_bytes()
        if manifest['digests'][key] != hashlib.sha256(payload).hexdigest():
            raise RuntimeError('Corrupt TensorRT plan.')
        prepared[key] = payload
    return Engines(None, batch_size, prepared=prepared)


if __name__ == '__main__':
    import argparse
    from .detectors import load_detector
    parser = argparse.ArgumentParser()
    parser.add_argument('--batch-size', type=int, choices=[1, 2, 4, 8], required=True)
    batch = parser.parse_args().batch_size
    Engines(load_detector(True)[0], batch).save()
    load_prepared(batch)
