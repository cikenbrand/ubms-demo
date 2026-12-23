"""Local-only input selection. Never include these files in the Modal image."""
import csv
import hashlib
import json
from pathlib import Path


def read_test(directory):
    root = Path(directory)
    dataset = json.loads((root / 'instance/test.coco.json').read_bytes())
    with (root / 'semantic/manifest.csv').open(encoding='utf-8-sig', newline='') as f:
        manifest = list(csv.DictReader(f))
    test = {row['image']: row for row in manifest if row['split'] == 'test'}
    seen = {row['image_sha256'] for row in manifest if row['split'] != 'test'}
    if len(test) != 21 or len(dataset['images']) != 21 or len(dataset['annotations']) != 24:
        raise ValueError('Expected the original 21-frame UBMS V4 test split.')
    samples = []
    for im in dataset['images']:
        name = Path(im['file_name']).name
        row = test.pop(name)
        if (row['source'] != 'launch' or im['recording'] != 'launch' or
                row['image_sha256'] in seen or not name.endswith('.png')):
            raise ValueError('Unexpected recording or duplicate test image.')
        seen.add(row['image_sha256'])
        parts = []
        for kind, digest in [('images', 'image_sha256'), ('masks', 'mask_sha256')]:
            data = (root / 'semantic' / kind / 'test' / name).read_bytes()
            if hashlib.sha256(data).hexdigest() != row[digest]:
                raise ValueError('Test file digest mismatch.')
            parts.append(data)
        shapes = [ann['segmentation'] for ann in dataset['annotations'] if ann['image_id'] == im['id']]
        samples.append((*parts, shapes))
    if sum(len(s[2]) for s in samples) != 24:
        raise ValueError('Incorrect annotation mapping.')
    return samples


if __name__ == '__main__':
    import argparse
    from .benchmark_eval import decode_test, score_test, load_detector, Options

    parser = argparse.ArgumentParser(description='Run the held-out ROV split on this computer only.')
    parser.add_argument('directory', type=Path)
    args = parser.parse_args()
    data = decode_test(read_test(args.directory))
    detector, info = load_detector(True)
    scores = {f'pt{b}': score_test(detector, data, Options(), b, None) for b in (1, 4, 8)}
    output = Path(__file__).resolve().parents[1] / 'runtime/bench-local.json'
    output.parent.mkdir(exist_ok=True)
    output.write_text(json.dumps(dict(device=info['device_name'], scores=scores), indent=2), encoding='utf-8')
    print(output)
