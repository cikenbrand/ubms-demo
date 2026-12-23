"""Check label accounting independently of CUDA or TensorRT."""
import unittest
from unittest.mock import patch
import math
from tempfile import TemporaryDirectory
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np

from cloud.benchmark_eval import Metrics, _rings, _synthetic_truth
from backend.accelerator import Engines, load_prepared


class BenchmarkTests(unittest.TestCase):
    def test_engine_cache_rejects_different_runtime_and_corrupt_plans(self):
        load_prepared.cache_clear()
        self.addCleanup(load_prepared.cache_clear)
        fake = SimpleNamespace(engine=SimpleNamespace(serialize=lambda: b'plan bytes'))
        engine = SimpleNamespace(batch_size=4, plans=dict(unet=fake, bubble=fake, person=fake))
        with TemporaryDirectory() as folder, patch('backend.accelerator._directory', return_value=Path(folder)), \
             patch('backend.accelerator._identity', return_value={'batch': 4}) as identity:
            Engines.save(engine)
            with patch('backend.accelerator.Engines') as constructor:
                load_prepared(4)
                load_prepared(4)
                constructor.assert_called_once_with(None, 4, prepared={k: b'plan bytes' for k in engine.plans})
            load_prepared.cache_clear()
            identity.return_value = {'batch': 8}
            with self.assertRaisesRegex(RuntimeError, 'do not match'):
                load_prepared(4)
            identity.return_value = {'batch': 4}
            (Path(folder)/'bubble.plan').write_bytes(b'invalid')
            with self.assertRaisesRegex(RuntimeError, 'Corrupt'):
                load_prepared(4)

    def test_match_once_and_count_false_positives_on_empty_frames(self):
        outline = [[3, 4], [12, 4], [12, 13], [3, 13]]
        candidate = dict(outline=outline, diameter=2*math.sqrt(100/math.pi), track=2)
        empty = np.zeros((24, 24), np.uint8)
        truth = cv2.rectangle(empty.copy(), (3, 4), (12, 13), 255, cv2.FILLED)
        scores = Metrics()
        reference = {0: _rings([outline])}
        scores.score(reference, truth, [candidate, candidate], empty)
        self.assertEqual(scores.summary()['union_dice'], 1)
        scores.score(reference, truth, [{**candidate, 'track': 7}], empty)
        scores.score({}, empty, [candidate], empty)
        scores.score(reference, truth, [], truth)
        s = scores.summary()
        self.assertEqual((s['tp'], s['fp'], s['fn']), (2, 2, 1))
        self.assertEqual((s['consecutive_matches'], s['track_changes']), (1, 1))
        self.assertEqual(s['union_iou'], .75)
        self.assertEqual(s['matched_iou'], 1.)
        self.assertEqual(s['diameter_mae_px'], 0.)

    def test_visibility_and_minimum_diameter(self):
        items = [(1, (105, 120), (14, 14)), (2, (105, 120), (14, 14)),
                 (3, (5, 15), (4, 4)), (4, (70, -40), (14, 14))]
        visible, union = _synthetic_truth(items, 18)
        self.assertEqual(list(visible), [2])
        self.assertEqual(union[15, 5], 255)
        self.assertGreater(cv2.countNonZero(union), visible[2][3])


if __name__ == '__main__':
    unittest.main()
