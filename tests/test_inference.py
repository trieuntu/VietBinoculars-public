import math
from collections import Counter
import unittest
from importlib.util import find_spec

from vietbinoculars.inference import paired_scores, score_ratio, calibration_scores


class Inference(unittest.TestCase):
    def test_batch_order(self):
        class Echo:
            def score(self, texts, limit):
                return [(len(t), t) for t in texts]

        rows = [(i, str(i), "a" + str(i)) for i in range(3)]
        results = list(paired_scores(Echo(), rows, 2))
        self.assertEqual([(key, h[1], a[1]) for _, key, h, a in results], rows)

    def test_calibration_schedule(self):
        sizes = Counter()

        class Recorder:
            def score(self, texts, limit):
                sizes[limit, len(texts) // 2] += 1
                return [(limit, None)] * len(texts)

        rows = ((i, "a", "b") for i in range(41345))
        results = list(calibration_scores(Recorder(), rows))
        self.assertEqual(
            [(i, key) for i, key, _, _ in results], [(i, i) for i in range(41345)]
        )
        self.assertEqual(sum(2 * (h[0] == 512) for _, _, h, _ in results), 31722)
        self.assertEqual(
            [results[i][2][0] for i in (9488, 9489, 11082, 11083, 17455)],
            [512, 768, 768, 512, 768],
        )
        self.assertEqual(sizes[768, 12], 132)
        self.assertEqual(sizes[768, 9], 1)
        self.assertGreater(sizes[512, 20], 0)

    @unittest.skipUnless(find_spec("torch"), "Optional PyTorch dependency")
    def test_ratio(self):
        import torch

        ids = torch.tensor([[1, 2, 0], [1, 0, 0]])
        p = torch.tensor([[[0.1, 0.5, 0.4], [0.2, 0.6, 0.2], [0.2, 0.6, 0.2]]] * 2)
        q = torch.tensor([[[0.1, 0.2, 0.7], [0.4, 0.3, 0.3], [0.1, 0.2, 0.7]]] * 2)
        values = score_ratio(p.log(), q.log(), ids, ids.ne(0).long(), 0)
        entropy = (
            -sum(
                float(x) * math.log(float(y))
                for x, y in zip(p[0, :2].flatten(), q[0, :2].flatten())
            )
            / 2
        )
        self.assertAlmostEqual(values[0].item(), -math.log(0.7) / entropy, places=6)
        self.assertTrue(math.isnan(values[1].item()))
