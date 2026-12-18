import hashlib
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from workload import prompts, summary


class Workload(unittest.TestCase):
    def test_sample(self):
        with TemporaryDirectory() as folder:
            path = Path(folder) / "test.csv"
            path.write_text("instruction\nfirst\nsecond\nfirst\nthird\n")
            with self.assertRaises(ValueError):
                prompts(path, 3)
            with patch("workload.SHA", hashlib.sha256(path.read_bytes()).hexdigest()):
                sample = prompts(path, 3)
                self.assertEqual(sample, prompts(path, 3))
                self.assertEqual(len(set(sample)), 3)
                with self.assertRaises(ValueError):
                    prompts(path, 4)

    def test_failed_requests(self):
        report = summary(
            [("503", 1, 0), ("fast", 15, 4), ("quality", 10, 3), ("cached", 5, 0)], 2
        )
        self.assertEqual(report["successes"], 3)
        self.assertEqual(report["requests_per_second"], 1.5)
        self.assertEqual(report["tokens_per_second"], 3.5)
        self.assertEqual(report["latency_ms"], {"p50": 10, "p95": 15, "p99": 15})
        self.assertEqual(summary([("429", 1, 0)], 1)["latency_ms"], {})
