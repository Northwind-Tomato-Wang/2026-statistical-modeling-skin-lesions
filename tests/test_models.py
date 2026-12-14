"""无需数据集，检查模型权重、分数融合、患者隔离和提交入口。"""

import subprocess
import sys
import unittest
from pathlib import Path

import numpy as np
import torch

from src.adapter import Adapter
from src.data import Sample, split_samples
from src.transfer import zscore

ROOT = Path(__file__).resolve().parents[1]


class ModelTests(unittest.TestCase):
    def test_checkpoint(self):
        model = Adapter()
        checkpoint = torch.load(ROOT / "checkpoints/text.pt", weights_only=True, map_location="cpu")
        model.load_state_dict(checkpoint["state"])
        self.assertEqual(len(checkpoint["losses"]), 6)
        x = torch.eye(512)[:4]
        with torch.no_grad():
            y = model(x)
        self.assertEqual(y.shape, x.shape)
        torch.testing.assert_close(y.norm(dim=1), torch.ones(4))

    def test_patients(self):
        samples = [Sample(str(i), str(i), i % 2, str(i // 2)) for i in range(100)]
        fit, test = split_samples(samples, "patient", 42)
        self.assertTrue({samples[i].group for i in fit}.isdisjoint(samples[i].group for i in test))

    def test_standardization(self):
        x = np.arange(12).reshape(3, 4)
        np.testing.assert_allclose(zscore(x), zscore(3 * x + 2))
        np.testing.assert_allclose(zscore(np.ones((2, 198))), 0)

    def test_plan(self):
        plan = subprocess.check_output(
            [sys.executable, "-X", "utf8", str(ROOT / "run.py"), "all", "--plan"], encoding="utf8"
        )
        for name in (
            "text_cv",
            "rich_text_cv",
            "source_projection",
            "adapter_data",
            "adapter",
            "transfer",
            "plots",
        ):
            self.assertIn("src." + name + " ", plan)
