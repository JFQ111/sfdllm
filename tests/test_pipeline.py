import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from scipy.io import savemat
from transformers import BatchEncoding, Qwen2Config, Qwen2ForCausalLM

from dataprovider import CWRUBearingDataset, PUBearingDataset, create_dataloaders
from dataprovider.data_factory import budget_indices
from dataprovider.sca_dataset import SCARecord, temporal_split_records
from experiments import SUITES, tasks
from metrics import aggregate, evaluate_scores
from model.anchors import descriptions
from model.prompt import prompts, statistics
from model.sfdllm import SemanticFaultAligner
from options import domain_args, parse_args
from summarize import summarize


class DataTests(unittest.TestCase):
    def test_jnu_boundaries_and_cache(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "JNU"
            root.mkdir()
            for filename in ["n600_3_2", "ib600_2", "ob600_2", "tb600_2"]:
                np.savetxt(root / (filename + ".csv"), np.arange(512 * 101), fmt="%d")
            a = parse_args(
                [
                    "--dataset",
                    "JNU",
                    "--root_path",
                    tmp,
                    "--jnu_workloads",
                    "600",
                    "--batch_size",
                    "100",
                ],
                transfer=False,
            )
            for _ in range(2):
                train, val, test = create_dataloaders(a, root / "cache")
                self.assertEqual(len(val), 1)
                self.assertEqual(len(test), 1)
                seen = set()
                for loader in train, val, test:
                    points = set()
                    for row in loader.dataset:
                        self.assertEqual(row["sampling_rate"], 50000)
                        self.assertAlmostEqual(row["data"].std().item(), 1, places=5)
                        points.update(row["raw"].numpy())
                    self.assertFalse(seen & points)
                    seen.update(points)
                self.assertEqual(train.dataset[0]["raw"][0].item(), 0)

    def test_normal_channel_and_bearings(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "2hp/normal_2.mat"
            p.parent.mkdir()
            savemat(p, {"X098_DE_time": [1, 2], "X099_DE_time": [3, 4]})
            np.testing.assert_array_equal(CWRUBearingDataset.read(p), [3, 4])
        ds = PUBearingDataset.__new__(PUBearingDataset)
        ds.configure(domain_args(parse_args([]), "source"))
        self.assertEqual(np.bincount(list(ds.class_mapping.values())).tolist(), [6, 5, 7])

    def test_budget(self):
        y = np.repeat([0, 1, 2], [60, 30, 10])
        indices = budget_indices(y, 0.1, 42)
        np.testing.assert_array_equal(np.bincount(y[indices]), [6, 3, 1])
        np.testing.assert_array_equal(indices, budget_indices(y, 0.1, 42))
        self.assertFalse(np.array_equal(indices, budget_indices(y, 0.1, 43)))
        np.testing.assert_array_equal(budget_indices(y, 1, 44), np.arange(100))

    def test_records_before_windows(self):
        records = [
            SCARecord(
                Path("x"),
                1,
                "test",
                "a",
                i,
                "a",
                0,
                "",
                "",
                0,
                "normal",
                0,
                512.0,
                10.0,
                str(i),
                2048,
            )
            for i in range(8)
        ]
        split = temporal_split_records(records[::-1])
        self.assertEqual(split.test, tuple(records[-2:]))
        self.assertEqual(len(set(split.support + split.buffer + split.test)), 8)
        y, s, keys = aggregate([0, 1, 0], [[1, 0], [0, 3], [1, 1]], ["a", "b", "a"], True)
        np.testing.assert_allclose(s, [[1, 0.5], [0, 3]])
        self.assertEqual(evaluate_scores(y, s, keys)["macro_f1"], 1.0)
        self.assertEqual(evaluate_scores(y, np.zeros_like(s), keys, votes=True)["accuracy"], 0)


class ModelTests(unittest.TestCase):
    def test_signal_statistics(self):
        x = np.array([1.0, -2.0, 3.0, 4.0, -1.0, 5.0])
        s = np.abs(np.fft.rfft(x))
        f = np.fft.rfftfreq(len(x), 1 / 12000)
        z = (x - x.mean()) / x.std(ddof=1)
        center = np.average(f, weights=s)
        expected = [
            x.mean(),
            x.std(ddof=1),
            np.mean(x * x) ** 0.5,
            np.abs(x).mean(),
            np.sqrt(abs(x)).mean() ** 2,
            np.mean(z**3),
            np.mean(z**4),
            np.max(abs(x)) / np.abs(x).mean(),
            s.mean(),
            s.var(ddof=1),
            center,
            np.average((f - center) ** 2, weights=s) ** 0.5,
        ]
        batch = torch.tensor(np.stack([x, x, x * 0]))
        feats = statistics(batch, [12000, 64000, 512])
        np.testing.assert_allclose(feats[0], expected)
        self.assertAlmostEqual(float(feats[1, 10] / feats[0, 10]), 64000 / 12000)
        self.assertTrue(torch.isfinite(feats).all())
        self.assertNotIn("Rolling Element Fault", prompts(batch, 12000, 3)[0])

    def test_anchor_descriptions(self):
        text = descriptions(4)
        self.assertEqual(descriptions(3), text[:3])
        self.assertIn("BPFO", descriptions(3, "swapped_mechanisms")[1])
        self.assertIn("BPFI", descriptions(3, "swapped_mechanisms")[2])
        self.assertTrue(descriptions(3, "long_description")[0].startswith(text[0]))
        self.assertEqual(
            descriptions(3, "class_names")[1], "Fault diagnosis result: Inner race fault."
        )

    def test_small_backbone(self):
        cfg = Qwen2Config(
            vocab_size=32,
            hidden_size=16,
            num_attention_heads=4,
            num_key_value_heads=2,
            intermediate_size=32,
            num_hidden_layers=1,
            use_cache=False,
        )

        class Tokenizer:
            pad_token = "pad"

            def __call__(self, texts, **_):
                ids = torch.ones(len(texts), 3, dtype=torch.long)
                return BatchEncoding(dict(input_ids=ids, attention_mask=ids))

        a = parse_args(["--num_mapping", "8", "--redimension", "4"])
        with patch(
            "model.sfdllm.SFDLLMBackbone._load_backbone",
            return_value=(
                Qwen2ForCausalLM(cfg),
                Tokenizer(),
                ["q_proj", "k_proj", "v_proj", "o_proj"],
                "CAUSAL_LM",
            ),
        ):
            model = SemanticFaultAligner(a)
        b = model.backbone
        self.assertEqual(b.patch_embedding.proj.out_channels, 16)
        self.assertEqual(b.feature_projection[1].in_features, 127 * 4)
        self.assertFalse(model.temperature.requires_grad)
        b.get_text_embedding(descriptions(3)).sum().backward()
        self.assertIsNotNone(b.text_projection.weight.grad)
        self.assertTrue(all(p.grad is None for p in b.model.parameters()))
        loss, logits, mse = model(
            torch.randn(2, 1024), descriptions(3), torch.tensor([1, 2]), [12000, 50000]
        )
        self.assertEqual(logits.shape, (2, 3))
        self.assertTrue(torch.isfinite(mse))
        loss.backward()
        self.assertIsNotNone(b.mapping.weight.grad)
        self.assertIsNotNone(b.reconstruction_head.weight.grad)

    def test_matrix_and_welch(self):
        for suite, n in zip(SUITES, (4, 9, 3, 4, 4, 1, 5, 14, 12, 10), strict=True):
            matrix = dict(tasks(suite))
            self.assertEqual(len(matrix), n)
            for flags in matrix.values():
                a = parse_args(flags, transfer=suite != "intra")
                self.assertEqual(a.accumulation_steps * a.batch_size, 64)
                if a.field:
                    self.assertEqual(a.finetune_lr, 1e-5)
                    self.assertEqual(a.source_pu_reduction_ratio, 0.1)
                    self.assertEqual(a.finetune_epochs, 30)
        dummy = {
            (task, method): {
                seed: dict(accuracy=value + seed / 1000, macro_f1=value + seed / 1000)
                for seed in (42, 43, 44)
            }
            for task in ("a", "b")
            for method, value in (("sfdllm", 0.7), ("fedformer", 0.6))
        }
        result = summarize(dummy, True)["accuracy"]
        self.assertAlmostEqual(result["averages"]["sfdllm"]["sample_sd"], 0.1)
        self.assertTrue(result["p"] < 0.05)
