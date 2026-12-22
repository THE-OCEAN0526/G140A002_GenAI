"""以測試替身隔離模型下載，實際使用 CPU 亂數與 PNG 編解碼。"""
import unittest
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import torch
from PIL import Image
from pipeline import Studio


def sample(**kw):
    pixels = torch.randint(256, (kw["height"], kw["width"]), dtype=torch.uint8,
                           generator=kw["generator"])
    return SimpleNamespace(images=[Image.fromarray(pixels.numpy())])


class Tests(unittest.TestCase):
    def test_validation(self):
        for params in [{"width": 257}, {"steps": 0}, {"seed": -2}, {"guidance_scale": -1}]:
            with self.assertRaises(ValueError):
                Studio().generate("sky", **params)
        with self.assertRaises(ValueError):
            Studio().generate(" ")

    @patch("pipeline.device", return_value="cpu")
    @patch("pipeline.load")
    def test_files_and_cache(self, loader, device):
        loader.return_value.side_effect = sample
        with TemporaryDirectory() as folder:
            studio = Studio(folder)
            a, _ = studio.generate("sky", seed=42, negative_prompt="fog")
            b, _ = studio.generate("sky", seed=42)
            loader.assert_called_once_with("stabilityai/sd-turbo", "cpu")
            self.assertIsNone(loader.return_value.call_args_list[0].kwargs["negative_prompt"])
            self.assertNotEqual(a, b)
            with Image.open(a) as x, Image.open(b) as y:
                self.assertEqual(x.size, (512, 512))
                self.assertEqual(x.tobytes(), y.tobytes())
            studio.generate("sky", model="segmind/tiny-sd", negative_prompt="fog")
            self.assertEqual(loader.call_count, 2)
            params = loader.return_value.call_args.kwargs
            self.assertEqual(params["negative_prompt"], "fog")
            self.assertEqual(params["num_inference_steps"], 15)
            self.assertTrue(0 <= params["generator"].initial_seed() < 2**32)
