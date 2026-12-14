import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from PIL import Image
import app
import evaluate
from net import torch, np, features, restore, transform


class Tests(unittest.TestCase):
    def test_contract(self):
        for name in evaluate.names:
            x = features(torch.zeros(2, 32, 32, 3))
            self.assertEqual(tuple(x.shape), (2, 3, 32, 32))
            p = restore(name)(x).softmax(1)
            self.assertEqual(tuple(p.shape), (2, 43))
            self.assertTrue(torch.allclose(p.sum(1), torch.ones(2)))

    def test_upload(self):
        client = app.app.test_client()
        for fmt in ["PNG", "JPEG", "WEBP"]:
            f = io.BytesIO()
            Image.new("RGB", (100, 100), "gray").save(f, fmt)
            f.seek(0)
            r = client.post("/predict", data={"image": (f, "image." + fmt)})
            self.assertTrue(r.json["original"]["uncertain"])
        for bad in [{}, {"image": (io.BytesIO(b"bad"), "bad.jpg")}]:
            self.assertEqual(client.post("/predict", data=bad).status_code, 400)
        with open("static/14.png", "rb") as f:
            data = client.post(
                "/predict", data=dict(image=f, angle="14", scale=".9", blur=".8")
            ).json
        self.assertEqual(len(data["original"]["top"]), 3)
        self.assertNotEqual(data["original"]["top"], data["changed"]["top"])
        self.assertNotEqual(data["before"], data["after"])

    def test_drift(self):
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch("app.open", lambda _, mode: open(Path(tmp) / "log", mode)),
        ):
            app.recent.clear()
            for _ in range(50):
                app.monitor(
                    np.zeros((32, 32, 3)), dict(top=["unknown"], uncertain=True)
                )
            self.assertTrue(
                json.loads((Path(tmp) / "log").read_text().splitlines()[-1])["drift"]
            )
            app.recent.clear()

    def test_block_release(self):
        cfg = json.loads(evaluate.policy.read_text())
        failed = {n: dict(cfg["limits"]) for n in evaluate.names}
        failed[cfg["selected"]]["clean"] = 0
        with (
            patch("evaluate.measure", return_value=failed),
            patch("evaluate.plot"),
            patch.object(Path, "write_text"),
        ):
            with self.assertRaises(SystemExit), patch("builtins.print"):
                evaluate.evaluate()

    def test_splits(self):
        if not Path("train.npz").exists():
            self.skipTest("Run data.py for dataset checks")
        seen = set()
        for part in ["train", "val", "test"]:
            data = np.load(part + ".npz")
            keys = {hash(im.tobytes()) for im in data["x"]}
            self.assertFalse(seen & keys)
            seen |= keys
            self.assertEqual(len(np.unique(data["y"])), 43)
