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
            patch.dict("os.environ", {"GITHUB_STEP_SUMMARY": ""}),
            patch("evaluate.plot"),
            patch.object(Path, "write_text"),
        ):
            with self.assertRaises(SystemExit), patch("builtins.print"):
                evaluate.evaluate()

    def test_only_release_candidate_controls_exit(self):
        cfg = json.loads(evaluate.policy.read_text())
        rows = {name: dict(cfg["limits"]) for name in evaluate.names}
        rows["baseline"]["angle_30"] = 0
        with (
            patch(
                "evaluate.measure",
                side_effect=lambda split: {k: v.copy() for k, v in rows.items()},
            ),
            patch("evaluate.plot"),
            patch.object(Path, "write_text"),
            patch.dict("os.environ", {"GITHUB_STEP_SUMMARY": ""}),
            patch("builtins.print") as log,
        ):
            evaluate.evaluate()
            summary = log.call_args.args[0]
            self.assertIn("baseline | Comparison | 10/11", summary)
            self.assertIn("optimized | Release candidate | 11/11", summary)
            with self.assertRaises(SystemExit):
                evaluate.evaluate("baseline")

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

    def test_frozen_policy(self):
        cfg = app.cfg
        self.assertEqual(cfg["hashes"], {n: evaluate.digest(n) for n in evaluate.names})
        validation = json.loads(Path("reports/validation.json").read_text())
        selected = max(validation, key=lambda n: np.mean(list(validation[n].values())))
        self.assertEqual(cfg["selected"], selected)
        required = {"clean"} | {
            f"{key}_{v}" for key, values in evaluate.levels.items() for v in values
        }
        self.assertEqual(set(cfg["limits"]), required)
        for key, value in validation[selected].items():
            floor = 0.95 if key == "clean" else 0.50
            self.assertEqual(cfg["limits"][key], max(floor, round(value - 0.03, 4)))

    def test_release_boundary(self):
        limits = app.cfg["limits"]
        self.assertTrue(all(evaluate.gates(limits, limits).values()))
        for key in limits:
            below = dict(limits)
            below[key] -= 0.0001
            flags = evaluate.gates(below, limits)
            self.assertEqual([k for k in flags if not flags[k]], [key])

    def test_submission_matches_release(self):
        notebook = json.loads(Path("Signo.ipynb").read_text())
        cells = notebook["cells"]
        outputs = [o for cell in cells for o in cell.get("outputs", [])]
        self.assertFalse(any(o["output_type"] == "error" for o in outputs))
        self.assertGreaterEqual(
            sum("image/png" in o.get("data", {}) for o in outputs), 4
        )
        text = "".join("".join(o.get("text", [])) for o in outputs)
        self.assertIn(app.version[:12], text)
        report = json.loads(Path("reports/submission.json").read_text())
        rows = [
            line.split()
            for line in text.splitlines()
            if line.endswith(("PASS", "FAIL"))
        ]
        self.assertEqual(len(rows), len(app.cfg["limits"]))
        for key, baseline, optimized, drop, unit, decision in rows:
            self.assertEqual(baseline, f"{report['baseline']['accuracy'][key]:.2%}")
            self.assertEqual(optimized, f"{report['optimized']['accuracy'][key]:.2%}")
            self.assertEqual(drop, f"{100 * report['optimized']['drop'][key]:.2f}")
            self.assertEqual(unit, "pp")
            passed = report[app.name]["accuracy"][key] >= app.cfg["limits"][key]
            self.assertEqual(decision, "PASS" if passed else "FAIL")

    def test_dashboard_and_report(self):
        # Regenerate from the recorded scores without touching the original files.
        scores = json.loads(Path("reports/submission.json").read_text())
        with tempfile.TemporaryDirectory() as folder:
            import contextlib

            root = Path(folder)
            (root / "reports").mkdir()
            (root / "models").mkdir()
            (root / "METHOD.md").write_text(Path("METHOD.md").read_text())
            (root / "models" / f"{app.name}.pt").symlink_to(
                Path(f"models/{app.name}.pt").resolve()
            )
            with contextlib.chdir(root):
                evaluate.write_report(scores, app.cfg["limits"], app.name)
                report = Path("reports/evaluation.md").read_text()
                for name, result in scores.items():
                    self.assertIn(
                        f"{result['pass_rate']:.2%} | {result['fail_rate']:.2%}", report
                    )
                    for key, score in result["accuracy"].items():
                        decision = "PASS" if result["gates"][key] else "FAIL"
                        self.assertIn(f"{score:.2%} {decision}", report)
                for file in ["degradation.png", "curves.png"]:
                    with Image.open(Path("reports") / file) as plot:
                        plot.verify()
