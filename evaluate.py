import hashlib, json, sys
from pathlib import Path
from net import np, torch, device, features, restore, transform, cv2

cv2.setNumThreads(1)
levels = {
    "angle": [10, 20, 30],
    "scale": [0.7, 0.85, 1.15, 1.3],
    "blur": [0.6, 1.2, 1.8],
}
names = ["baseline", "optimized"]
policy = Path("models/policy.json")


def digest(name):
    return hashlib.sha256(Path(f"models/{name}.pt").read_bytes()).hexdigest()


@torch.inference_mode()
def infer(model, x):
    results = []
    for i in range(0, len(x), 128):
        images = torch.tensor(x[i : i + 128], device=device)
        results.append(model(features(images)).cpu())
    return torch.cat(results)


def measure(split):
    data = np.load(split + ".npz")
    x, y = data["x"], data["y"]
    scores = {}
    for name in names:
        model = restore(name, device)
        logits = infer(model, x)

        def accuracy(z):
            return float((z.argmax(1).numpy() == y).mean())

        scores[name] = row = {"clean": accuracy(logits)}
        for kind, values in levels.items():
            for value in values:
                changed = np.array([transform(im, **{kind: value}) for im in x])
                row[f"{kind}_{value}"] = accuracy(infer(model, changed))
            print(split, name, kind, row, flush=True)
    return scores


@torch.inference_mode()
def calibrate():
    scores = measure("val")
    winner = max(names, key=lambda n: np.mean(list(scores[n].values())))
    limits = {
        k: max(0.95 if k == "clean" else 0.5, round(v - 0.03, 4))
        for k, v in scores[winner].items()
    }
    data = np.load("val.npz")
    x = data["x"]
    model = restore(winner, device)
    hidden = infer(model[:-1], x)
    logits = model[-1].cpu()(hidden).detach()
    targets = torch.tensor(data["y"])
    temp = min(
        [0.7, 1.0, 1.25, 1.5, 2.0, 2.5],
        key=lambda t: torch.nn.functional.cross_entropy(logits / t, targets).item(),
    )

    def similarity(z):
        return torch.nn.functional.normalize(z, dim=1)

    vectors = similarity(hidden)
    centers = similarity(
        torch.stack([vectors[targets == c].mean(0) for c in range(43)])
    )
    sim = (vectors * centers[targets]).sum(1)
    reference = np.histogram(x.mean((1, 2, 3)), bins=8, range=(0, 256))[0] / len(x)
    config = dict(
        selected=winner,
        hashes={n: digest(n) for n in names},
        temperature=temp,
        similarity=float(torch.quantile(sim, 0.04)),
        brightness=reference.tolist(),
        centers=centers.tolist(),
        limits=limits,
    )
    Path("reports/validation.json").write_text(json.dumps(scores, indent=2))
    policy.write_text(json.dumps(config))


def gates(scores, limits):
    return {k: scores[k] >= v for k, v in limits.items()}


def evaluate(candidate=None):
    cfg = json.loads(policy.read_text())
    assert cfg["hashes"] == {n: digest(n) for n in names}
    candidate = candidate or cfg["selected"]
    if candidate not in names:
        raise ValueError("Unknown release candidate")
    scores = measure("test")
    for name, row in scores.items():
        assert set(row) == set(cfg["limits"])
        flags = gates(row, cfg["limits"])
        rate = sum(flags.values()) / len(flags)
        scores[name] = dict(
            accuracy=row,
            drop={k: row["clean"] - v for k, v in row.items()},
            gates=flags,
            pass_rate=rate,
            fail_rate=1 - rate,
        )
    Path("reports/test.json").write_text(json.dumps(scores, indent=2))
    plot(scores)
    result = scores[candidate]
    print(f"Candidate {candidate} · SHA-256 {digest(candidate)}")
    print("Condition | Accuracy | Minimum | Decision")
    for condition, passed in result["gates"].items():
        decision = "PASS" if passed else "FAIL"
        print(f"{condition} | {result['accuracy'][condition]:.2%} | {cfg['limits'][condition]:.2%} | {decision}")
    print(f"Pass {result['pass_rate']:.2%} · Fail {result['fail_rate']:.2%}")
    if not all(result["gates"].values()):
        raise SystemExit("Release blocked by robustness policy")


def plot(scores):
    from PIL import Image, ImageDraw, ImageFont

    image = Image.new("RGB", (1170, 400), "white")
    d = ImageDraw.Draw(image)

    def label(x, y, s, color="#263454", size=16):
        d.text((x, y), s, font=ImageFont.load_default(size), fill=color)

    colors = ["#ce5829", "#00685d"]
    label(20, 12, "Test accuracy (%)", size=21)
    for j, n in enumerate(names):
        label(820 + 150 * j, 12, n, colors[j], 19)
    for i, (kind, values) in enumerate(levels.items()):
        start = 50 + 390 * i
        origin = int(kind == "scale")
        ticks = sorted(values + [origin])
        label(
            start,
            60,
            ["Rotation (degrees)", "Scale (factor)", "Blur (sigma at 32 px)"][i],
            size=19,
        )
        for t in range(0, 101, 20):
            y = 350 - 2.5 * t
            label(start - 40, y - 9, str(t))
            d.line((start, y, start + 300, y), "#dde3eb")
        for j, n in enumerate(names):
            pts = []
            for v in ticks:
                x = start + 300 * (v - min(ticks)) / (max(ticks) - min(ticks))
                y = (
                    350
                    - 250
                    * scores[n]["accuracy"]["clean" if v == origin else f"{kind}_{v}"]
                )
                pts.append((x, y))
                d.ellipse((x - 4, y - 4, x + 4, y + 4), fill=colors[j])
                label(x - 10, 360, str(v))
            d.line(pts, colors[j], 3)
    image.save("reports/curves.png")


if __name__ == "__main__":
    if sys.argv[1:] == ["calibrate"]:
        calibrate()
    elif sys.argv[1:] == ["test"]:
        evaluate()
    elif sys.argv[1:] == ["test", "baseline"]:
        evaluate("baseline")
    else:
        raise SystemExit("Use calibrate, test or test baseline")
