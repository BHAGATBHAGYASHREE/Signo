import hashlib, json, os, sys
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
    summary = write_report(scores, cfg["limits"], candidate)
    print(summary)
    if os.getenv("GITHUB_STEP_SUMMARY"):
        with open(os.environ["GITHUB_STEP_SUMMARY"], "a") as output:
            print(summary, file=output)
    if not all(scores[candidate]["gates"].values()):
        raise SystemExit("Release blocked by robustness policy")


def release_summary(scores, limits, candidate):
    lines = [
        "## Held-out GTSRB results",
        "",
        "| Model | Role | Checks passed | Pass rate | Fail rate | Decision |",
        "|---|---|---:|---:|---:|---|",
    ]
    for name in names:
        flags = scores[name]["gates"]
        count = sum(flags.values())
        rate = count / len(flags)
        role = "Release candidate" if name == candidate else "Comparison"
        decision = "Approved" if all(flags.values()) else "Rejected"
        lines.append(
            f"| {name} | {role} | {count}/{len(flags)} | {rate:.2%} | {1 - rate:.2%} | {decision} |"
        )

    lines.extend(
        [
            "",
            f"Only **{candidate}** determines release eligibility.",
            f"Checkpoint SHA-256 `{digest(candidate)}`",
            "",
            "| Condition | Minimum | Baseline | Optimized |",
            "|---|---:|---:|---:|",
        ]
    )
    for key, limit in limits.items():
        row = [key, f"{limit:.2%}"]
        for name in names:
            value = scores[name]["accuracy"][key]
            status = "PASS" if scores[name]["gates"][key] else "FAIL"
            row.append(f"{value:.2%} {status}")
        lines.append("| " + " | ".join(row) + " |")
    return "\n".join(lines)


def write_report(scores, limits, candidate):
    plot(scores)
    summary = release_summary(scores, limits, candidate)
    descriptions = {"angle": "Rotation", "scale": "Scale", "blur": "Gaussian blur"}
    units = {"angle": "°", "scale": "×", "blur": " px"}

    def caption(key):
        if key == "clean":
            return "Clean"
        kind, level = key.split("_")
        return f"{descriptions[kind]} {level}{units[kind]}"

    lines = [
        "# Signo · Evaluation report",
        "",
        "The test measures how much a camera transformation changes top-1 accuracy on cropped German road signs. This is an academic regression test, not an automotive safety certification.",
        "",
        summary,
        "",
        "## Degradation dashboard",
        "",
        "![Accuracy loss in percentage points for rotation, scale and Gaussian blur](degradation.png)",
        "",
    ]
    optimized = scores["optimized"]
    worst = max(optimized["drop"], key=optimized["drop"].get)
    margin = {k: optimized["accuracy"][k] - v for k, v in limits.items()}
    closest = min(margin, key=margin.get)
    lines += [
        f"The largest optimized loss occurred at {caption(worst)}. Accuracy fell from {optimized['accuracy']['clean']:.2%} to {optimized['accuracy'][worst]:.2%}, a decline of {100 * optimized['drop'][worst]:.2f} percentage points. At that level the baseline lost {100 * scores['baseline']['drop'][worst]:.2f} points. The smallest margin against a release minimum occurred at {caption(closest)} ({100 * margin[closest]:+.2f} points). Prioritize that condition for additional field testing because even a small regression could change the decision.",
        "",
        "The horizontal axes show counterclockwise rotation in degrees, magnification as a factor and Gaussian sigma in pixels at 32 × 32 resolution. The vertical axis shows clean accuracy minus transformed accuracy in percentage points (pp). Zero means no change. Negative values indicate a gain. Lines connect measured points only.",
        "",
        "| Condition | Baseline loss (pp) | Optimized loss (pp) | Optimized margin (pp) |",
        "|---|---:|---:|---:|",
    ]
    for k in limits:
        lines.append(
            f"| {caption(k)} | {100 * scores['baseline']['drop'][k]:.2f} | {100 * optimized['drop'][k]:.2f} | {100 * margin[k]:+.2f} |"
        )
    lines += [
        "",
        "## Design choices",
        "",
        Path("METHOD.md").read_text().strip(),
        "",
        "## Reproduction",
        "",
        "Use the repository run guide to regenerate this report. The evaluation artifact includes the frozen policy, full-precision scores and both figures. Minor pixel interpolation differences across platforms can affect rounded scores. The release decision uses unrounded accuracy.",
    ]
    Path("reports/evaluation.md").write_text("\n".join(lines) + "\n")
    return summary


def plot(scores):
    from PIL import Image, ImageDraw, ImageFont

    colors = ["#be4d1b", "#00685d"]
    for metric, file, title in [
        ("accuracy", "curves", "Top-1 accuracy (%)"),
        ("drop", "degradation", "Accuracy loss (percentage points)"),
    ]:
        image = Image.new("RGB", (1260, 450), "white")
        d = ImageDraw.Draw(image)

        def label(x, y, text, size=17, color="#16344b", anchor="lm"):
            d.text(
                (x, y),
                text,
                font=ImageFont.load_default(size),
                fill=color,
                anchor=anchor,
            )

        label(24, 32, title, 24)
        for j, name in enumerate(names):
            left = 905 + 165 * j
            d.line((left, 32, left + 28, 32), colors[j], 4)
            label(left + 36, 32, name.title(), 18, colors[j])
        low, high, step = 0, 100, 20
        if metric == "drop":
            values = [100 * v for name in names for v in scores[name]["drop"].values()]
            low = min(-10, int(np.floor(min(values) / 10)) * 10)
            high = max(10, int(np.ceil(max(values) / 10)) * 10)
            step = 10 if high - low <= 80 else 20
            if step == 20:
                low, high = -100, 100

        def ypos(value):
            return 365 - 275 * (value - low) / (high - low)

        for i, (kind, values) in enumerate(levels.items()):
            left = 58 + 415 * i
            origin = int(kind == "scale")
            ticks = sorted(values + [origin])
            axis = [
                "Rotation (degrees)",
                "Scale (factor)",
                "Gaussian blur (sigma, px)",
            ][i]
            label(left + 162, 424, axis, 18, anchor="mm")
            for tick in range(low, high + 1, step):
                y = ypos(tick)
                label(left - 10, y, str(tick), anchor="rm")
                d.line((left, y, left + 324, y), "#82999d" if tick == 0 else "#dce5e8")
            for j, name in enumerate(names):
                points = []
                for tick in ticks:
                    x = left + 324 * (tick - min(ticks)) / (max(ticks) - min(ticks))
                    key = "clean" if tick == origin else f"{kind}_{tick}"
                    y = ypos(100 * scores[name][metric][key])
                    points.append((x, y))
                    if j == 0:
                        label(x, 388, str(tick), anchor="mm")
                d.line(points, colors[j], 3)
                for x, y in points:
                    marker = d.rectangle if j == 0 else d.ellipse
                    r = 5 if j == 0 else 4
                    marker((x - r, y - r, x + r, y + r), fill=colors[j])
        image.save(f"reports/{file}.png")


if __name__ == "__main__":
    if sys.argv[1:] == ["calibrate"]:
        calibrate()
    elif sys.argv[1:] == ["test"]:
        evaluate()
    elif sys.argv[1:] == ["test", "baseline"]:
        evaluate("baseline")
    else:
        raise SystemExit("Use calibrate, test or test baseline")
