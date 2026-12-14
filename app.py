import base64
import hashlib
import json
import time
from collections import deque
from pathlib import Path
from threading import Lock

from flask import Flask, jsonify, request
from PIL import Image, ImageOps, UnidentifiedImageError

from net import cv2, features, np, restore, torch, transform
from signs import SIGNS

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 12 * 1024**2
cfg = json.loads(Path("models/policy.json").read_text())
name = cfg["selected"]
version = hashlib.sha256(Path(f"models/{name}.pt").read_bytes()).hexdigest()
if version != cfg["hashes"][name]:
    raise RuntimeError("Model checksum mismatch")
model = restore(name)
centers = torch.tensor(cfg["centers"])
recent = deque(maxlen=100)
lock = Lock()


def monitor(x, result):
    with lock:
        recent.append(float(x.mean()))
        hist = np.histogram(recent, bins=8, range=(0, 256))[0] / len(recent)
        distance = float(np.abs(hist - cfg["brightness"]).sum() / 2)
        event = dict(
            time=time.time(),
            version=version[:12],
            prediction=result["top"][0],
            uncertain=result["uncertain"],
            brightness=recent[-1],
            distance=distance,
            drift=len(recent) >= 50 and distance > 0.25,
        )
        with open("monitor.jsonl", "a") as f:
            print(json.dumps(event), file=f)
        if event["drift"]:
            app.logger.warning(
                "Input brightness drift. Review recent data before retraining."
            )


@torch.inference_mode()
def predict(x):
    h = model[:-1](features(torch.tensor(x[None])))
    logits = model[-1](h)[0] / cfg["temperature"]
    scores, ids = logits.softmax(0).topk(3)
    sim = torch.cosine_similarity(h, centers[ids[0]][None]).item()
    uncertain = scores[0].item() < 0.8 or sim < cfg["similarity"] or x.mean(2).std() < 6
    top = [
        dict(label=SIGNS[i][0], confidence=p)
        for i, p in zip(ids.tolist(), scores.tolist())
    ]
    return dict(top=top, uncertain=bool(uncertain), meaning=SIGNS[ids[0].item()][1])


def decode(stream):
    with Image.open(stream, formats=["PNG", "JPEG", "WEBP"]) as im:
        if (
            im.width * im.height > 16000000
            or min(im.size) < 16
            or im.width != im.height
            and max(im.size) > 4 * min(im.size)
        ):
            raise ValueError
        im = ImageOps.exif_transpose(im)
        im.thumbnail((768, 768))
        rgba = im.convert("RGBA")
        bg = Image.new("RGB", im.size, "#dddddd")
        bg.paste(rgba, mask=rgba.getchannel("A"))
        return cv2.cvtColor(np.asarray(bg), cv2.COLOR_RGB2BGR)


@app.get("/")
def index():
    return app.send_static_file("index.html")


@app.errorhandler(413)
def too_large(_):
    return jsonify(error="Choose an image under 12 MB."), 413


@app.post("/predict")
def analyze():
    try:
        im = decode(request.files["image"].stream)
        args = [
            float(request.form.get(k, d))
            for k, d in [("angle", 0), ("scale", 1), ("blur", 0)]
        ]
        angle, scale, blur = args
        if not (-45 <= angle <= 45 and 0.6 <= scale <= 1.4 and 0 <= blur <= 3):
            raise ValueError
    except (
        KeyError,
        ValueError,
        OSError,
        Image.DecompressionBombError,
        UnidentifiedImageError,
    ):
        return jsonify(
            error="Use a readable JPG, PNG or WebP crop, at least 16 px per side and up to 16 MP. Check slider values."
        ), 400
    x = cv2.resize(im, (32, 32), interpolation=cv2.INTER_AREA)
    original = predict(x)
    changed = predict(transform(x, *args))
    if request.form.get("new") == "1":
        monitor(x, original)

    def preview(a):
        return (
            "data:image/png;base64,"
            + base64.b64encode(cv2.imencode(".png", a)[1]).decode()
        )

    return jsonify(
        original=original,
        changed=changed,
        before=preview(im),
        after=preview(transform(im, *args)),
        version=version[:12],
    )


if __name__ == "__main__":
    app.run(port=5055)
