import numpy as np
import json
import re
import time
import random
import hashlib
import base64
import threading
import webbrowser
import sys
from http.server import ThreadingHTTPServer, BaseHTTPRequestHandler
from urllib.parse import urlparse, parse_qs
from pathlib import Path
import training as T
from training import TRAIN, TEST, CONFIG, BIAS, WEIGHTS, INPUT, EXPECTED

ROOT = Path(__file__).parent
UI = ROOT / "ui"
MODELS = ROOT / "trained-models"
PORT = 8000
PUBLISH_EVERY = 0.5  # seconds between live snapshots

# run_model already works on (784, N) matrices, so whole sets go through in one pass
X_TEST = TEST[INPUT].squeeze(-1).T
Y_TEST = TEST[EXPECTED]
probe = np.random.default_rng(0).choice(len(TRAIN[EXPECTED]), 2000, replace=False)
X_PROBE = TRAIN[INPUT][probe].squeeze(-1).T
Y_PROBE = TRAIN[EXPECTED][probe]

S = {"mode": "idle", "stop": False, "steps": 0, "thread": None, "model": None,
     "run": 0, "epoch": 0, "batch": 0, "batches": 0, "sps": 0.0, "eta": None,
     "ratios": [], "runScores": [], "saved": None, "history": [], "seq": 0, "msg": "{}", "session": 0}
cv = threading.Condition()


def b64(a):
    return base64.b64encode(np.ascontiguousarray(a).tobytes()).decode()

def q8(a, axis=None):
    # signed floats -> uint8 around 128, scaled per row (axis=-1) or per array
    m = np.abs(a).max(axis=axis, keepdims=axis is not None)
    m = np.where(m == 0, 1, m)
    return b64(np.round(a / m * 127 + 128).astype(np.uint8)), np.max(m).item()

def evaluate(model, X, Y):
    out = T.run_model(X, model)
    z = out[-2]
    zMax = z.max(axis=0)
    # same log-sum-exp form as training.cost, over every column at once
    loss = np.log(np.exp(z - zMax).sum(axis=0)) + zMax - z[Y, np.arange(len(Y))]
    pred = out[-1].argmax(axis=0)
    return out, pred, float(loss.mean()), float((pred == Y).mean())


def linearise(model):
    # receptive field of every neuron as W_l @ ... @ W_1 (ReLUs ignored), one 28x28 map per row
    E = model[0][WEIGHTS]
    out = [E]
    for layer in model[1:]:
        E = layer[WEIGHTS] @ E
        out.append(E)
    return out

def snapshot(model):
    out, pred, testLoss, testAcc = evaluate(model, X_TEST, Y_TEST)
    _, _, trainLoss, trainAcc = evaluate(model, X_PROBE, Y_PROBE)
    p = out[-1]

    conf = np.bincount(Y_TEST * 10 + pred, minlength=100).reshape(10, 10)

    hidden = []
    for A in out[:-2]:
        mean = A.mean(axis=1)
        hidden.append({"mean": np.round(mean / max(mean.max(), 1e-9), 3).tolist(),
                       "dead": (A.max(axis=1) <= 0).tolist()})

    # receptive fields, plus how far each has moved from its random start (the start is mostly noise)
    now, start = linearise(model), linearise(S["init"])
    fields = [{"n": E.shape[0], "data": q8(E, axis=-1)[0], "delta": q8(E - E0, axis=-1)[0]} for E, E0 in zip(now, start)]

    weights, hist = [], []
    for l, layer in enumerate(model):
        W = layer[WEIGHTS]
        r = float(np.abs(W).max())
        counts, _ = np.histogram(W, bins=33, range=(-r, r))
        hist.append({"r": r, "counts": counts.tolist(), "std": float(W.std())})
        if l > 0:
            data, scale = q8(W)
            weights.append({"shape": W.shape, "scale": scale, "data": data})

    # which pixels training has changed layer 1's weights for (raw |W| is uniform init noise)
    looks = np.abs(model[0][WEIGHTS] - S["init"][0][WEIGHTS]).sum(axis=0)
    looks = (looks / max(looks.max(), 1e-12) * 255).astype(np.uint8)

    # most confident wrong answers on the test set
    wrong = np.flatnonzero(pred != Y_TEST)
    sure = p[pred[wrong], wrong]
    order = np.argsort(-sure)[:18]
    mistakes = [{"i": int(i), "y": int(Y_TEST[i]), "p": int(pred[i]), "c": round(float(c), 3),
                 "img": b64((TEST[INPUT][i] * 255).astype(np.uint8))}
                for i, c in zip(wrong[order], sure[order])]

    point = {"run": S["run"], "x": S["epoch"] + S["batch"] / max(S["batches"], 1),
             "trainLoss": trainLoss, "trainAcc": trainAcc, "testLoss": testLoss, "testAcc": testAcc,
             "ratios": [float(r) for r in S["ratios"]], "lr": CONFIG["training"]["learning_rate"],
             "recall": np.round(conf.diagonal() / np.maximum(conf.sum(axis=1), 1), 4).tolist()}
    snap = {"layers": [784] + [layer[WEIGHTS].shape[0] for layer in model],
            "conf": conf.tolist(), "hidden": hidden, "fields": fields, "weights": weights,
            "bias": [np.round(layer[BIAS][:, 0], 4).tolist() for layer in model],
            "hist": hist, "looks": b64(looks), "mistakes": mistakes}
    return point, snap

def status():
    return {k: S[k] for k in ("mode", "run", "epoch", "batch", "batches", "sps", "eta", "runScores", "saved", "session")} | {
        "runs": CONFIG["experiment"]["runs"], "epochs": CONFIG["training"]["epochs"]}

def publish(model):
    point, snap = snapshot(model)
    with cv:
        S["seq"] += 1
        point["id"] = S["seq"]
        S["history"].append(point)
        S["msg"] = json.dumps({"status": status(), "point": point, "snap": snap, "config": CONFIG})
        cv.notify_all()

def push_status():
    # resend the last snapshot with new status/config; clients skip the already-seen point
    with cv:
        S["msg"] = json.dumps(json.loads(S["msg"]) | {"config": CONFIG, "status": status()})
        S["seq"] += 1
        cv.notify_all()


def fresh():
    S.update(model=T.model_init(), mode="idle", stop=False, steps=0, run=0, epoch=0, batch=0,
             batches=len(TRAIN[EXPECTED]) // CONFIG["training"]["batch_size"], sps=0.0, eta=None,
             ratios=[0.0] * (len(CONFIG["model"]["hidden_layers"]) + 1), runScores=[], saved=None, history=[],
             session=S["session"] + 1)
    S["init"] = S["model"]
    publish(S["model"])

def worker():
    try:
        train()
    except Exception as e:
        S["mode"] = "idle"
        print(f"training stopped: {e!r}")
        push_status()

def train():
    bs = CONFIG["training"]["batch_size"]
    nBatches = S["batches"]
    options = []
    total = CONFIG["experiment"]["runs"] * CONFIG["training"]["epochs"] * nBatches
    done, last, lastDone = 0, time.time(), 0
    for run in range(CONFIG["experiment"]["runs"]):
        model = S["model"] if run == 0 else T.model_init()
        S.update(run=run, epoch=0, batch=0, model=model, init=model)
        if run > 0:
            publish(model)
        for epoch in range(CONFIG["training"]["epochs"]):
            S["epoch"] = epoch
            # every batch once per epoch in random order, same as main()'s set + random.choice
            for b, i in enumerate(random.sample(range(nBatches), nBatches)):
                with cv:
                    while S["mode"] == "paused" and not S["steps"] and not S["stop"]:
                        cv.wait()
                    if S["stop"]:
                        return
                    stepped = S["mode"] == "paused"
                    if stepped:
                        S["steps"] -= 1
                new = T.run_batch(model, i)
                S["ratios"] = [0.9 * r + 0.1 * float(np.linalg.norm(n[WEIGHTS] - o[WEIGHTS]) / np.linalg.norm(o[WEIGHTS]))
                               for r, n, o in zip(S["ratios"], new, model)]
                model = S["model"] = new
                S["batch"] = b + 1
                done += 1
                now = time.time()
                if stepped or now - last >= PUBLISH_EVERY or b + 1 == nBatches:
                    S["sps"] = (done - lastDone) * bs / max(now - last, 1e-9)
                    S["eta"] = (total - done) * bs / S["sps"] if S["sps"] else None
                    last, lastDone = now, done
                    publish(model)
        S["runScores"].append(T.test_model(model))
        options.append(model)

    best = options[int(np.argmin(S["runScores"]))]
    with open(f"{ROOT}/config.json", "rb") as f:
        digest = hashlib.file_digest(f, "sha256")
    MODELS.mkdir(exist_ok=True)
    path = MODELS / f"model_{digest.hexdigest()}.txt"
    with open(path, "w", encoding="utf-8") as f:
        json.dump(best, f, indent=4, default=lambda a: a.tolist())
    S.update(model=best, mode="done", saved=path.name, eta=0)
    publish(best)

def control(action):
    if action == "reset":
        with cv:
            S["stop"] = True
            cv.notify_all()
        if S["thread"]:
            S["thread"].join()
            S["thread"] = None
        fresh()
        return
    if action not in ("play", "pause", "step"):
        raise ValueError(f"unknown action {action}")
    if action != "pause" and S["mode"] in ("idle", "done"):
        if S["mode"] == "done":
            fresh()
        S["mode"] = "paused"
        S["thread"] = threading.Thread(target=worker, daemon=True)
        S["thread"].start()
    with cv:
        if action == "play":
            S["mode"] = "running"
        elif action == "pause" and S["mode"] == "running":
            S["mode"] = "paused"
        elif action == "step":
            S["mode"] = "paused"
            S["steps"] += 1
        cv.notify_all()
    push_status()


LIMITS = {("model", "hidden_layers"): None, ("model", "bias_initialization"): (float, -1, 1),
          ("training", "learning_rate"): (float, 1e-6, 10), ("training", "batch_size"): (int, 1, 60000),
          ("training", "epochs"): (int, 1, 1000), ("experiment", "runs"): (int, 1, 100)}

def set_config(new):
    cfg = json.loads(json.dumps(CONFIG))
    for (sec, key), lim in LIMITS.items():
        if key not in new.get(sec, {}):
            continue
        v = new[sec][key]
        if lim is None:
            if not (isinstance(v, list) and len(v) <= 6 and all(isinstance(n, int) and 1 <= n <= 1024 for n in v)):
                raise ValueError("hidden_layers must be up to 6 ints between 1 and 1024")
        else:
            kind, lo, hi = lim
            if isinstance(v, bool) or not isinstance(v, (int, float)) or not lo <= v <= hi or (kind is int and v != int(v)):
                raise ValueError(f"{key} must be a {kind.__name__} between {lo} and {hi}")
            v = kind(v)
        cfg[sec][key] = v
    if cfg == CONFIG:
        return
    training = S["mode"] in ("running", "paused")
    # only the learning rate is read fresh every batch, everything else is fixed for a run
    fixed = lambda c: {s: {k: v for k, v in c[s].items() if k != "learning_rate"} for s in c}
    if training and fixed(cfg) != fixed(CONFIG):
        raise PermissionError("reset training to change anything but the learning rate")
    text = json.dumps(cfg, indent=2)
    text = re.sub(r"\[\s+([^\[\]{}]*?)\s+\]", lambda m: "[" + re.sub(r",\s+", ", ", m.group(1)) + "]", text)
    (ROOT / "config.json").write_text(text + "\n", encoding="utf-8")
    for sec in cfg:
        CONFIG[sec].update(cfg[sec])  # same dict training.py reads, so run_batch sees it next batch
    if training:
        push_status()
    else:
        fresh()


loaded = {}
def get_model(name):
    path = MODELS / Path(name).name
    if not name or not path.is_file():
        raise ValueError(f"no trained model {name!r} in trained-models/")
    key = (name, path.stat().st_mtime)  # same config re-trained overwrites the file, so reload it
    if key not in loaded:
        with open(path, encoding="utf-8") as f:
            loaded[key] = [[np.array(b), np.array(w)] for b, w in json.load(f)]
    return loaded[key]

def predict(body):
    px = np.asarray(body.get("pixels", []), dtype=float)
    if px.shape != (784,):
        raise ValueError("pixels must be 784 numbers")
    model = get_model(str(body.get("model") or ""))
    x = np.clip(px, 0, 1).reshape(784, 1)
    out = T.run_model(x, model)
    acts = [o[:, 0] for o in out[:-1]]
    # d logit_c / d x for all 10 classes: walk back through each ReLU's on/off mask
    G = model[-1][WEIGHTS]
    for l in range(len(model) - 2, -1, -1):
        G = (G * (acts[l] > 0)) @ model[l][WEIGHTS]
    evidence = G * x[:, 0]
    # strongest w_ij * a_j contributions into each layer, for drawing the signal path
    flows = []
    for l in range(1, len(model)):
        C = model[l][WEIGHTS] * acts[l - 1]
        top = np.argsort(-np.abs(C), axis=None)[:240]
        to, fr = np.unravel_index(top, C.shape)
        flows.append({"from": fr.tolist(), "to": to.tolist(), "c": np.round(C[to, fr] / max(np.abs(C).max(), 1e-9), 3).tolist()})
    return {"layers": [784] + [len(a) for a in acts],
            "acts": [np.round(a, 4).tolist() for a in acts[:-1]],
            "probs": np.round(out[-1][:, 0], 5).tolist(),
            "evidence": np.round(evidence / max(np.abs(evidence).max(), 1e-9), 3).tolist(),
            "flows": flows}

def samples(n):
    idx = random.sample(range(len(Y_TEST)), n)
    return [{"i": i, "y": int(Y_TEST[i]), "img": b64((TEST[INPUT][i] * 255).astype(np.uint8))} for i in idx]


TYPES = {".html": "text/html", ".css": "text/css", ".js": "text/javascript", ".svg": "image/svg+xml"}

class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def send(self, code, body, ctype="application/json"):
        body = body if isinstance(body, bytes) else json.dumps(body).encode()
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        url = urlparse(self.path)
        q = parse_qs(url.query)
        if url.path == "/api/state":
            return self.send(200, {"history": S["history"], "msg": json.loads(S["msg"])})
        if url.path == "/api/stream":
            return self.stream()
        if url.path == "/api/samples":
            return self.send(200, samples(min(int(q.get("n", ["24"])[0]), 100)))
        if url.path == "/api/models":
            files = sorted(MODELS.glob("model_*.txt"), key=lambda p: p.stat().st_mtime, reverse=True)
            return self.send(200, [{"name": p.name, "time": p.stat().st_mtime} for p in files])
        path = (UI / (url.path.lstrip("/") or "index.html")).resolve()
        if not path.is_relative_to(UI.resolve()) or not path.is_file():
            return self.send(404, {"error": "not found"})
        self.send(200, path.read_bytes(), TYPES.get(path.suffix, "application/octet-stream"))

    def do_POST(self):
        n = int(self.headers.get("Content-Length", 0))
        if n > 1_000_000:
            return self.send(413, {"error": "body too large"})
        try:
            body = json.loads(self.rfile.read(n) or b"{}")
            route = urlparse(self.path).path
            if route == "/api/config":
                set_config(body)
                return self.send(200, CONFIG)
            if route == "/api/control":
                control(body.get("action"))
                return self.send(200, status())
            if route == "/api/predict":
                return self.send(200, predict(body))
            self.send(404, {"error": "not found"})
        except PermissionError as e:
            self.send(409, {"error": str(e)})
        except (ValueError, TypeError, KeyError, AttributeError) as e:
            self.send(400, {"error": str(e)})

    def stream(self):
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        seen = -1
        try:
            while True:
                with cv:
                    cv.wait_for(lambda: S["seq"] != seen, timeout=15)
                    fresh_msg = S["seq"] != seen
                    seen, msg = S["seq"], S["msg"]
                self.wfile.write(f"data: {msg}\n\n".encode() if fresh_msg else b": ping\n\n")
                self.wfile.flush()
        except (BrokenPipeError, ConnectionResetError):
            pass


def main():
    fresh()
    for port in range(PORT, PORT + 20):
        try:
            server = ThreadingHTTPServer(("127.0.0.1", port), Handler)
            break
        except OSError:
            continue
    else:
        raise SystemExit(f"no free port between {PORT} and {PORT + 19}")
    server.daemon_threads = True
    url = f"http://127.0.0.1:{port}"
    print(f"mnist-from-scratch running at {url}  (ctrl+c to stop)")
    if "--no-browser" not in sys.argv:
        threading.Timer(0.5, webbrowser.open, [url]).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass

if __name__ == "__main__":
    sys.exit(main())
