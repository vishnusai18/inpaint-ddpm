"""Local web demo: draw a mask on a face and watch every model fill it in, live.

    python -m webdemo.server --runs runs/full --root data        # then open http://127.0.0.1:8600

Standard library HTTP server only (no extra installs). All images are produced on request by the
trained checkpoints in --runs; nothing shown on the "Live demo" tab is precomputed.
"""
from __future__ import annotations

import argparse
import base64
import csv
import io
import json
import os
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import numpy as np
import torch
from PIL import Image

from inpaint.diffusion import GaussianDiffusion, Schedule
from inpaint.evaluate import composite, mean_fill
from inpaint.masks import make_mask
from inpaint.metrics import psnr_hole
from inpaint.models import MODEL_NAMES, build_model

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
STATIC = os.path.join(HERE, "static")
FIGURES = os.path.join(REPO, "results", "full-500", "figures")
DOCS = os.path.join(REPO, "docs")
LABELS = {"mean_fill": "Mean fill", "unet": "U-Net", "ddpm": "DDPM", "ddpm_sev": "Severity DDPM"}


# ---------------------------------------------------------------------------------------------
# model state
# ---------------------------------------------------------------------------------------------
class Engine:
    def __init__(self, runs: str, root: str, device: str, n_gallery: int):
        self.dev = device
        self.lock = threading.Lock()  # one GPU job at a time
        self.models, self.steps_trained = {}, {}
        for name in MODEL_NAMES:
            ck = torch.load(os.path.join(runs, name, "ckpt.pt"), map_location="cpu", weights_only=True)
            a = argparse.Namespace(**ck["args"])
            a.mults, a.attn_res = tuple(a.mults), tuple(a.attn_res)
            m = build_model(name, a)
            m.load_state_dict(ck["ema"])
            self.models[name] = m.to(device).eval()
            self.steps_trained[name] = int(ck["step"])
            self.cfg = a
        self.size = self.cfg.size
        self.diff = GaussianDiffusion(self.cfg.T, getattr(self.cfg, "schedule", "linear"))
        test = np.load(os.path.join(root, f"celeba{self.size}_test.npy"), mmap_mode="r")
        rng = np.random.default_rng(7)
        idx = np.sort(rng.choice(len(test), size=min(n_gallery, len(test)), replace=False))
        self.gallery = [(int(i), png_b64(np.array(test[i]))) for i in idx]
        self.warmup()

    @torch.no_grad()
    def warmup(self):
        x = torch.zeros(1, 3, self.size, self.size, device=self.dev)
        m = torch.ones(1, 1, self.size, self.size, device=self.dev)
        t = torch.zeros(1, dtype=torch.long, device=self.dev)
        self.models["unet"](torch.cat([x, m], 1))
        self.models["ddpm"](torch.cat([x, x, m], 1), t)
        self.models["ddpm_sev"](torch.cat([x, x, m], 1), t, m.mean((1, 2, 3)))
        sync(self.dev)

    def info(self):
        return {"size": self.size, "device": self.dev, "trained_steps": self.steps_trained,
                "T": self.cfg.T, "gallery": [{"index": i, "png": p} for i, p in self.gallery]}

    # -----------------------------------------------------------------------------------------
    def tensors(self, image_b64: str, mask_bits: str):
        clean = decode_png(image_b64, self.size)
        clean = torch.from_numpy(clean).permute(2, 0, 1).float().div(127.5).sub(1)[None].to(self.dev)
        m = np.frombuffer(mask_bits.encode(), dtype=np.uint8) - ord("0")
        if m.size != self.size * self.size:
            raise ValueError("mask has the wrong size")
        mask = torch.from_numpy(m.reshape(1, 1, self.size, self.size).astype(np.float32)).to(self.dev)
        return clean, clean * (1 - mask), mask

    @torch.no_grad()
    def run(self, req: dict):
        """Generator of JSON-able events: quick models first, then both DDPMs denoising in lock-step."""
        clean, cor, mask = self.tensors(req["image"], req["mask"])
        frac = float(mask.mean())
        if frac == 0:
            yield {"type": "error", "message": "Draw a mask first: nothing is hidden."}
            return
        steps = int(np.clip(int(req.get("steps", 100)), 10, self.cfg.T))
        seed = int(req.get("seed", 0))
        told = req.get("told_fraction")
        told = frac if told in (None, "", "auto") else float(told)

        def done(key, x, secs):
            return {"type": "final", "model": key, "png": png_b64(to_u8(x[0])),
                    "psnr": round(float(psnr_hole(x, clean, mask)[0]), 2), "seconds": round(secs, 3)}

        yield {"type": "start", "fraction": round(frac, 4), "steps": steps, "told": round(told, 4)}
        t0 = time.time()
        yield done("mean_fill", mean_fill(cor, mask), time.time() - t0)
        t0 = time.time()
        out = composite(self.models["unet"](torch.cat([cor, mask], 1)), cor, mask)
        sync(self.dev)
        yield done("unet", out, time.time() - t0)

        names = ["ddpm", "ddpm_sev"]
        fracs = {"ddpm": None, "ddpm_sev": torch.tensor([told], device=self.dev)}
        gens = {n: self.sampler(n, cor, mask, fracs[n], steps, seed) for n in names}
        every = max(1, steps // 40)
        timers = {n: 0.0 for n in names}
        finished = {}
        while len(finished) < len(names):
            for n in names:
                if n in finished:
                    continue
                t0 = time.time()
                i, x0 = next(gens[n])
                sync(self.dev)
                timers[n] += time.time() - t0
                if i == 0:
                    finished[n] = x0
                    yield done(n, x0, timers[n])
                elif (steps - i) % every == 0:
                    yield {"type": "progress", "model": n, "step": steps - i, "of": steps,
                           "png": png_b64(to_u8(x0[0]))}

    @torch.no_grad()
    def diversity(self, req: dict):
        clean, cor, mask = self.tensors(req["image"], req["mask"])
        if float(mask.mean()) == 0:
            yield {"type": "error", "message": "Draw a mask first: nothing is hidden."}
            return
        steps = int(np.clip(int(req.get("steps", 50)), 10, self.cfg.T))
        n = int(np.clip(int(req.get("n", 4)), 2, 8))
        base = int(req.get("seed", 0))
        cors, masks = cor.repeat(n, 1, 1, 1), mask.repeat(n, 1, 1, 1)
        g = torch.Generator(device=self.dev).manual_seed(1000 + base)
        t0 = time.time()
        out = self.diff.sample(self.models["ddpm"], cors, masks, steps=steps, generator=g)
        sync(self.dev)
        ps = psnr_hole(out, clean.repeat(n, 1, 1, 1), masks)
        unet = composite(self.models["unet"](torch.cat([cor, mask], 1)), cor, mask)
        avg = composite(out.mean(0, keepdim=True), cor, mask)
        yield {"type": "diversity", "seconds": round(time.time() - t0, 2), "steps": steps,
               "samples": [{"png": png_b64(to_u8(out[k])), "psnr": round(float(ps[k]), 2)} for k in range(n)],
               "unet": {"png": png_b64(to_u8(unet[0])),
                        "psnr": round(float(psnr_hole(unet, clean, mask)[0]), 2)},
               "average": {"png": png_b64(to_u8(avg[0])),
                           "psnr": round(float(psnr_hole(avg, clean, mask)[0]), 2)},
               "spread": round(float(((out - out.mean(0, keepdim=True)) ** 2 * masks).sum()
                                     / (masks.sum() * 3)) ** 0.5, 4)}

    def sampler(self, name, cor, mask, frac, steps, seed):
        """Same ancestral sampler as GaussianDiffusion.sample, but yields (i, composited x0-estimate)."""
        d, model, dev = self.diff, self.models[name], self.dev
        ts = np.unique(np.linspace(0, d.T - 1, steps).round().astype(int)) if steps < d.T else np.arange(d.T)
        sch = Schedule(d.betas, ts)
        g = torch.Generator(device=dev).manual_seed(seed)  # identical start noise for both DDPMs
        x = torch.randn(cor.shape, device=dev, generator=g)
        for i in reversed(range(len(ts))):
            t = torch.full((1,), int(ts[i]), device=dev, dtype=torch.long)
            eps = model(torch.cat([x, cor, mask], 1), t, frac)
            x0 = ((x - float(sch.sqrt_1m_ab[i]) * eps) / float(sch.sqrt_ab[i])).clamp(-1, 1)
            mean = float(sch.post_c1[i]) * x0 + float(sch.post_c2[i]) * x
            if i > 0:
                x = mean + float(np.sqrt(sch.post_var[i])) * torch.randn(x.shape, device=dev, generator=g)
                yield i, composite(x0, cor, mask)
            else:
                yield 0, composite(mean, cor, mask)

    def mask(self, req: dict):
        rng = np.random.default_rng(int(req.get("seed", 0)))
        m = make_mask(req.get("kind", "rect"), self.size, float(req.get("level", 0.2)), rng)
        return {"mask": "".join("1" if v > 0.5 else "0" for v in np.asarray(m).reshape(-1))}


# ---------------------------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------------------------
def sync(dev):
    if dev == "mps":
        torch.mps.synchronize()
    elif dev == "cuda":
        torch.cuda.synchronize()


def to_u8(x: torch.Tensor) -> np.ndarray:
    return ((x.clamp(-1, 1) + 1) * 127.5).round().byte().permute(1, 2, 0).cpu().numpy()


def png_b64(arr: np.ndarray) -> str:
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


def decode_png(data_url: str, size: int) -> np.ndarray:
    raw = base64.b64decode(data_url.split(",", 1)[-1])
    if len(raw) > 5_000_000:
        raise ValueError("image too large")
    im = Image.open(io.BytesIO(raw)).convert("RGB")
    if im.size != (size, size):
        s = min(im.size)
        l, t = (im.width - s) // 2, (im.height - s) // 2
        im = im.crop((l, t, l + s, t + s)).resize((size, size), Image.BICUBIC)
    return np.asarray(im, dtype=np.uint8)


def load_results():
    """Headline table for the Results tab, read from the committed CSVs."""
    base = os.path.join(REPO, "results", "full-500")
    rows = {}
    try:
        with open(os.path.join(base, "summary.csv")) as f:
            for r in csv.DictReader(f):
                d = rows.setdefault(r["model"], {"psnr": [], "ssim": [], "lpips": [], "fid": []})
                d["psnr"].append(float(r["psnr_hole"]))
                d["ssim"].append(float(r["ssim_hole"]))
                d["lpips"].append(float(r["lpips_hole"]))
        with open(os.path.join(base, "fid_summary.csv")) as f:
            for r in csv.DictReader(f):
                rows[r["model"]]["fid"].append(float(r["fid"]))
    except (OSError, KeyError):
        return {"table": [], "figures": []}
    table = [{"model": LABELS.get(k, k), **{m: round(float(np.mean(v)), 4) for m, v in d.items() if v}}
             for k, d in rows.items()]
    figs = sorted(f for f in os.listdir(FIGURES) if f.endswith(".png")) if os.path.isdir(FIGURES) else []
    return {"table": table, "figures": figs}


# ---------------------------------------------------------------------------------------------
# HTTP
# ---------------------------------------------------------------------------------------------
def make_handler(engine: Engine, results: dict):
    class H(BaseHTTPRequestHandler):
        def log_message(self, fmt, *a):
            pass

        def _send(self, code, body: bytes, ctype: str):
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def _json(self, obj, code=200):
            self._send(code, json.dumps(obj).encode(), "application/json")

        def _file(self, base, rel, ctype):
            path = os.path.realpath(os.path.join(base, rel))
            if not path.startswith(os.path.realpath(base) + os.sep) or not os.path.isfile(path):
                return self._send(404, b"not found", "text/plain")
            with open(path, "rb") as f:
                self._send(200, f.read(), ctype)

        def do_GET(self):
            p = self.path.split("?", 1)[0]
            if p in ("/", "/index.html"):
                return self._file(STATIC, "index.html", "text/html; charset=utf-8")
            if p == "/api/info":
                return self._json(engine.info())
            if p == "/api/results":
                return self._json(results)
            if p.startswith("/figures/"):
                return self._file(FIGURES, p[len("/figures/"):], "image/png")
            if p.startswith("/docs/") and p.endswith(".png"):
                return self._file(DOCS, p[len("/docs/"):], "image/png")
            if p.startswith("/static/"):
                rel = p[len("/static/"):]
                ctype = {"js": "text/javascript", "css": "text/css"}.get(rel.rsplit(".", 1)[-1], "application/octet-stream")
                return self._file(STATIC, rel, ctype)
            self._send(404, b"not found", "text/plain")

        def do_POST(self):
            n = int(self.headers.get("Content-Length", 0))
            if n > 6_000_000:
                return self._json({"error": "request too large"}, 413)
            try:
                req = json.loads(self.rfile.read(n) or b"{}")
            except json.JSONDecodeError:
                return self._json({"error": "bad json"}, 400)
            if self.path == "/api/mask":
                return self._json(engine.mask(req))
            if self.path in ("/api/run", "/api/diversity"):
                self.send_response(200)
                self.send_header("Content-Type", "application/x-ndjson")
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                gen = engine.run if self.path == "/api/run" else engine.diversity
                with engine.lock:
                    try:
                        for ev in gen(req):
                            self.wfile.write((json.dumps(ev) + "\n").encode())
                            self.wfile.flush()
                    except (BrokenPipeError, ConnectionResetError):
                        return
                    except Exception as e:  # report, don't crash the demo
                        self.wfile.write((json.dumps({"type": "error", "message": str(e)}) + "\n").encode())
                return
            self._json({"error": "unknown endpoint"}, 404)

    return H


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", default="runs/full", help="folder with <model>/ckpt.pt")
    ap.add_argument("--root", default="data", help="folder with celeba{size}_test.npy")
    ap.add_argument("--port", type=int, default=8600)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--gallery", type=int, default=24, help="number of test faces to offer")
    args = ap.parse_args(argv)
    dev = args.device
    if dev == "auto":
        dev = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    print(f"loading models from {args.runs} on {dev} ...", flush=True)
    engine = Engine(args.runs, args.root, dev, args.gallery)
    srv = ThreadingHTTPServer(("127.0.0.1", args.port), make_handler(engine, load_results()))
    print(f"ready: http://127.0.0.1:{args.port}", flush=True)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
