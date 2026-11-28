"""Live demo: hide part of a face and let every model fill it in, side by side.

Uses whatever trained checkpoints are in --runs (each model in <runs>/<name>/ckpt.pt), so the
same command works for the small local runs and for the final Zaratan checkpoints.

  # test-set faces (CelebA arrays from scripts/prepare_celeba.py)
  python scripts/demo.py --runs runs/full --root data --index 3 17 42 --mask rect --level 0.4
  # your own photo (centre-cropped and resized; works best on a frontal, centred face)
  python scripts/demo.py --runs runs/full --image me.jpg --mask irregular --level 0.2

Writes a PNG grid (original | masked | mean fill | U-Net | DDPM | severity DDPM) with the hole-only
PSNR under each panel, and prints how long each model took.
"""
from __future__ import annotations

import argparse
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from inpaint.data import corrupt, to_tensor  # noqa: E402
from inpaint.diffusion import GaussianDiffusion  # noqa: E402
from inpaint.evaluate import composite, mean_fill  # noqa: E402
from inpaint.masks import make_mask  # noqa: E402
from inpaint.metrics import psnr_hole  # noqa: E402
from inpaint.models import MODEL_NAMES, build_model  # noqa: E402

LABELS = {"unet": "U-Net", "ddpm": "DDPM", "ddpm_sev": "Severity DDPM"}


def pick_device(name: str) -> str:
    if name != "auto":
        return name
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def load(runs: str, name: str, dev: str):
    ck = torch.load(os.path.join(runs, name, "ckpt.pt"), map_location="cpu", weights_only=True)
    a = argparse.Namespace(**ck["args"])
    a.mults, a.attn_res = tuple(a.mults), tuple(a.attn_res)
    model = build_model(name, a)
    model.load_state_dict(ck["ema"])
    return model.to(dev).eval(), a, ck["step"]


def load_photo(path: str, size: int) -> np.ndarray:
    from PIL import Image
    im = Image.open(path).convert("RGB")
    s = min(im.size)
    left, top = (im.width - s) // 2, (im.height - s) // 2
    im = im.crop((left, top, left + s, top + s)).resize((size, size), Image.BICUBIC)
    return np.asarray(im, dtype=np.uint8)


def to_img(x: torch.Tensor) -> np.ndarray:
    return ((x.clamp(-1, 1) + 1) / 2).permute(1, 2, 0).cpu().numpy()


@torch.no_grad()
def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", required=True, help="folder with <model>/ckpt.pt")
    ap.add_argument("--root", default="data", help="folder with celeba{size}_test.npy")
    ap.add_argument("--index", type=int, nargs="+", default=[0, 1, 2], help="test-set image indices")
    ap.add_argument("--image", nargs="+", help="your own image file(s) instead of test images")
    ap.add_argument("--mask", choices=["rect", "irregular"], default="rect")
    ap.add_argument("--level", type=float, default=0.4, help="fraction of the image to hide (0.1-0.4 seen in training)")
    ap.add_argument("--steps", type=int, default=None, help="sampling steps (default: 250, or the run's own setting)")
    ap.add_argument("--seed", type=int, default=0, help="changes the masks and the diffusion noise")
    ap.add_argument("--models", nargs="+", default=list(MODEL_NAMES))
    ap.add_argument("--device", default="auto")
    ap.add_argument("--out", default="demo.png")
    args = ap.parse_args(argv)
    dev = pick_device(args.device)

    models, cfg = {}, None
    for n in args.models:
        models[n], cfg, step = load(args.runs, n, dev)
        print(f"loaded {LABELS[n]:<14} {step} training steps  ({cfg.size}x{cfg.size})")
    size = cfg.size
    steps = args.steps or getattr(cfg, "sample_steps", 250)

    if args.image:
        imgs, names = [load_photo(p, size) for p in args.image], [os.path.basename(p) for p in args.image]
    else:
        test = np.load(os.path.join(args.root, f"celeba{size}_test.npy"), mmap_mode="r")
        imgs, names = [np.array(test[i]) for i in args.index], [f"test #{i}" for i in args.index]

    rng = np.random.default_rng(args.seed)
    clean = torch.stack([to_tensor(im) for im in imgs]).to(dev)
    mask = torch.stack([torch.from_numpy(make_mask(args.mask, size, args.level, rng)).float()[None]
                        for _ in imgs]).to(dev)  # 1 = missing
    cor = corrupt(clean, mask)

    outs, times = {"mean fill": mean_fill(cor, mask)}, {}
    diff = GaussianDiffusion(cfg.T, getattr(cfg, "schedule", "linear"))
    for n, m in models.items():
        t1 = torch.zeros(len(imgs), dtype=torch.long, device=dev)  # warm-up so timings are fair
        if n == "unet":
            m(torch.cat([cor, mask], 1))
        else:
            m(torch.cat([cor, cor, mask], 1), t1, mask.mean((1, 2, 3)) if n == "ddpm_sev" else None)
        if dev == "mps":
            torch.mps.synchronize()
        t0 = time.time()
        if n == "unet":
            outs[LABELS[n]] = composite(m(torch.cat([cor, mask], 1)), cor, mask)
        else:
            g = torch.Generator(device=dev).manual_seed(args.seed)  # same start noise for both DDPMs
            frac = mask.mean((1, 2, 3)) if n == "ddpm_sev" else None
            outs[LABELS[n]] = diff.sample(m, cor, mask, frac=frac, steps=steps, generator=g)
        if dev == "mps":
            torch.mps.synchronize()
        times[LABELS[n]] = time.time() - t0

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    cols = ["original", "masked input"] + list(outs)
    shown = cor + mask * torch.tensor([1.0, -1.0, 1.0], device=dev)[:, None, None]  # hole drawn magenta
    fig, axes = plt.subplots(len(imgs), len(cols), figsize=(2.1 * len(cols), 2.35 * len(imgs)), squeeze=False)
    for r in range(len(imgs)):
        panels = [clean[r], shown[r]] + [o[r] for o in outs.values()]
        for c, (title, p) in enumerate(zip(cols, panels)):
            ax = axes[r, c]
            ax.imshow(to_img(p), interpolation="nearest")
            ax.set_xticks([]), ax.set_yticks([])
            if r == 0:
                ax.set_title(title, fontsize=11)
            if c == 0:
                ax.set_ylabel(names[r], fontsize=9)
            if c >= 2:
                v = float(psnr_hole(p[None], clean[r:r + 1], mask[r:r + 1]).item())
                ax.set_xlabel(f"hole PSNR {v:.1f} dB", fontsize=9)
    fig.suptitle(f"{args.mask} mask, {int(args.level * 100)}% hidden · {size}x{size} · {steps} sampling steps",
                 fontsize=12)
    fig.tight_layout()
    fig.savefig(args.out, dpi=150)
    print("time per batch:", ", ".join(f"{k} {v:.2f}s" for k, v in times.items()))
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
