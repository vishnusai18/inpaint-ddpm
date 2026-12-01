"""Streamlit version of the web demo: hide part of a face and watch every model fill it in, live.

    pip install -r webdemo/requirements-streamlit.txt
    streamlit run webdemo/streamlit_app.py -- --runs runs/full --root data

Reuses the model engine from webdemo/server.py unchanged, so both demos produce identical outputs.
The brush needs `streamlit-drawable-canvas`; without it the app falls back to random and rectangle masks.
"""
from __future__ import annotations

import argparse
import base64
import inspect
import io
import os
import sys

import numpy as np
import pandas as pd
import streamlit as st
import torch
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
if REPO not in sys.path:
    sys.path.insert(0, REPO)

from inpaint.masks import LEVELS  # noqa: E402
from webdemo.server import DOCS, FIGURES, LABELS, Engine, decode_png, load_results, png_b64  # noqa: E402

try:
    from streamlit_drawable_canvas import st_canvas
    CANVAS_ERROR = None
except Exception as e:  # not installed, or incompatible with this Streamlit version
    st_canvas, CANVAS_ERROR = None, f"{type(e).__name__}: {e}"

CANVAS_PX = 320   # on-screen size of the drawing canvas
SHOW_PX = 192     # on-screen size of each result tile
BRUSH_HEX, BRUSH_RGB = "#ff00ff", np.array([255, 0, 255])  # a colour that never occurs in a face


# ---------------------------------------------------------------------------------------------
# setup
# ---------------------------------------------------------------------------------------------
def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="runs/full", help="folder with <model>/ckpt.pt")
    ap.add_argument("--root", default="data", help="folder with celeba{size}_test.npy")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--gallery", type=int, default=24, help="number of test faces to offer")
    args, _ = ap.parse_known_args(sys.argv[1:])
    if args.device == "auto":
        args.device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    return args


@st.cache_resource(show_spinner="Loading the three trained models ...")
def get_engine(runs: str, root: str, device: str, gallery: int) -> Engine:
    return Engine(runs, root, device, gallery)


@st.cache_data
def get_results() -> dict:
    return load_results()


# ---------------------------------------------------------------------------------------------
# image helpers
# ---------------------------------------------------------------------------------------------
def big(img: np.ndarray | str, px: int = SHOW_PX) -> Image.Image:
    """Upscale a small image (array or PNG data URL) with nearest-neighbour so pixels stay crisp."""
    if isinstance(img, str):
        img = np.asarray(Image.open(io.BytesIO(base64.b64decode(img.split(",", 1)[-1]))).convert("RGB"))
    return Image.fromarray(img).resize((px, px), Image.NEAREST)


def masked_view(img: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """What the models see: hidden pixels are mid-grey (zero in [-1, 1])."""
    m = mask[..., None]
    return (img * (1 - m) + 127.5 * m).round().astype(np.uint8)


def mask_bits(mask: np.ndarray) -> str:
    return "".join("1" if v > 0.5 else "0" for v in mask.reshape(-1))


def canvas_to_mask(data: np.ndarray | None, size: int) -> np.ndarray:
    """Downsample the canvas strokes to the model grid: a pixel is hidden if half its cell is painted.

    Strokes are found by their colour, so this works whether or not the component bakes the background
    image into `image_data` (that differs between versions)."""
    if data is None:
        return np.zeros((size, size), np.float32)
    d = np.asarray(data).astype(np.int16)
    alpha = ((d[..., 3] > 0) & (np.abs(d[..., :3] - BRUSH_RGB).max(-1) < 60)).astype(np.float32)
    s = alpha.shape[0] // size
    alpha = alpha[: s * size, : s * size].reshape(size, s, size, s).mean((1, 3))
    return (alpha >= 0.5).astype(np.float32)


# ---------------------------------------------------------------------------------------------
# state
# ---------------------------------------------------------------------------------------------
def init_state(engine: Engine):
    ss = st.session_state
    if "img" not in ss:
        idx, png = engine.gallery[0]
        ss.img = decode_png(png, engine.size)
        ss.img_label = f"test face #{idx}"
        ss.base_mask = np.zeros((engine.size, engine.size), np.float32)
        ss.canvas_ver = 0
        ss.mask_seed = 0
        ss.outputs = {}       # model -> {"png", "psnr", "seconds"}
        ss.run_info = None
        ss.diversity = None


def new_image(img: np.ndarray, label: str):
    ss = st.session_state
    ss.img, ss.img_label = img, label
    ss.outputs, ss.run_info, ss.diversity = {}, None, None


def clear_mask():
    ss = st.session_state
    ss.base_mask = np.zeros_like(ss.base_mask)
    ss.canvas_ver += 1  # a new canvas key wipes the strokes


# ---------------------------------------------------------------------------------------------
# UI pieces
# ---------------------------------------------------------------------------------------------
def sidebar(engine: Engine):
    st.sidebar.header("Sampling")
    steps = st.sidebar.slider("DDPM sampling steps", 10, engine.cfg.T, min(100, engine.cfg.T), step=10,
                              help=f"The models were trained with T={engine.cfg.T}; the test-set numbers used 250.")
    seed = st.sidebar.number_input("Seed", 0, 10_000, 0, help="Same seed = same starting noise for both DDPMs.")
    st.sidebar.header("Probe the severity model")
    lie = st.sidebar.checkbox("Tell it a wrong hole size",
                              help="The severity DDPM is normally told the true missing fraction. "
                                   "Override it to see whether the model actually uses that number.")
    told = st.sidebar.slider("Missing fraction told to the model", 0.0, 0.8, 0.2, 0.01, disabled=not lie)
    st.sidebar.divider()
    trained = ", ".join(f"{LABELS[k]} {v // 1000}k" for k, v in engine.steps_trained.items())
    st.sidebar.caption(f"Device: **{engine.dev}** · images {engine.size}x{engine.size}  \nTrained steps: {trained}")
    return int(steps), int(seed), (told if lie else None)


def pick_image(engine: Engine):
    st.subheader("1 · Pick a face")
    src = st.radio("Source", ["Test face", "Upload a photo"], horizontal=True, label_visibility="collapsed")
    if src == "Test face":
        n = len(engine.gallery)

        def random_face():
            st.session_state.gallery_slider = int(np.random.default_rng().integers(n))

        c1, c2 = st.columns([3, 1])
        c2.button("Random face", on_click=random_face, width="stretch")
        k = c1.slider("Test face", 0, n - 1, key="gallery_slider")
        if k != st.session_state.get("gallery_k", 0) or st.session_state.img_label.startswith("upload"):
            st.session_state.gallery_k = k
            idx, png = engine.gallery[k]
            new_image(decode_png(png, engine.size), f"test face #{idx}")
    else:
        up = st.file_uploader("Face photo (centre-cropped and resized)", type=["png", "jpg", "jpeg", "webp"])
        if up is not None and st.session_state.img_label != f"upload: {up.name}":
            try:
                new_image(decode_png(base64.b64encode(up.getvalue()).decode(), engine.size), f"upload: {up.name}")
            except Exception as e:  # unreadable or too large
                st.error(f"Could not read that image: {e}")


def mask_tools(engine: Engine) -> np.ndarray:
    ss = st.session_state
    st.subheader("2 · Hide part of it")
    c1, c2, c3 = st.columns(3)
    level = c1.select_slider("Hole size", options=list(LEVELS), value=0.2, format_func=lambda v: f"{v:.0%}")
    if c2.button("Random box", width="stretch"):
        ss.mask_seed += 1
        ss.base_mask = np.maximum(ss.base_mask, mask_from_engine(engine, "rect", level))
    if c3.button("Random strokes", width="stretch"):
        ss.mask_seed += 1
        ss.base_mask = np.maximum(ss.base_mask, mask_from_engine(engine, "irregular", level))

    drawn = np.zeros_like(ss.base_mask)
    if st_canvas is not None:
        brush = st.slider("Brush size", 4, 40, 16)
        try:
            kw = dict(
                fill_color="rgba(0,0,0,0)", stroke_width=brush, stroke_color=BRUSH_HEX,
                background_image=big(masked_view(ss.img, ss.base_mask), CANVAS_PX),
                height=CANVAS_PX, width=CANVAS_PX, drawing_mode="freedraw",
                key=f"canvas-{ss.canvas_ver}-{ss.img_label}",
                display_toolbar=True, return_image_data=True,  # old / new versions of the component
            )
            accepted = inspect.signature(st_canvas).parameters
            res = st_canvas(**{k: v for k, v in kw.items() if k in accepted})
            drawn = canvas_to_mask(res.image_data, engine.size)
        except Exception as e:  # canvas component incompatible with this Streamlit version
            st.warning(f"Brush unavailable ({type(e).__name__}); use the box tools instead.")
            rect_tool(engine)
    else:
        st.info("Brush unavailable: install a working `streamlit-drawable-canvas` to paint the mask. "
                "Use the box buttons or the rectangle tool below.")
        if CANVAS_ERROR and "ModuleNotFound" not in CANVAS_ERROR:
            st.caption(CANVAS_ERROR)
        rect_tool(engine)

    mask = np.maximum(ss.base_mask, drawn)
    c1, c2 = st.columns([3, 1])
    c1.caption(f"Hidden: **{mask.mean():.1%}** of the image")
    c2.button("Clear mask", on_click=clear_mask, width="stretch")
    return mask


def mask_from_engine(engine: Engine, kind: str, level: float) -> np.ndarray:
    bits = engine.mask({"kind": kind, "level": level, "seed": st.session_state.mask_seed})["mask"]
    return (np.frombuffer(bits.encode(), np.uint8) - ord("0")).reshape(engine.size, engine.size).astype(np.float32)


def rect_tool(engine: Engine):
    s = engine.size
    with st.expander("Add a rectangle", expanded=st_canvas is None):
        x0, x1 = st.slider("Columns", 0, s, (s // 4, s // 2))
        y0, y1 = st.slider("Rows", 0, s, (s // 4, s // 2))
        if st.button("Add rectangle"):
            st.session_state.base_mask[y0:y1, x0:x1] = 1.0
        st.image(big(masked_view(st.session_state.img, st.session_state.base_mask), CANVAS_PX // 2))


def caption(model: str, out: dict | None) -> str:
    if not out:
        return LABELS[model]
    return f"{LABELS[model]} · {out['psnr']:.2f} dB · {out['seconds']:.2f} s"


# ---------------------------------------------------------------------------------------------
# tabs
# ---------------------------------------------------------------------------------------------
def live_tab(engine: Engine, steps: int, seed: int, told):
    left, right = st.columns([1, 1.6], gap="large")
    with left:
        pick_image(engine)
        mask = mask_tools(engine)
        st.session_state._last_mask = mask
        go =st.button("Fill the hole", type="primary", width="stretch")

    ss = st.session_state
    with right:
        st.subheader("3 · Every model fills it in")
        st.caption(f"{ss.img_label}. PSNR is measured on the hidden pixels only (higher = closer to the original).")
        r1 = st.columns(3)
        r1[0].image(big(ss.img), caption="Original")
        r1[1].image(big(masked_view(ss.img, mask)), caption=f"Masked ({mask.mean():.0%} hidden)")
        slots = {"mean_fill": r1[2].empty()}
        r2 = st.columns(3)
        slots.update(unet=r2[0].empty(), ddpm=r2[1].empty(), ddpm_sev=r2[2].empty())
        status = st.empty()

        for k, slot in slots.items():
            out = ss.outputs.get(k)
            if out:
                slot.image(big(out["png"]), caption=caption(k, out))
            else:
                slot.image(big(np.full((engine.size, engine.size, 3), 235, np.uint8)), caption=LABELS[k])
        if ss.run_info:
            status.caption(ss.run_info)

        if go:
            run(engine, mask, steps, seed, told, slots, status)


def run(engine, mask, steps, seed, told, slots, status):
    ss = st.session_state
    req = {"image": png_b64(ss.img), "mask": mask_bits(mask), "steps": steps, "seed": seed,
           "told_fraction": told}
    ss.outputs, ss.run_info = {}, None
    bar = status.progress(0.0, text="Waiting for the GPU ...")
    with engine.lock:  # one generation at a time across all browser sessions
        try:
            for ev in engine.run(req):
                t = ev["type"]
                if t == "error":
                    status.error(ev["message"])
                    return
                if t == "start":
                    info = f"{ev['fraction']:.1%} hidden · {ev['steps']} DDPM steps"
                    if abs(ev["told"] - ev["fraction"]) > 1e-4:
                        info += f" · severity model told {ev['told']:.1%}"
                elif t == "progress":
                    slots[ev["model"]].image(big(ev["png"]), caption=f"{LABELS[ev['model']]} · step {ev['step']}/{ev['of']}")
                    if ev["model"] == "ddpm":
                        bar.progress(ev["step"] / ev["of"], text=f"Denoising: step {ev['step']} of {ev['of']}")
                elif t == "final":
                    out = {k: ev[k] for k in ("png", "psnr", "seconds")}
                    ss.outputs[ev["model"]] = out
                    slots[ev["model"]].image(big(out["png"]), caption=caption(ev["model"], out))
        except Exception as e:  # report, don't crash the app
            status.error(f"Generation failed: {e}")
            return
    ss.run_info = info
    status.caption(info)


def diversity_tab(engine: Engine, seed: int):
    ss = st.session_state
    st.markdown("A DDPM draws a **different plausible fill each time**. The U-Net gives one answer, close to "
                "the average of all of them. That average scores well on PSNR, but it is blurry. "
                "This is the perception-distortion trade-off from the results table.")
    mask = st.session_state.get("_last_mask")
    if mask is None or mask.mean() == 0:
        st.info("Hide part of a face on the **Live demo** tab first.")
        return
    c1, c2, c3 = st.columns([1, 1, 2])
    n = c1.slider("Samples", 2, 8, 4)
    steps = c2.slider("Steps", 10, min(250, engine.cfg.T), min(50, engine.cfg.T), step=10)
    c3.write("")
    if c3.button("Draw samples", type="primary"):
        req = {"image": png_b64(ss.img), "mask": mask_bits(mask), "steps": steps, "n": n, "seed": seed}
        with st.spinner(f"Sampling {n} fills with the DDPM ..."), engine.lock:
            ss.diversity = next(engine.diversity(req))
    d = ss.diversity
    if not d or d.get("type") != "diversity":
        return
    st.caption(f"{len(d['samples'])} samples · {d['steps']} steps · {d['seconds']} s · spread in the hole "
               f"(RMS around the mean): {d['spread']:.3f}")
    cols = st.columns(len(d["samples"]))
    for i, (c, smp) in enumerate(zip(cols, d["samples"])):
        c.image(big(smp["png"], 160), caption=f"Sample {i + 1} · {smp['psnr']:.2f} dB")
    c = st.columns(4)
    c[0].image(big(ss.img, 160), caption="Original")
    c[1].image(big(masked_view(ss.img, mask), 160), caption="Masked")
    c[2].image(big(d["unet"]["png"], 160), caption=f"U-Net · {d['unet']['psnr']:.2f} dB")
    c[3].image(big(d["average"]["png"], 160), caption=f"Average of samples · {d['average']['psnr']:.2f} dB")


def results_tab():
    res = get_results()
    st.subheader("Test-set results · CelebA 64x64 · 500 images x 6 conditions · 100k training steps")
    if res["table"]:
        df = pd.DataFrame(res["table"]).set_index("model")
        df.columns = [{"psnr": "PSNR (dB) ↑", "ssim": "SSIM ↑", "lpips": "LPIPS ↓", "fid": "FID ↓"}.get(c, c)
                      for c in df.columns]
        st.dataframe(df, width="stretch")
        st.caption("Averaged over rectangular and irregular masks at 10%, 20% and 40% missing. "
                   "PSNR/SSIM/LPIPS on the hole only; FID on the full image (500 images, so only "
                   "comparable within this table).")
    else:
        st.info("results/full-500 not found.")
    for f in res["figures"]:
        st.image(os.path.join(FIGURES, f), caption=f, width="stretch")


def how_tab():
    st.markdown("""
**1 · Corrupt.** A rectangular or irregular mask hides about 10%, 20% or 40% of a 64x64 face.

**2 · Fill.** Three models share the same U-Net backbone, so only the studied factor differs:
- **U-Net** sees the corrupted image and the mask and predicts the pixels directly, in one pass.
- **DDPM** starts from noise and removes it step by step, conditioned on the corrupted image and mask.
- **Severity DDPM** is the same, but is also told the fraction of missing pixels. That branch starts
  at zero, so it begins identical to the DDPM.

Every visible pixel is kept exactly; only the hole is generated.

**3 · Measure.** PSNR, SSIM and LPIPS on the hole only; FID on the full image.
""")
    arch = os.path.join(DOCS, "architecture.png")
    if os.path.isfile(arch):
        st.image(arch, width="stretch")


# ---------------------------------------------------------------------------------------------
def main():
    st.set_page_config(page_title="Face inpainting with diffusion", layout="wide")
    args = parse_args()
    st.title("Face inpainting: U-Net vs DDPM vs severity-aware DDPM")
    try:
        engine = get_engine(args.runs, args.root, args.device, args.gallery)
    except FileNotFoundError as e:
        st.error(f"Missing file: {e.filename}\n\nPass the checkpoint and data folders after `--`, e.g. "
                 "`streamlit run webdemo/streamlit_app.py -- --runs runs/full --root data`.")
        st.stop()
    init_state(engine)
    steps, seed, told = sidebar(engine)
    live, many, results, how = st.tabs(["Live demo", "Many possible answers", "Results", "How it works"])
    with live:
        live_tab(engine, steps, seed, told)
    with many:
        diversity_tab(engine, seed)
    with results:
        results_tab()
    with how:
        how_tab()


main()
