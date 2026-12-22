"""
Web front end: small-vehicle detection in drone imagery (full-frame vs tiled inference).
Hugging Face Space version (ZeroGPU) with an automatic CPU fallback.

* On Hugging Face ZeroGPU, a detection first tries the GPU (short 15-s reservation, so visitors without a
  Hugging Face account get several detections from their small daily GPU quota).
* If the GPU quota is used up (or no GPU is available), the same detection runs on the Space's CPU instead,
  so visitors are never blocked; it is only slower (a few seconds per image).
* Locally (no `spaces` package), everything simply runs on the available device.
* Set the Space variable USE_GPU=0 to run every detection on the CPU (never uses GPU quota).

Run locally:
    pip install -r requirements.txt
    python app/app.py                 # then open http://127.0.0.1:7860
"""
import os
import sys
from pathlib import Path

os.environ.setdefault("GRADIO_ANALYTICS_ENABLED", "False")

import cv2
import gradio as gr
import pandas as pd
from ultralytics import YOLO

try:                                   # present on Hugging Face Spaces (ZeroGPU); absent locally
    import spaces
    ON_ZEROGPU = True
except ImportError:
    spaces, ON_ZEROGPU = None, False
# USE_GPU=0 (Space settings -> Variables) runs every detection on the CPU: no GPU quota is ever used,
# so visitors never see a sign-up / quota message; detections take a few seconds instead of under one.
USE_GPU = os.environ.get("USE_GPU", "1") != "0"

ROOT = Path(__file__).resolve().parent
for cand in (ROOT, ROOT.parent):       # works as app.py in the Space root or as app/app.py in the GitHub repo
    if (cand / "src" / "tiled_inference.py").exists():
        ROOT = cand
        break
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))   # Space layout: tiled_inference.py next to app.py
from tiled_inference import count_by_class, detect, draw  # noqa: E402

WEIGHTS = os.environ.get("WEIGHTS", str(ROOT / "weights" / "visdrone_ft_best.pt"))
if not Path(WEIGHTS).exists():         # no silent fallback to a model that was not trained on VisDrone
    raise FileNotFoundError(f"Model weights not found: {WEIGHTS}. Put visdrone_ft_best.pt into the weights/ folder "
                            "(see weights/README.md) or set the WEIGHTS environment variable.")
MODEL_CPU = YOLO(WEIGHTS)              # separate model objects, so the GPU and CPU paths never share a device setting
MODEL_GPU = YOLO(WEIGHTS)
NAMES = MODEL_CPU.names
MODEL_INFO = f"Model: `{Path(WEIGHTS).name}` · classes: {', '.join(NAMES.values())}"
EXAMPLES = sorted(str(p) for p in (ROOT / "app" / "examples").glob("*.jpg")) + \
           sorted(str(p) for p in (ROOT / "examples").glob("*.jpg"))

MODES = {"Tiled inference (640-px tiles)": ("tiled", None),
         "Full-frame, native resolution": ("full", "native"),
         "Full-frame, 1280 px": ("full", 1280),
         "Full-frame, 640 px (downscaled)": ("full", 640)}
MERGES = {"Greedy NMM-IoS (SAHI default)": "nmm_ios", "IoU-NMS": "nms_iou", "IoS-NMS": "nms_ios", "No merging": "none"}


def _detect(model, img, mode, size, overlap, merge, conf, device):
    return detect(model, img, mode=mode, imgsz=size or 1280, tile=640, overlap=overlap / 100,
                  conf=conf, merge_method=merge, device=device)


def _detect_cpu(img, mode, size, overlap, merge, conf):
    return _detect(MODEL_CPU, img, mode, size, overlap, merge, conf, "cpu")


if ON_ZEROGPU:
    @spaces.GPU(duration=15)           # reserve the GPU for at most 15 s per detection (default would be 60 s)
    def _detect_gpu(img, mode, size, overlap, merge, conf):
        return _detect(MODEL_GPU, img, mode, size, overlap, merge, conf, 0)
else:
    def _detect_gpu(img, mode, size, overlap, merge, conf):
        import torch
        return _detect(MODEL_GPU, img, mode, size, overlap, merge, conf, 0 if torch.cuda.is_available() else "cpu")


def run(image_rgb, mode_label, overlap, merge_label, conf, show_tiles):
    if image_rgb is None:
        raise gr.Error("Please upload a drone image first.")
    img = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2BGR)
    mode, size = MODES[mode_label]
    args = (img, mode, size, overlap, MERGES[merge_label], conf)
    if not USE_GPU:
        res, hw = _detect_cpu(*args), "CPU"
    else:
        try:
            res = _detect_gpu(*args)
            import torch
            hw = "GPU" if (ON_ZEROGPU or torch.cuda.is_available()) else "CPU"
        except Exception:              # e.g. ZeroGPU daily quota used up, or no GPU free: run on the CPU instead
            res, hw = _detect_cpu(*args), "CPU (GPU quota used up - slower, same results)"
    vis = cv2.cvtColor(draw(img, res, NAMES, show_tiles=show_tiles), cv2.COLOR_BGR2RGB)
    counts = count_by_class(res, NAMES)
    table = pd.DataFrame({"class": list(counts), "vehicles": list(counts.values())})
    summary = (f"**{len(res['boxes'])} vehicles detected** · {len(res['tiles'])} "
               f"{'tiles' if len(res['tiles']) > 1 else 'pass'} · {res['ms']:.0f} ms on {hw} · "
               f"image {img.shape[1]}×{img.shape[0]} px\n\n{MODEL_INFO}")
    return vis, summary, table


with gr.Blocks(title="Small-Vehicle Detection in Drone Imagery") as demo:
    gr.Markdown("# Small-Vehicle Detection in Drone Imagery\n"
                "Compare **full-frame** and **tiled** inference with a VisDrone fine-tuned YOLOv8s. "
                "Upload a drone image, choose the inference mode and merging rule, and press **Detect**. "
                + ("No account is needed. Detections run on the CPU and usually take a few seconds or less."
                   if not USE_GPU else
                   "No account is needed: if the free GPU time is used up, the detection runs on the CPU (a few seconds)."))
    with gr.Row():
        with gr.Column(scale=1):
            inp = gr.Image(label="Drone image", type="numpy")
            mode = gr.Radio(list(MODES), value=list(MODES)[0], label="Inference mode")
            overlap = gr.Slider(0, 40, value=20, step=5, label="Tile overlap (%)")
            merge_rule = gr.Dropdown(list(MERGES), value=list(MERGES)[0], label="Merging rule")
            conf = gr.Slider(0.05, 0.9, value=0.25, step=0.05, label="Confidence threshold")
            show_tiles = gr.Checkbox(value=True, label="Show tile grid")
            btn = gr.Button("Detect", variant="primary")
        with gr.Column(scale=2):
            out_img = gr.Image(label="Detections")
            out_txt = gr.Markdown()
            out_tab = gr.Dataframe(label="Vehicles per class", interactive=False)
    if EXAMPLES:
        gr.Examples(EXAMPLES, inputs=inp)
    btn.click(run, [inp, mode, overlap, merge_rule, conf, show_tiles], [out_img, out_txt, out_tab])

    def _tiled_controls(mode_label):   # tile settings only apply to tiled inference: hide them in full-frame modes
        tiled = MODES[mode_label][0] == "tiled"
        return gr.update(visible=tiled), gr.update(visible=tiled), gr.update(visible=tiled)
    mode.change(_tiled_controls, mode, [overlap, merge_rule, show_tiles])

if __name__ == "__main__":
    if ON_ZEROGPU:
        demo.launch()
    else:
        demo.launch(server_name=os.environ.get("HOST", "127.0.0.1"), server_port=int(os.environ.get("PORT", 7860)))
