"""
Web front end: small-vehicle detection in drone imagery (full-frame vs tiled inference).

Run locally:
    pip install -r requirements.txt
    python app/app.py                 # then open http://127.0.0.1:7860

The model weights are read from weights/visdrone_ft_best.pt (VisDrone fine-tuned YOLOv8s).
Set the environment variable WEIGHTS to use another file.
"""
import os
import sys
from pathlib import Path

os.environ.setdefault("GRADIO_ANALYTICS_ENABLED", "False")

import cv2
import gradio as gr
import pandas as pd
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from tiled_inference import count_by_class, detect, draw  # noqa: E402

WEIGHTS = os.environ.get("WEIGHTS", str(ROOT / "weights" / "visdrone_ft_best.pt"))
if not Path(WEIGHTS).exists():                 # no silent fallback to a model that was not trained on VisDrone
    raise FileNotFoundError(f"Model weights not found: {WEIGHTS}. Put visdrone_ft_best.pt into the weights/ folder "
                            "(see weights/README.md) or set the WEIGHTS environment variable.")
MODEL = YOLO(WEIGHTS)
MODEL_INFO = f"Model: `{Path(WEIGHTS).name}` · classes: {', '.join(MODEL.names.values())}"
EXAMPLES = sorted(str(p) for p in (ROOT / "app" / "examples").glob("*.jpg"))

MODES = {"Tiled inference (640-px tiles)": ("tiled", None),
         "Full-frame, native resolution": ("full", "native"),
         "Full-frame, 1280 px": ("full", 1280),
         "Full-frame, 640 px (downscaled)": ("full", 640)}
MERGES = {"Greedy NMM-IoS (SAHI default)": "nmm_ios", "IoU-NMS": "nms_iou", "IoS-NMS": "nms_ios", "No merging": "none"}


def run(image_rgb, mode_label, overlap, merge_label, conf, show_tiles):
    if image_rgb is None:
        raise gr.Error("Please upload a drone image first.")
    img = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2BGR)
    mode, size = MODES[mode_label]
    res = detect(MODEL, img, mode=mode, imgsz=size or 1280, tile=640, overlap=overlap / 100,
                 conf=conf, merge_method=MERGES[merge_label])
    vis = cv2.cvtColor(draw(img, res, MODEL.names, show_tiles=show_tiles), cv2.COLOR_BGR2RGB)
    counts = count_by_class(res, MODEL.names)
    table = pd.DataFrame({"class": list(counts), "vehicles": list(counts.values())})
    summary = (f"**{len(res['boxes'])} vehicles detected** · {len(res['tiles'])} "
               f"{'tiles' if len(res['tiles']) > 1 else 'pass'} · {res['ms']:.0f} ms · image {img.shape[1]}×{img.shape[0]} px\n\n"
               f"{MODEL_INFO}")
    return vis, summary, table


with gr.Blocks(title="Small-Vehicle Detection in Drone Imagery") as demo:
    gr.Markdown("# Small-Vehicle Detection in Drone Imagery\n"
                "Compare **full-frame** and **tiled** inference with a VisDrone fine-tuned YOLOv8s. "
                "Upload a drone image, choose the inference mode and merging rule, and press **Detect**.")
    with gr.Row():
        with gr.Column(scale=1):
            inp = gr.Image(label="Drone image", type="numpy")
            mode = gr.Radio(list(MODES), value=list(MODES)[0], label="Inference mode")
            overlap = gr.Slider(0, 40, value=20, step=5, label="Tile overlap (%)")
            merge_rule = gr.Dropdown(list(MERGES), value=list(MERGES)[0], label="Merging rule (tiled only)")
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

if __name__ == "__main__":
    demo.launch(server_name=os.environ.get("HOST", "127.0.0.1"), server_port=int(os.environ.get("PORT", 7860)))
