"""Gradio demo for crochet-engine (Hugging Face Space entry point).

Paste a crochet pattern -> stitch-count check, interactive 3D model, renders.
Second tab: score a pattern against a target image.

Run locally:  pip install gradio && python app.py
"""

from __future__ import annotations

import glob
import json
import os
import tempfile

import gradio as gr

from crochet_engine import build_model, compare_to_image
from crochet_engine.export import to_glb

# Hugging Face ZeroGPU Spaces refuse to start unless at least one function is
# decorated with @spaces.GPU.  The engine itself runs on the CPU, so only the
# image comparison (the heaviest, least frequent action) is decorated; building
# and rendering stay in the main CPU process and use no GPU quota.  Locally, or
# when the `spaces` package is missing, the decorator does nothing.
try:
    import spaces

    gpu_task = spaces.GPU(duration=60)
except Exception:  # noqa: BLE001 - package missing or not usable here
    def gpu_task(fn):
        return fn

HERE = os.path.dirname(os.path.abspath(__file__))
EXAMPLES = {os.path.basename(p)[:-4]: open(p).read()
            for p in sorted(glob.glob(os.path.join(HERE, "examples", "*.txt")))}
DEFAULT = "bear" if "bear" in EXAMPLES else next(iter(EXAMPLES), "")
MAX_CHARS = 20_000  # keep the public demo responsive


def _model(text: str):
    text = (text or "").strip()
    if not text:
        raise gr.Error("Paste a crochet pattern first.")
    if len(text) > MAX_CHARS:
        raise gr.Error(f"Pattern is too long for the demo (max {MAX_CHARS} characters).")
    try:
        return build_model(text)
    except Exception as e:  # noqa: BLE001
        raise gr.Error(f"Could not build the pattern: {e}")


def build(text: str, style: str, size: int):
    m = _model(text)
    rep = m.report()
    if rep["total_stitches"] == 0:
        raise gr.Error("No stitches were understood in this pattern. See the 'Pattern format' notes below.")
    glb_path = os.path.join(tempfile.mkdtemp(), "crochet.glb")
    with open(glb_path, "wb") as f:
        f.write(to_glb(m.mesh(style)))
    sheet = m.render_sheet(["front", "right", "top", "iso"], size=int(size), style=style, cols=2)
    errors, warnings = rep["errors"], rep["warnings"]
    status = ("### ✅ Stitch counts check out" if not errors else
              f"### ⚠️ {len(errors)} problem(s) found\n" + "\n".join(f"- {e}" for e in errors))
    if warnings:
        status += "\n\n**Warnings**\n" + "\n".join(f"- {w}" for w in warnings)
    dims = rep["dimensions_in_stitches"]
    status += (f"\n\n{rep['total_stitches']} stitches in {len(rep['parts'])} part(s); "
               f"size ≈ {dims['x']:.1f} × {dims['y']:.1f} × {dims['z']:.1f} stitch widths.")
    return glb_path, sheet, status, json.dumps(rep, indent=2)


@gpu_task
def score(text: str, image):
    if image is None:
        raise gr.Error("Upload a target image.")
    m = _model(text)
    res = compare_to_image(m, image, n_views=32, return_visual=True)
    vis = res.details.pop("_visual", None)
    d = res.to_dict()
    md = (f"### Score: {d['score']:.3f}\n"
          f"- silhouette IoU: {d['silhouette_iou']:.3f}\n- colour: {d['color']:.3f}\n"
          f"- palette: {d['palette']:.3f}\n- best view (azimuth, elevation): {d['best_view']}\n"
          f"- pattern errors: {d['pattern_errors']}")
    return vis, md


with gr.Blocks(title="Crochet Engine") as demo:
    gr.Markdown(
        "# 🧶 Crochet Engine\n"
        "Paste a crochet pattern (US terms) to check its stitch counts and see the 3D shape it makes. "
        "Rounds, rows, magic rings, increases/decreases, BLO/FLO, colour changes and multi-part "
        "patterns with `Position:` / `Rotate:` lines are supported."
    )
    with gr.Row():
        with gr.Column(scale=2):
            example = gr.Dropdown(list(EXAMPLES), value=DEFAULT, label="Load an example")
            text = gr.Textbox(value=EXAMPLES.get(DEFAULT, ""), lines=22, max_lines=40,
                              label="Pattern")
            with gr.Row():
                style = gr.Radio([("Stitches (textured)", "stitch"), ("Yarn loops (3D)", "yarn"),
                                  ("Smooth", "surface")], value="stitch", label="Style",
                                 info="Stitches: every stitch and row is drawn so you can count them")
                size = gr.Slider(160, 384, value=256, step=32, label="Render size")
            go = gr.Button("Build 3D model", variant="primary")
        with gr.Column(scale=3):
            model3d = gr.Model3D(label="3D model (drag to rotate)", clear_color=[0.96, 0.95, 0.93, 1.0])
            status = gr.Markdown()
    with gr.Tabs():
        with gr.Tab("Renders"):
            sheet = gr.Image(label="front / right / top / iso", type="pil")
        with gr.Tab("Report (JSON)"):
            report = gr.Code(language="json")
        with gr.Tab("Compare with an image"):
            gr.Markdown("Upload a photo or drawing of the object (plain background or transparent PNG). "
                        "The pattern in the box above is rendered from many angles and the best match is scored.")
            with gr.Row():
                target = gr.Image(type="pil", label="Target image")
                with gr.Column():
                    cmp_btn = gr.Button("Score pattern against image")
                    cmp_md = gr.Markdown()
            cmp_vis = gr.Image(type="pil", label="target | pattern render | overlap")
        with gr.Tab("Pattern format"):
            gr.Markdown(open(os.path.join(HERE, "docs", "PATTERN_FORMAT.md")).read()
                        if os.path.exists(os.path.join(HERE, "docs", "PATTERN_FORMAT.md")) else "")

    example.change(lambda k: EXAMPLES.get(k, ""), example, text)
    outs = [model3d, sheet, status, report]
    go.click(build, [text, style, size], outs)
    cmp_btn.click(score, [text, target], [cmp_vis, cmp_md])
    demo.load(build, [text, style, size], outs)

if __name__ == "__main__":
    demo.queue(max_size=16).launch()
