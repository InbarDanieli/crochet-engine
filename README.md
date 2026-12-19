---
title: Crochet Engine
emoji: 🧶
colorFrom: pink
colorTo: yellow
sdk: gradio
sdk_version: "6.33.0"
python_version: "3.11"
app_file: app.py
pinned: false
short_description: Crochet pattern to 3D model, renders and similarity scores
---

# crochet-engine

A 3D engine that turns crochet instructions into a 3D model, renders it, and scores how well it matches a target. It is built as the baseline checker for an image → crochet-pattern LLM: the model writes a pattern, the engine makes it in 3D, and the render is compared with the original image or a reference pattern.

![gallery (yarn style)](docs/gallery_yarn.png)

```
pattern text / JSON ──► parser ──► IR ──► stitch graph ──► physics solver ──► mesh ──► renders / exports
                                           │                                          │
                                           └─ count & structure checks                └─ similarity scores
```

* **Pure Python + numpy + Pillow.** No GPU or OpenGL. Renders are deterministic, so you can run thousands of them in a training or evaluation loop on CPU machines.
* **Reads real patterns.** Amigurumi rounds, flat rows, ovals worked around a chain, joined dc rounds, BLO/FLO, colour changes, multiple parts with `(make 2)`, and Materials/Abbreviations sections (skipped). See [docs/PATTERN_FORMAT.md](docs/PATTERN_FORMAT.md).
* **Checks patterns.** Every stated stitch count `(18)` is verified. Running out of stitches and stitches left unworked are reported, which works as a "does this pattern even make sense" signal.
* **Simulates fabric.** Stitch counts produce shape the way they do with real yarn: 6 increases per round lies flat, no increases makes a tube, decreases close it, too many increases ruffles, BLO folds the fabric, and stuffing inflates it.
* **Shows countable stitches.** The default `stitch` style puts a crochet stitch texture on every stitch of the 3D model: the V of each stitch and a groove along each row. You can count stitches and rows in renders, in the interactive viewer and in exported GLB/OBJ files. `yarn` builds real 3D loops per stitch, and `surface` is plain (it is used for the shape metrics).
* **Scores outputs.** Pattern vs pattern (pose- and scale-invariant 3D + multi-view silhouettes + colour) and pattern vs image (best-view silhouette IoU + colour). Every score is in [0, 1].

## Web demo

`app.py` is a Gradio app. Paste a pattern to check its stitch counts and see an interactive 3D model and renders, or score a pattern against an image. Run it locally with `pip install gradio && python app.py`. It is also the entry point for the Hugging Face Space (the front matter at the top of this README is the Space config); see [docs/HF_SPACE.md](docs/HF_SPACE.md).

## Install

```bash
pip install -e .            # installs the `crochet` command
pip install -e .[test]      # + pytest
```

## Quick start (CLI)

```bash
crochet validate examples/ball.txt                 # stitch counts and structure, exit 1 on errors
crochet render examples/bear.txt -o bear.png       # 4-view contact sheet
crochet render examples/cup.txt -o cup.png --views iso --size 768        # --style stitch (default) | yarn | surface
crochet export examples/mushroom.txt -o mushroom.glb    # textured; also .obj (+.mtl/.png) .ply .html (3D viewer) .json (stitch graph)
crochet compare generated.txt examples/egg.txt     # pattern vs reference pattern
crochet compare generated.txt --image photo.png --visual side_by_side.png   # pattern vs image
crochet parse examples/oval.txt                    # see how the text was understood (JSON IR)
```

Views are `front, back, left, right, top, bottom, iso, iso2` or `azimuth:elevation` pairs, for example `--views 0:10,90:10,30:60`.

## Python API

```python
from crochet_engine import build_model, compare_models, compare_to_image, evaluate

model = build_model(open("examples/egg.txt").read())   # text, JSON string, dict, or Pattern
model.ok, [str(d) for d in model.diagnostics]          # validity
model.report()                                         # rows, counts, dimensions (in stitch widths)
model.render("iso", size=512).save("egg.png")             # style="stitch" (default), "yarn" or "surface"
model.render_sheet(["front", "top", (45, 30)]).save("egg_views.png")
mesh = model.mesh("stitch")                            # vertices / faces / face_colors / normals / uvs / texture
model.stitch_positions()                               # (n, 3) position of every stitch

compare_models(model, build_model(other_text)).to_dict()
compare_to_image(model, "photo.png").to_dict()         # mask from alpha or plain background, or pass mask=
```

### As an LLM reward / validator

```python
from crochet_engine import evaluate

result = evaluate(llm_pattern_text, target_image="input.png")        # and/or reference=gold_pattern
result["valid"], result["errors"]   # stitch-count problems in the generated pattern
result["score"]                     # similarity in [0, 1]
result["reward"]                    # score × validity penalty (0 if it cannot be built at all)
```

`evaluate` never raises: a pattern that cannot be parsed or built gets reward 0.

Suggested uses in the training pipeline:

1. **Synthetic data.** Write or generate patterns, render each from many views and in both styles, and use the (image, pattern) pairs for supervised fine-tuning. `python -m crochet_engine.synth` does this, and `--near-misses` adds (right, nearly right) pattern pairs for preference training; see [docs/SYNTHETIC_DATA.md](docs/SYNTHETIC_DATA.md). `model.render(view, ...)` and `export .json` (per-stitch 3D graph) give images, masks, depth and stitch-level labels.
2. **Validation.** For a held-out (image, gold pattern) set, generate a pattern from the image and report `compare_models(gold, generated)` and `compare_to_image(generated, image)`.
3. **RL / rejection sampling.** Use `evaluate(...)["reward"]` as the reward signal.

`python -m crochet_engine.nearmiss` checks how well the reward tells a right pattern from a near miss (one round more or fewer, one increase round more or fewer, colours swapped). On 32 synthetic patterns and 130 near misses, the right pattern scores 0.071 higher against a render of it on average and wins 95% of the time; against the reference pattern the gap is 0.29.

## Scores

| metric | what it measures |
|---|---|
| `silhouette_iou` | mean IoU of normalised silhouettes over 18 views (pattern vs pattern), or best view and in-plane rotation (vs image) |
| `shape_3d` / `chamfer` | Chamfer distance between surface samples after centring, scaling to unit RMS radius and principal-axis alignment (all 48 axis flips and permutations tried) |
| `proportions` | agreement of the sorted principal extents |
| `structure` | round-by-round agreement of the stitch counts and the number of rounds (pattern vs pattern) |
| `color` | pixel-aligned colour agreement in Lab space (lightness down-weighted to tolerate lighting) |
| `palette` | order-free chroma histogram overlap (image mode) |
| `size_ratio`, `stitch_count_ratio` | reported, not scored: scale is normalised away |

Silhouette IoU is raised to the 4th power before it is weighted, because near misses change the outline only a little (IoU about 0.98 for the right pattern against 0.95). Against an image, the search keeps the 4 best views and picks the one whose colours match best too, so a round shape isn't matched from the wrong side.

For reference, on the examples: identical or reworded patterns score 1.0, ball vs egg about 0.38, ball vs scarf about 0.15. A render of the egg used as the "photo" scores about 0.95 against the egg pattern and at most 0.72 against the others.

## How the 3D shape is computed

1. **Stitch graph** (`graph.py`). Every stitch becomes a node that knows which stitches of the previous row it was worked into (1 for sc, 1 shared by 2 for inc, 2 for dec, the magic-ring centre, chains, and so on) and its neighbours in the row. This topology alone determines the shape.
2. **Initial layout** (`solver.py`). Rounds become rings whose circumference comes from the stitch count. Each ring sits one stitch-height away, along the fabric, from the previous ring, so Δradius² + Δz² = height². If the count grows faster than a flat circle allows, the ring gets ruffle waves. Ovals started on a chain use stadium-shaped rings. Rows are laid out flat.
3. **Relaxation.** A position-based-dynamics spring network refines the layout:
   * row springs hold neighbours one stitch-width apart (softer in compression: yarn bunches more easily than it stretches)
   * parent springs hold a stitch one stitch-height above what it was worked into; increases fan out
   * weak column-bending springs keep columns straight, and BLO/FLO rounds fold at 90°
   * stuffed parts get outward pressure, and flat pieces relax towards a plane, as if lying on a table

Stitch sizes are in units of one sc width (sc 1.0 × 0.96, hdc 1.3, dc 1.9, tr 2.6 tall). They are chosen so that the standard flat-circle recipes (6 sc / 8 hdc / 12 dc increases per round) come out flat.

## Examples

`examples/` has ball, egg, cup (BLO base), cone, flat dc circle, hyperbolic ruffle, oval basket (worked around a chain), striped scarf (rows), triangle (edge increases), a multi-part bear and a mushroom, and the ball again as JSON IR. Run `python examples/make_gallery.py [stitch|yarn|surface]` to regenerate the gallery images (`docs/gallery.png` is the stitch style).

## Limitations / roadmap

* US terms only (UK `dc` = US `sc` is not translated).
* Assembly of multi-part toys uses explicit `Position:` / `Rotate:` lines. Without them, parts are laid side by side. Free-text sewing instructions ("sew the ears between rounds 10 and 11") are not interpreted.
* Surface stitches (embroidery, safety eyes), post stitches (FPdc/BPdc), clusters other than bobble/puff, and colourwork within a stitch are not modelled.
* The solver models fabric with springs, not yarn-level contact physics, so very lacy or self-intersecting pieces can look messy.
* Image matching uses a single target image and silhouette-first scoring. Images with busy backgrounds need a mask (`mask=`).

## Development

```bash
python -m pytest -q      # parser variants, count checks, shape properties, renders, exports, metrics, CLI
```

Layout: `notation.py` (stitch sizes, colours), `parser.py` (text → IR), `ir.py` (IR + JSON), `graph.py` (IR → stitch graph + diagnostics), `solver.py` (3D layout + relaxation), `mesh.py` (surface / yarn meshes), `render.py` (CPU rasteriser), `compare.py` (metrics, `evaluate`), `synth.py` (synthetic training data), `nearmiss.py` (near-miss variants, reward-gap benchmark), `export.py` (OBJ/PLY/GLB/HTML/JSON), `cli.py`.
