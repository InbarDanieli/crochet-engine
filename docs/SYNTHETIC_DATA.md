# Synthetic training data

`crochet_engine/synth.py` makes (image, pattern) pairs for training a model that writes crochet patterns from photos. It writes random patterns from common shape families, keeps only those the engine builds with every stitch count right, and renders each one from random views.

```bash
python -m crochet_engine.synth --n 1000 --views 4 --out data/synth
```

| option | default | meaning |
|---|---|---|
| `--n` | 100 | number of patterns |
| `--views` | 4 | renders per pattern |
| `--size` | 384 | image size in pixels |
| `--styles` | `stitch,yarn` | render styles to pick from (`surface` also works) |
| `--families` | all | `sphere, tube, cone, flat, oval, rows` |
| `--seed` | 0 | the same seed and index always give the same sample |
| `--workers` | CPU count | parallel processes |

## Shape families

| family | shapes | what varies |
|---|---|---|
| `sphere` | ball, egg, capsule | increase rounds, even rounds, eggs get extra even rounds between increases |
| `tube` | cup, tube, hat | base size, BLO flat base or rounded, wall height, open / flared / narrowed / sl st top |
| `cone` | cone, bowl | increases per step, rounds between increases |
| `flat` | flat circle (sc or hdc), ruffle | rounds, stitch, extra increase-in-every-stitch rounds |
| `oval` | oval, basket | foundation chain length, increase rounds, BLO walls |
| `rows` | square, rectangle | width, number of rows |

Increases and decreases are staggered: every other shaping round puts the increase or decrease in the middle of each repeat (`(sc 2, inc, sc 2) x6`, the flat circle method), so they don't stack into corners. Every family picks 1 to 3 colours from the engine's colour names and adds a single colour change or stripes.

## Output

```
out/
  patterns/000042.txt     pattern text (the training target)
  patterns/000042.json    the same pattern as JSON IR
  images/000042_0.png     renders (the training input)
  masks/000042_0.png      silhouette of each render
  dataset.jsonl           one line per image: paths, pattern text, shape, view, style, background, stitch count
  stats.json              shapes written, rejected attempts, time taken
```

Backgrounds are white or a random light colour. Flat pieces are seen from above, pieces worked in rows from the front, and 3D pieces from all around.

## Speed and size

On 4 CPU cores, 120 patterns × 4 views at 384 px took 100 s and 45 MB (about 0.8 s of CPU per image).

## Limits

* Shapes are single parts. Multi-part toys, sewing and post stitches are left out because the engine does not model them well yet.
* Renders are clean CPU renders, not photos. Mix real photo and pattern pairs into training so the model does not learn only this look.
* Cones are worked tip first, so they point down, as the engine builds them.
* Pattern text uses one consistent writing style; real patterns vary more.
