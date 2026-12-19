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
| `--near-misses` | 0 | near-miss patterns per sample, for preference training (see below) |

## Shape families

| family | shapes | what varies |
|---|---|---|
| `sphere` | ball, egg, capsule | increase rounds, even rounds, eggs get extra even rounds between increases |
| `tube` | cup, tube, hat | base size, BLO flat base or rounded, wall height, open / flared / narrowed / sl st top |
| `cone` | cone, bowl | increases per step, rounds between increases |
| `flat` | flat circle (sc or hdc), ruffle | rounds, stitch, extra increase-in-every-stitch rounds |
| `oval` | oval, basket | foundation chain length, increase rounds, BLO walls |
| `rows` | square, rectangle | width, number of rows |

Every family picks 1 to 3 colours from the engine's colour names and adds a single colour change or stripes.

## Output

```
out/
  patterns/000042.txt     pattern text (the training target)
  patterns/000042.json    the same pattern as JSON IR
  images/000042_0.png     renders (the training input)
  masks/000042_0.png      silhouette of each render
  dataset.jsonl           one line per image: paths, pattern text, shape, view, style, background, stitch count
  stats.json              shapes written, rejected attempts, time taken
  near_misses/000042_one_round_more.txt   near-miss patterns (with --near-misses)
  pairs.jsonl             one line per image and near miss (with --near-misses)
```

Backgrounds are white or a random light colour. Flat pieces are seen from above, pieces worked in rows from the front, and 3D pieces from all around.

## Near-miss pairs

With `--near-misses 3`, each sample also gets up to 3 near misses: patterns that are almost right, written in the same style with every count stated. `pairs.jsonl` has one line per image and near miss, with the right pattern as `chosen` and the near miss as `rejected`, ready for preference training such as DPO. They teach the model the details that a loose look at the shape misses.

| kind | change | families |
|---|---|---|
| one round (or row) more | an even round repeated | sphere, tube, cone, oval, rows |
| one round (or row) fewer | an even round left out | sphere, tube, cone, oval, rows |
| one increase round fewer | the last increase round left out, when the rounds after it still work | tube, cone, flat, oval |
| one decrease round fewer | the first decrease round left out, when the rounds after it still work | when it builds |
| colours swapped | the colour labels rotated | any pattern with 2 or more colours |

Every near miss builds with no errors or warnings. On 40 pairs from 24 patterns, the right pattern scored higher against the image 36 times, by 0.059 on average.

```bash
python -m crochet_engine.synth --n 1000 --near-misses 3 --out data/synth
```

`crochet_engine.nearmiss.near_miss_texts(text)` makes the near misses of any one-part written pattern.

## Speed and size

On 4 CPU cores, 120 patterns × 4 views at 384 px took 100 s and 45 MB (about 0.8 s of CPU per image).

## Limits

* Shapes are single parts. Multi-part toys, sewing and post stitches are left out because the engine does not model them well yet.
* Renders are clean CPU renders, not photos. Mix real photo and pattern pairs into training so the model does not learn only this look.
* Cones are worked tip first, so they point down, as the engine builds them.
* Pattern text uses one consistent writing style; real patterns vary more.
