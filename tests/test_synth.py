import json
import os
import random

from crochet_engine.graph import build_graph
from crochet_engine.parser import loads
from crochet_engine.synth import FAMILIES, build_dataset, generate


def test_every_family_writes_valid_patterns():
    rng = random.Random(7)
    for fam, (fn, _) in FAMILIES.items():
        for _ in range(25):
            s = fn(rng)
            g = build_graph(loads(s.text))
            assert not g.errors, (fam, s.text, [str(d) for d in g.errors])
            assert not g.warnings, (fam, s.text, [str(d) for d in g.warnings])


def test_generation_is_reproducible():
    a = [generate(random.Random(3)).text for _ in range(5)]
    b = [generate(random.Random(3)).text for _ in range(5)]
    assert a == b


def test_build_dataset_writes_images_and_index(tmp_path):
    out = str(tmp_path / "synth")
    stats = build_dataset(4, out, seed=1, views=2, size=96, workers=1, progress=False)
    assert stats["written"] == 4 and stats["images"] == 8
    rows = [json.loads(line) for line in open(os.path.join(out, "dataset.jsonl"))]
    assert len(rows) == 8
    for r in rows:
        for key in ("image", "mask", "pattern_file", "ir_file"):
            assert os.path.exists(os.path.join(out, r[key]))
        assert r["pattern"].startswith("Title:")
