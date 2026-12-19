from crochet_engine import build_model, compare_models, compare_to_image
from crochet_engine.compare import structure_similarity
from crochet_engine.nearmiss import near_misses

CUP = open("examples/cup.txt").read()


def test_near_misses_are_valid_and_different():
    base = build_model(CUP).report()["parts"][0]["row_counts"]
    found = dict(near_misses(CUP))
    assert {"one round more", "one round fewer", "one increase round fewer",
            "one increase round more", "colours swapped"} <= set(found)
    for label, p in found.items():
        m = build_model(p)
        assert not m.graph.errors, label
        counts = m.report()["parts"][0]["row_counts"]
        assert (counts == base) == (label == "colours swapped"), label


def test_structure_similarity_separates_near_misses():
    rep = build_model(CUP).report()
    assert structure_similarity(rep, rep) == 1.0
    for label, p in near_misses(CUP):
        s = structure_similarity(rep, build_model(p).report())
        assert (s == 1.0) if label == "colours swapped" else (s < 0.7), (label, s)


def test_reference_score_prefers_the_right_pattern():
    gold = build_model(CUP)
    assert compare_models(gold, CUP).score > 0.99
    for label, p in near_misses(CUP):
        assert compare_models(gold, p).score < 0.97, label


def test_image_score_prefers_the_right_pattern():
    img = build_model(CUP).render((30, 25), size=256).image
    right = compare_to_image(build_model(CUP), img).score
    for label, p in near_misses(CUP):
        if label in ("one round fewer", "one increase round fewer"):
            assert compare_to_image(build_model(p), img).score < right, label
