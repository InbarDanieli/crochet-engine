import json
import struct

import numpy as np
import pytest

from crochet_engine import build_model
from crochet_engine.compare import compare_models, compare_to_image, foreground_mask
from crochet_engine.export import export_model, to_glb, to_obj


@pytest.fixture(scope="module")
def models():
    from tests.conftest import example
    return {n: build_model(example(f"{n}.txt")) for n in
            ["ball", "egg", "cup", "cone", "flat_circle", "scarf", "triangle", "oval"]}


def ext(m):
    d = m.dimensions()
    return np.array([d["x"], d["y"], d["z"]])


def test_ball_is_roughly_round(models):
    e = ext(models["ball"])
    assert e.min() / e.max() > 0.8
    # 36 stitches around -> diameter ~ 11.5 stitch widths, stuffing stretches it a bit
    assert 10.5 < e[:2].mean() < 14.5


def test_flat_pieces_are_flat(models):
    e = ext(models["flat_circle"])
    assert e[2] < 0.15 * e[:2].max()
    # 48 dc around -> radius ~ 48 / 2pi
    assert abs(e[0] / 2 - 48 / (2 * np.pi)) < 1.5
    s = ext(models["scarf"])  # flat rows are laid in the x/z plane
    assert s[1] < 0.1 * s.max()
    assert 17 < s[0] < 22 and 12 < s[2] < 17  # 20 sts wide, 15 rows tall


def test_cup_has_vertical_walls(models):
    m = models["cup"]
    e = ext(m)
    assert e[2] > 0.8 * e[0]  # taller than a flat disc
    P = m.stitch_positions()
    top = P[P[:, 2] > np.percentile(P[:, 2], 80)]
    bot = P[P[:, 2] < np.percentile(P[:, 2], 20)]
    # walls straight: the rim is not much wider than the base
    assert np.ptp(top[:, 0]) < 1.25 * np.ptp(bot[:, 0])


def test_cone_narrows_towards_start(models):
    P = models["cone"].stitch_positions()
    z = P[:, 2]
    low = P[z < np.percentile(z, 25)]
    high = P[z > np.percentile(z, 75)]
    assert np.ptp(high[:, 0]) > 2 * np.ptp(low[:, 0])


def test_oval_is_elongated(models):
    e = ext(models["oval"])
    assert e[0] > 1.6 * e[1]


def test_render_is_deterministic_and_nonempty(models):
    m = models["egg"]
    r1 = m.render("iso", size=96)
    r2 = m.render("iso", size=96)
    assert r1.image.shape == (96, 96, 3)
    assert 0.1 < r1.mask.mean() < 0.9
    assert np.array_equal(r1.image, r2.image)
    y = m.render("front", size=96, style="yarn")
    assert y.mask.mean() > 0.1


def test_exports(models, tmp_path):
    m = models["ball"]
    glb = to_glb(m.mesh())
    magic, version, length = struct.unpack("<III", glb[:12])
    assert magic == 0x46546C67 and version == 2 and length == len(glb)
    assert to_obj(m.mesh()).count("\nf ") == len(m.mesh().faces)
    for ext_ in ("obj", "ply", "glb", "html", "json"):
        p = tmp_path / f"m.{ext_}"
        export_model(m, str(p))
        assert p.stat().st_size > 100
    data = json.loads((tmp_path / "m.json").read_text())
    assert len(data["nodes"]) == len(m.graph.nodes)


def test_compare_self_is_perfect(models):
    r = compare_models(models["ball"], models["ball"])
    assert r.score > 0.99


def test_compare_ranks_similar_shapes_higher(models):
    ball = models["ball"]
    s_egg = compare_models(ball, models["egg"]).metrics
    s_flat = compare_models(ball, models["flat_circle"]).metrics
    s_scarf = compare_models(ball, models["scarf"]).metrics
    assert s_egg["shape_3d"] > s_flat["shape_3d"]
    assert s_egg["silhouette_iou"] > s_scarf["silhouette_iou"]


def test_reworded_pattern_scores_like_identical():
    a = build_model("Rnd 1: 6 sc in MR\nRnd 2: inc x6\nRnd 3: (sc, inc) x6\nRnds 4-8: sc around\n"
                    "Rnd 9: (sc, dec) x6\nRnd 10: dec x6")
    b = build_model("R1: MR 6\nR2: 6 inc\nR3: *sc in next st, 2 sc in next st; rep from * around\n"
                    "R4-8: sc in each st around (18)\nR9: [sc, sc2tog] x 6\nR10: 6 invdec (6)")
    assert compare_models(a, b).score > 0.99


def test_compare_to_image_prefers_matching_pattern(models, tmp_path):
    target = models["egg"].render((70, 25), size=256)
    path = tmp_path / "target.png"
    target.save(str(path))
    m = foreground_mask(target.to_pil())
    assert abs(m.mean() - target.mask.mean()) < 0.03
    s_egg = compare_to_image(models["egg"], str(path), n_views=24).score
    s_scarf = compare_to_image(models["scarf"], str(path), n_views=24).score
    s_cone = compare_to_image(models["cone"], str(path), n_views=24).score
    assert s_egg > 0.9
    assert s_egg > s_scarf + 0.15 and s_egg > s_cone + 0.1


def test_evaluate_reward(models):
    from crochet_engine import evaluate
    good = evaluate("Rnd 1: 6 sc in MR (6)\nRnd 2: inc x6 (12)\nRnds 3-6: sc around (12)",
                    reference=models["cup"])
    bad = evaluate("Rnd 1: 6 sc in MR (6)\nRnd 2: inc x6 (13)\nRnds 3-6: sc around (12)",
                   reference=models["cup"])
    junk = evaluate("this is not a crochet pattern")
    assert good["valid"] and not bad["valid"]
    assert good["reward"] > bad["reward"] > 0
    assert junk["reward"] == 0.0


def test_stitch_texture_on_model_and_exports(models, tmp_path):
    m = models["cup"]
    mesh = m.mesh("stitch")
    assert mesh.uvs is not None and mesh.uvs.shape == (len(mesh.faces), 3, 2)
    assert mesh.texture is not None and mesh.texture.min() < 0.5 < mesh.texture.max()
    # the textured render shows stitch detail: more pixel variation than the smooth one
    tex = m.render("front", size=128, style="stitch")
    smooth = m.render("front", size=128, style="surface")
    def detail(r):
        img = r.image.astype(float).mean(2)
        both = r.mask[:, 1:] & r.mask[:, :-1]
        return np.abs(np.diff(img, axis=1))[both].mean()
    assert detail(tex) > 2 * detail(smooth)
    glb = to_glb(mesh)
    jlen = struct.unpack("<I", glb[12:16])[0]
    gltf = json.loads(glb[20:20 + jlen])
    assert "TEXCOORD_0" in gltf["meshes"][0]["primitives"][0]["attributes"]
    assert gltf["images"][0]["mimeType"] == "image/png"
    export_model(m, str(tmp_path / "cup.obj"))
    assert (tmp_path / "cup.mtl").exists() and (tmp_path / "cup_stitch.png").exists()
    assert "mtllib cup.mtl" in (tmp_path / "cup.obj").read_text()
