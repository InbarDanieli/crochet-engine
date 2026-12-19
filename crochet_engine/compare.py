"""Similarity metrics: pattern vs pattern, and pattern vs target image.

These are the validation signals for an image -> pattern model:

* ``compare_models(a, b)`` - is the shape the generated pattern makes the
  same as the reference pattern's shape?  Pose-invariant 3D Chamfer
  distance, multi-view silhouette IoU, proportions and colour.
* ``compare_to_image(model, image)`` - does the generated pattern render to
  something that looks like the photo / drawing it came from?  Searches over
  camera views and in-plane rotations for the best silhouette match, then
  compares colours inside the aligned silhouettes.

Every score is in [0, 1] (1 = identical) and the combined ``score`` is
suitable as a reward.  Sizes are normalised away for shape scores; size is
reported separately.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from itertools import permutations, product
from typing import Optional

import numpy as np
from PIL import Image, ImageDraw

from .mesh import Mesh
from .render import contact_sheet, render

# ------------------------------------------------------------- masks ----


def mask_bbox(mask: np.ndarray):
    ys, xs = np.nonzero(mask)
    if len(xs) == 0:
        return None
    return xs.min(), ys.min(), xs.max() + 1, ys.max() + 1


def normalize_crop(mask: np.ndarray, image: Optional[np.ndarray] = None, size: int = 128, pad: float = 0.04):
    """Crop to the mask's bounding box, pad to a centred square, resize.

    Returns (mask float (size,size), image float (size,size,3) or None)."""
    bb = mask_bbox(mask)
    if bb is None:
        return np.zeros((size, size)), (np.zeros((size, size, 3)) if image is not None else None)
    x0, y0, x1, y1 = bb
    w, h = x1 - x0, y1 - y0
    side = int(np.ceil(max(w, h) * (1 + 2 * pad)))
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    box = (int(round(cx - side / 2)), int(round(cy - side / 2)))
    m = Image.fromarray((mask > 0.5).astype(np.uint8) * 255)
    canvas = Image.new("L", (side, side), 0)
    canvas.paste(m, (-box[0], -box[1]))
    mout = np.asarray(canvas.resize((size, size), Image.BILINEAR), float) / 255.0
    iout = None
    if image is not None:
        im = Image.fromarray(np.asarray(image, np.uint8)[..., :3])
        c2 = Image.new("RGB", (side, side), (0, 0, 0))
        c2.paste(im, (-box[0], -box[1]))
        iout = np.asarray(c2.resize((size, size), Image.BILINEAR), float) / 255.0
    return mout, iout


def iou(a: np.ndarray, b: np.ndarray) -> float:
    a = a > 0.5
    b = b > 0.5
    u = np.logical_or(a, b).sum()
    return float(np.logical_and(a, b).sum() / u) if u else 1.0


def _largest_component(mask: np.ndarray) -> np.ndarray:
    """Keep the largest 4-connected component (simple BFS labelling)."""
    H, W = mask.shape
    lab = np.zeros((H, W), np.int32)
    best, best_n, cur = 0, 0, 0
    for y0, x0 in zip(*np.nonzero(mask)):
        if lab[y0, x0]:
            continue
        cur += 1
        stack = [(y0, x0)]
        lab[y0, x0] = cur
        n = 0
        while stack:
            y, x = stack.pop()
            n += 1
            for yy, xx in ((y - 1, x), (y + 1, x), (y, x - 1), (y, x + 1)):
                if 0 <= yy < H and 0 <= xx < W and mask[yy, xx] and not lab[yy, xx]:
                    lab[yy, xx] = cur
                    stack.append((yy, xx))
        if n > best_n:
            best, best_n = cur, n
    return lab == best if best else mask


def _fill_holes(mask: np.ndarray) -> np.ndarray:
    """Fill background regions that do not touch the image border."""
    free = ~mask
    outside = np.zeros_like(mask)
    outside[0, :], outside[-1, :], outside[:, 0], outside[:, -1] = free[0, :], free[-1, :], free[:, 0], free[:, -1]
    while True:
        grown = outside.copy()
        grown[1:, :] |= outside[:-1, :]
        grown[:-1, :] |= outside[1:, :]
        grown[:, 1:] |= outside[:, :-1]
        grown[:, :-1] |= outside[:, 1:]
        grown &= free
        if (grown == outside).all():
            return ~outside
        outside = grown


def foreground_mask(image: Image.Image, work_size: int = 256) -> np.ndarray:
    """Estimate the object mask of a photo / drawing.

    Uses the alpha channel when the image has a real one; otherwise treats the
    colour of the image border as background (works for product-style photos
    on a plain backdrop and for drawings on white)."""
    img = image
    if img.mode in ("RGBA", "LA") or (img.mode == "P" and "transparency" in img.info):
        a = np.asarray(img.convert("RGBA"))[..., 3]
        if (a < 250).mean() > 0.01:
            return a > 127
    rgb = np.asarray(img.convert("RGB"), float)
    H, W = rgb.shape[:2]
    scale = work_size / max(H, W)
    small = np.asarray(img.convert("RGB").resize((max(1, int(W * scale)), max(1, int(H * scale))),
                                                 Image.BILINEAR), float)
    border = np.concatenate([small[0], small[-1], small[:, 0], small[:, -1]])
    bg = np.median(border, axis=0)
    spread = np.median(np.abs(border - bg), axis=0).mean() + 1.0
    dist = np.linalg.norm(small - bg, axis=2)
    # Otsu threshold on the distance, but never below the background's own noise
    hist, edges = np.histogram(dist, bins=64)
    p = hist / hist.sum()
    centers = (edges[:-1] + edges[1:]) / 2
    w0 = np.cumsum(p)
    mu = np.cumsum(p * centers)
    mt = mu[-1]
    with np.errstate(divide="ignore", invalid="ignore"):
        sb = (mt * w0 - mu) ** 2 / (w0 * (1 - w0))
    thr = centers[np.nanargmax(sb)] if np.isfinite(sb).any() else 30.0
    thr = max(thr, 4 * spread, 18.0)
    m = dist > thr
    m = _largest_component(m)
    m = _fill_holes(m)
    full = Image.fromarray(m.astype(np.uint8) * 255).resize((W, H), Image.BILINEAR)
    return np.asarray(full) > 127


# ------------------------------------------------------------ colour ----

def _srgb_to_lab(rgb: np.ndarray) -> np.ndarray:
    c = np.where(rgb <= 0.04045, rgb / 12.92, ((rgb + 0.055) / 1.055) ** 2.4)
    M = np.array([[0.4124, 0.3576, 0.1805], [0.2126, 0.7152, 0.0722], [0.0193, 0.1192, 0.9505]])
    xyz = c @ M.T / np.array([0.95047, 1.0, 1.08883])
    f = np.where(xyz > 0.008856, np.cbrt(xyz), 7.787 * xyz + 16 / 116)
    L = 116 * f[..., 1] - 16
    a = 500 * (f[..., 0] - f[..., 1])
    b = 200 * (f[..., 1] - f[..., 2])
    return np.stack([L, a, b], -1)


def color_similarity(img_a: np.ndarray, mask_a: np.ndarray, img_b: np.ndarray, mask_b: np.ndarray) -> float:
    """Pixel-aligned colour agreement inside both masks (lighting-tolerant:
    lightness is down-weighted and each image is normalised to its own median
    lightness)."""
    both = (mask_a > 0.5) & (mask_b > 0.5)
    if both.sum() < 10:
        return 0.0
    la = _srgb_to_lab(np.clip(img_a[both], 0, 1))
    lb = _srgb_to_lab(np.clip(img_b[both], 0, 1))
    la[:, 0] -= np.median(la[:, 0])
    lb[:, 0] -= np.median(lb[:, 0])
    d = np.sqrt(0.25 * (la[:, 0] - lb[:, 0]) ** 2 + (la[:, 1] - lb[:, 1]) ** 2 + (la[:, 2] - lb[:, 2]) ** 2)
    return float(np.clip(1.0 - np.mean(d) / 50.0, 0.0, 1.0))


def palette_similarity(img_a, mask_a, img_b, mask_b, bins: int = 6) -> float:
    """Order-free colour histogram intersection (a/b chroma plane)."""
    def hist(img, m):
        sel = m > 0.5
        if sel.sum() < 5:
            return np.zeros(bins * bins)
        lab = _srgb_to_lab(np.clip(img[sel], 0, 1))
        h, _, _ = np.histogram2d(lab[:, 1], lab[:, 2], bins=bins, range=[[-80, 80], [-80, 80]])
        return h.reshape(-1) / sel.sum()
    ha, hb = hist(img_a, mask_a), hist(img_b, mask_b)
    return float(np.minimum(ha, hb).sum())


# ------------------------------------------------------------ 3D -------

def _sample_surface(mesh: Mesh, n: int = 1500, seed: int = 0) -> np.ndarray:
    V, F = mesh.vertices, mesh.faces
    if len(F) == 0:
        return V.copy()
    a = np.linalg.norm(np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]]), axis=1)
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(F), size=n, p=a / a.sum())
    u, v = rng.random(n), rng.random(n)
    flip = u + v > 1
    u[flip], v[flip] = 1 - u[flip], 1 - v[flip]
    t = F[idx]
    return V[t[:, 0]] + u[:, None] * (V[t[:, 1]] - V[t[:, 0]]) + v[:, None] * (V[t[:, 2]] - V[t[:, 0]])


def _canonical(P: np.ndarray, mesh: Optional[Mesh] = None):
    """Centre, unit RMS radius and principal axes.  The frame is computed from
    area-weighted face centroids when a mesh is given (deterministic)."""
    if mesh is not None and len(mesh.faces):
        V, F = mesh.vertices, mesh.faces
        w = np.linalg.norm(np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]]), axis=1)
        w = w / w.sum()
        X = V[F].mean(1)
        c = (w[:, None] * X).sum(0)
        D = X - c
        scale = float(np.sqrt((w * (D ** 2).sum(1)).sum())) or 1.0
        cov = (w[:, None, None] * (D[:, :, None] * D[:, None, :])).sum(0) / scale ** 2
        evals, evecs = np.linalg.eigh(cov)
        Vt = evecs[:, ::-1].T
    else:
        c = P.mean(0)
        scale = float(np.sqrt(((P - c) ** 2).sum(1).mean())) or 1.0
        _, _, Vt = np.linalg.svd((P - c) / scale, full_matrices=False)
    return ((P - c) / scale) @ Vt.T, c, scale, Vt


def _chamfer(A: np.ndarray, B: np.ndarray) -> float:
    d = ((A[:, None, :] - B[None, :, :]) ** 2).sum(-1)
    return float(0.5 * (np.sqrt(d.min(1)).mean() + np.sqrt(d.min(0)).mean()))


def _signed_perms():
    out = []
    for perm in permutations(range(3)):
        for signs in product((1, -1), repeat=3):
            M = np.zeros((3, 3))
            for i, (p, s) in enumerate(zip(perm, signs)):
                M[i, p] = s
            out.append(M)
    return out


# Near misses (one round more or fewer, increases stopped a round early) change
# the outline only a little: silhouette IoU 0.98 for the right pattern against
# about 0.95.  Raising IoU to this power before weighting spreads those apart.
SIL_SHARPNESS = 4

DEFAULT_VIEWS = [(az, el) for el in (15, 55) for az in range(0, 360, 45)] + [(0, 89), (0, -89)]


@dataclass
class ComparisonResult:
    score: float
    metrics: dict = field(default_factory=dict)
    details: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {"score": round(self.score, 4), **{k: (round(v, 4) if isinstance(v, float) else v)
                                                  for k, v in self.metrics.items()}, **self.details}


def _as_model(x):
    from .model import CrochetModel, build_model
    return x if isinstance(x, CrochetModel) else build_model(x)


def compare_models(a, b, views=None, size: int = 128, n_points: int = 1200) -> ComparisonResult:
    """Compare two patterns / models.  Shape scores are pose- and scale-invariant."""
    ma, mb = _as_model(a), _as_model(b)
    mesh_a, mesh_b = ma.mesh("surface"), mb.mesh("surface")
    if len(mesh_a.faces) == 0 or len(mesh_b.faces) == 0:
        return ComparisonResult(0.0, {"error": "empty model"})
    Pa = _sample_surface(mesh_a, n_points, 1)
    Pb = _sample_surface(mesh_b, n_points, 1)
    Qa, ca, sa, Va = _canonical(Pa, mesh_a)
    Qb, cb, sb, Vb = _canonical(Pb, mesh_b)
    sub = slice(0, min(500, n_points))
    best_M, best_d = None, np.inf
    for M in _signed_perms():
        d = _chamfer(Qa[sub], (Qb @ M.T)[sub])
        if d < best_d:
            best_d, best_M = d, M
    chamfer = _chamfer(Qa, Qb @ best_M.T)
    shape_3d = float(np.exp(-chamfer / 0.1))

    # put both meshes into the shared canonical frame and compare silhouettes
    def canon_mesh(mesh, c, s, Vt, M=np.eye(3)):
        V = ((mesh.vertices - c) / s) @ Vt.T @ M.T
        return Mesh(V, mesh.faces, mesh.face_colors, vertex_normals_safe(V, mesh.faces))
    ca_mesh = canon_mesh(mesh_a, ca, sa, Va)
    cb_mesh = canon_mesh(mesh_b, cb, sb, Vb, best_M)
    views = views or DEFAULT_VIEWS
    ious, colors = [], []
    for v in views:
        ra = render(ca_mesh, v, size=size, supersample=1)
        rb = render(cb_mesh, v, size=size, supersample=1)
        na, ia = normalize_crop(ra.alpha, ra.image, size=96)
        nb, ib = normalize_crop(rb.alpha, rb.image, size=96)
        ious.append(iou(na, nb))
        colors.append(color_similarity(ia, na, ib, nb))
    sil = float(np.mean(ious))
    col = float(np.mean(colors))
    # proportions: sorted principal extents, normalised by the largest
    ea = np.sort(np.ptp(Qa, axis=0))[::-1]
    eb = np.sort(np.ptp(Qb, axis=0))[::-1]
    prop = float(1.0 - np.abs(ea / ea[0] - eb / eb[0]).mean())
    size_ratio = float(sb / sa)
    rep_a, rep_b = ma.report(), mb.report()
    na_st = rep_a["total_stitches"]
    nb_st = rep_b["total_stitches"]
    structure = structure_similarity(rep_a, rep_b)
    score = 0.35 * sil ** SIL_SHARPNESS + 0.2 * shape_3d + 0.1 * prop + 0.15 * col + 0.2 * structure
    return ComparisonResult(score, {
        "silhouette_iou": sil, "shape_3d": shape_3d, "chamfer": chamfer, "proportions": prop,
        "color": col, "structure": structure, "size_ratio": size_ratio,
        "stitch_count_ratio": float(nb_st / na_st) if na_st else 0.0,
    }, {"per_view_iou": [round(x, 4) for x in ious],
        "errors_a": len(ma.graph.errors), "errors_b": len(mb.graph.errors)})


def structure_similarity(rep_a: dict, rep_b: dict) -> float:
    """How closely two patterns match round by round, in [0, 1].

    Compares the number of rounds and the stitch count of every round, part by
    part.  One round more or fewer, or one increase round missing, lowers it
    clearly; rewording the same pattern leaves it at 1."""
    pa, pb = rep_a["parts"], rep_b["parts"]
    if not pa or not pb:
        return 0.0
    sims = []
    for i in range(max(len(pa), len(pb))):
        if i >= len(pa) or i >= len(pb):
            sims.append(0.0)
            continue
        ca, cb = pa[i]["row_counts"], pb[i]["row_counts"]
        rounds = float(np.exp(-abs(len(ca) - len(cb)) / 2.0))
        n = max(len(ca), len(cb))
        a = np.array(ca + [0] * (n - len(ca)), float)
        b = np.array(cb + [0] * (n - len(cb)), float)
        counts = float(np.exp(-np.mean(np.abs(a - b) / np.maximum(np.maximum(a, b), 1.0)) / 0.1))
        sims.append(0.5 * rounds + 0.5 * counts)
    return float(np.mean(sims))


def vertex_normals_safe(V, F):
    from .mesh import vertex_normals
    return vertex_normals(V, F)


def _view_dir(v):
    az, el = np.radians(v[0]), np.radians(v[1])
    return np.array([np.cos(el) * np.cos(az), np.cos(el) * np.sin(az), np.sin(el)])


def _fibonacci_views(n: int):
    out = []
    ga = np.pi * (3 - np.sqrt(5))
    for i in range(n):
        z = 1 - 2 * (i + 0.5) / n
        az = np.degrees(i * ga) % 360
        el = np.degrees(np.arcsin(z))
        out.append((float(az), float(el)))
    return out


def compare_to_image(model, image, mask: Optional[np.ndarray] = None, n_views: int = 48,
                     roll_step: float = 15.0, size: int = 128, style: str = "surface",
                     return_visual: bool = False, n_candidates: int = 4,
                     color_tolerance: float = 0.03) -> ComparisonResult:
    """Score how well a pattern's render matches a target image.

    image: path, PIL image or (H, W, 3) array.  mask: optional object mask for
    the image (otherwise estimated from alpha / plain background)."""
    m = _as_model(model)
    if isinstance(image, str):
        image = Image.open(image)
    if isinstance(image, np.ndarray):
        image = Image.fromarray(image.astype(np.uint8))
    target_rgb = np.asarray(image.convert("RGB"))
    tmask = foreground_mask(image) if mask is None else (np.asarray(mask) > 0)
    tm, ti = normalize_crop(tmask.astype(float), target_rgb, size=96)
    mesh = m.mesh("surface")
    lo, hi = mesh.bounds()
    center = (lo + hi) / 2
    radius = float(np.linalg.norm(mesh.vertices - center, axis=1).max())
    views = _fibonacci_views(n_views)
    rolls = np.arange(0, 360, roll_step)

    def sil_iou_at(v, roll_list):
        r = render(mesh, v, size=size, supersample=1, center=center, radius=radius, silhouette_only=True)
        sil = Image.fromarray((r.alpha * 255).astype(np.uint8))
        out = []
        for roll in roll_list:
            rm = np.asarray(sil.rotate(roll, resample=Image.BILINEAR, expand=True), float) / 255.0
            nm, _ = normalize_crop(rm, None, size=96)
            out.append((iou(nm, tm), float(roll)))
        return out

    # coarse search: keep the best roll of every view, then the best few views
    coarse = []
    for v in views:
        s, roll = max(sil_iou_at(v, rolls))
        coarse.append((s, v, roll))
    coarse.sort(key=lambda c: -c[0])
    candidates = []
    for c in coarse:  # the best views, at least 30 degrees apart
        d = [np.degrees(np.arccos(np.clip(np.dot(_view_dir(c[1]), _view_dir(o[1])), -1, 1))) for o in candidates]
        if all(x > 30 for x in d):
            candidates.append(c)
        if len(candidates) == n_candidates:
            break

    # refine each candidate with shrinking steps (round shapes have several views
    # with almost the same outline, so more than one is kept)
    refined = []
    for s0, view, roll in candidates:
        best = (s0, view, roll)
        for step_v, step_r in ((10, 8), (5, 4), (2.5, 2)):
            for _ in range(3):  # climb at this step size while it helps
                s_b, v_b, r_b = best
                for daz, dele in product((-step_v, 0, step_v), (-step_v, 0, step_v)):
                    v = (v_b[0] + daz, float(np.clip(v_b[1] + dele, -89, 89)))
                    for s, roll in sil_iou_at(v, (r_b - step_r, r_b, r_b + step_r)):
                        if s > best[0]:
                            best = (s, v, roll)
                if best[0] == s_b:
                    break
        refined.append(best)
    refined.sort(key=lambda c: -c[0])

    # among views whose outline fits almost as well as the best, pick the one
    # whose colours match too: an outline alone can't tell the inside of a
    # cup from the bottom of a ball
    top_iou = refined[0][0]
    color_mesh = m.mesh(style)
    best_total, chosen = -1.0, None
    for s, view, roll in refined:
        if s < top_iou - color_tolerance:
            continue
        rc = render(color_mesh, view, size=192, supersample=1, center=center, radius=radius)
        rot_img = Image.fromarray(rc.image).rotate(roll, resample=Image.BILINEAR, expand=True, fillcolor=(255, 255, 255))
        rot_a = np.asarray(Image.fromarray((rc.alpha * 255).astype(np.uint8)).rotate(roll, resample=Image.BILINEAR, expand=True), float) / 255.0
        rm_c, ri_c = normalize_crop(rot_a, np.asarray(rot_img), size=96)
        c = color_similarity(ri_c, rm_c, ti, tm)
        pl = palette_similarity(ri_c, rm_c, ti, tm)
        total = 0.7 * s ** SIL_SHARPNESS + 0.2 * c + 0.1 * pl
        if total > best_total:
            best_total, chosen = total, (s, view, roll, c, pl, rm_c, ri_c)
    sil_iou, view, roll, col, pal, rm, ri = chosen
    score = 0.7 * sil_iou ** SIL_SHARPNESS + 0.2 * col + 0.1 * pal
    res = ComparisonResult(score, {"silhouette_iou": sil_iou, "color": col, "palette": pal},
                           {"best_view": [round(view[0], 1), round(view[1], 1)], "best_roll": round(roll, 1),
                            "pattern_errors": len(m.graph.errors)})
    if return_visual:
        res.details["_visual"] = comparison_visual(ti, tm, ri, rm)
    return res


def comparison_visual(ti, tm, ri, rm, size: int = 256) -> Image.Image:
    """target | best render | silhouette overlay (green = target only, red = render only)."""
    def to_im(img, msk):
        out = np.ones_like(img)
        out[msk > 0.5] = img[msk > 0.5]
        return Image.fromarray((out * 255).astype(np.uint8)).resize((size, size), Image.NEAREST)
    ov = np.ones(tm.shape + (3,))
    a, b = tm > 0.5, rm > 0.5
    ov[a & b] = (0.55, 0.55, 0.55)
    ov[a & ~b] = (0.2, 0.7, 0.3)
    ov[~a & b] = (0.85, 0.25, 0.25)
    ovi = Image.fromarray((ov * 255).astype(np.uint8)).resize((size, size), Image.NEAREST)
    return contact_sheet([to_im(ti, tm), to_im(ri, rm), ovi], ["target", "pattern render", "overlap"])


def evaluate(pattern, target_image=None, reference=None, mask=None, n_views: int = 32) -> dict:
    """One-call evaluation for an LLM-generated pattern (e.g. as an RL reward).

    Never raises on bad patterns: unparseable / empty patterns get score 0.
    The final ``reward`` multiplies the similarity score by a validity factor
    that penalises stitch-count errors in the pattern itself.
    """
    out: dict = {"valid": False, "errors": [], "warnings": [], "score": 0.0, "reward": 0.0}
    try:
        from .model import build_model
        m = build_model(pattern)
    except Exception as e:  # noqa: BLE001 - any failure is a zero reward
        out["errors"] = [f"build failed: {type(e).__name__}: {e}"]
        return out
    errs = [str(d) for d in m.graph.errors]
    out["errors"] = errs
    out["warnings"] = [str(d) for d in m.graph.warnings]
    out["valid"] = not errs
    out["stitches"] = m.report()["total_stitches"]
    if out["stitches"] == 0:
        return out
    if target_image is not None:
        res = compare_to_image(m, target_image, mask=mask, n_views=n_views)
        out["image"] = res.to_dict()
        out["score"] = res.score
    if reference is not None:
        res = compare_models(reference, m)
        out["reference"] = res.to_dict()
        out["score"] = res.score if target_image is None else 0.5 * (out["score"] + res.score)
    if target_image is None and reference is None:
        out["score"] = 1.0
    validity = 1.0 / (1.0 + 0.25 * len(errs))
    out["reward"] = round(float(out["score"] * validity), 4)
    out["score"] = round(float(out["score"]), 4)
    return out
