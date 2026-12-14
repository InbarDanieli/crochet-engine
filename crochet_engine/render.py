"""A small, deterministic, CPU-only triangle rasteriser (numpy + Pillow).

No GPU or OpenGL is needed, so renders are reproducible on any machine,
which matters when renders are used as training / evaluation signals.

Conventions: world is z-up.  A view is (azimuth, elevation) in degrees;
azimuth 0 looks at the model from the front (camera on the -y side),
azimuth 90 from the right, elevation 90 from straight above.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from PIL import Image, ImageDraw

from .mesh import Mesh

NAMED_VIEWS = {
    "front": (0.0, 10.0),
    "back": (180.0, 10.0),
    "left": (-90.0, 10.0),
    "right": (90.0, 10.0),
    "top": (0.0, 89.0),
    "bottom": (0.0, -89.0),
    "iso": (35.0, 30.0),
    "iso2": (-145.0, 25.0),
}


@dataclass
class RenderResult:
    image: np.ndarray  # (H, W, 3) uint8
    alpha: np.ndarray  # (H, W) float coverage in [0, 1]
    depth: np.ndarray  # (H, W) float, inf where empty (camera distance)
    view: tuple

    @property
    def mask(self) -> np.ndarray:
        return self.alpha > 0.5

    def to_pil(self, transparent: bool = False) -> Image.Image:
        if transparent:
            rgba = np.dstack([self.image, (self.alpha * 255).astype(np.uint8)])
            return Image.fromarray(rgba, "RGBA")
        return Image.fromarray(self.image, "RGB")

    def save(self, path: str, transparent: bool = False) -> None:
        self.to_pil(transparent).save(path)


@dataclass
class Camera:
    eye: np.ndarray
    right: np.ndarray
    up: np.ndarray
    forward: np.ndarray
    focal: float  # pixels
    width: int
    height: int


def view_direction(azimuth: float, elevation: float) -> np.ndarray:
    az, el = np.radians(azimuth), np.radians(elevation)
    return np.array([np.sin(az) * np.cos(el), -np.cos(az) * np.cos(el), np.sin(el)])


def make_camera(center, radius: float, view: tuple, width: int, height: int,
                fov: float = 30.0, margin: float = 1.08) -> Camera:
    d = view_direction(*view)
    dist = radius * margin / np.sin(np.radians(fov) / 2)
    eye = np.asarray(center, float) + d * dist
    fwd = -d
    world_up = np.array([0.0, 0.0, 1.0])
    if abs(np.dot(fwd, world_up)) > 0.995:
        world_up = np.array([0.0, 1.0, 0.0]) if view[1] > 0 else np.array([0.0, 1.0, 0.0])
    right = np.cross(fwd, world_up)
    right /= np.linalg.norm(right)
    up = np.cross(right, fwd)
    focal = 0.5 * min(width, height) / np.tan(np.radians(fov) / 2)
    return Camera(eye, right, up, fwd, focal, width, height)


def _project(cam: Camera, V: np.ndarray):
    rel = V - cam.eye
    xc = rel @ cam.right
    yc = rel @ cam.up
    zc = rel @ cam.forward
    zs = np.maximum(zc, 1e-6)
    px = cam.width / 2 + cam.focal * xc / zs
    py = cam.height / 2 - cam.focal * yc / zs
    return px, py, zc


def rasterize(px, py, pz, faces, width, height, chunk_pixels: int = 3_000_000):
    """Return (face_id, w0, w1, depth) buffers of shape (H*W,)."""
    npix = width * height
    zbuf = np.full(npix, np.inf)
    fid = np.full(npix, -1, np.int64)
    b0 = np.zeros(npix)
    b1 = np.zeros(npix)
    if len(faces) == 0:
        return fid, b0, b1, zbuf
    f = faces
    x0, x1, x2 = px[f[:, 0]], px[f[:, 1]], px[f[:, 2]]
    y0, y1, y2 = py[f[:, 0]], py[f[:, 1]], py[f[:, 2]]
    z0, z1, z2 = pz[f[:, 0]], pz[f[:, 1]], pz[f[:, 2]]
    area = (x1 - x0) * (y2 - y0) - (x2 - x0) * (y1 - y0)
    xmin = np.clip(np.floor(np.minimum(np.minimum(x0, x1), x2)), 0, width - 1).astype(np.int64)
    xmax = np.clip(np.ceil(np.maximum(np.maximum(x0, x1), x2)), 0, width - 1).astype(np.int64)
    ymin = np.clip(np.floor(np.minimum(np.minimum(y0, y1), y2)), 0, height - 1).astype(np.int64)
    ymax = np.clip(np.ceil(np.maximum(np.maximum(y0, y1), y2)), 0, height - 1).astype(np.int64)
    ok = (np.abs(area) > 1e-10) & (np.minimum(np.minimum(z0, z1), z2) > 1e-4)
    ok &= (np.maximum(np.maximum(x0, x1), x2) >= 0) & (np.minimum(np.minimum(x0, x1), x2) <= width)
    ok &= (np.maximum(np.maximum(y0, y1), y2) >= 0) & (np.minimum(np.minimum(y0, y1), y2) <= height)
    bw = xmax - xmin + 1
    bh = ymax - ymin + 1
    sw = (2 ** np.ceil(np.log2(np.maximum(bw, 1)))).astype(np.int64)
    sh = (2 ** np.ceil(np.log2(np.maximum(bh, 1)))).astype(np.int64)
    tri_all = np.nonzero(ok)[0]
    key = sw[tri_all] * 100003 + sh[tri_all]
    order = np.argsort(key, kind="stable")
    tri_sorted = tri_all[order]
    key_sorted = key[order]
    starts = np.r_[0, np.nonzero(np.diff(key_sorted))[0] + 1, len(key_sorted)]
    for g0, g1 in zip(starts[:-1], starts[1:]):
        if g0 == g1:
            continue
        sel = tri_sorted[g0:g1]
        SW, SH = int(sw[sel[0]]), int(sh[sel[0]])
        oy, ox = np.divmod(np.arange(SW * SH), SW)
        per = max(1, chunk_pixels // (SW * SH))
        for c0 in range(0, len(sel), per):
            t = sel[c0:c0 + per]
            pxs = xmin[t, None] + ox[None, :]
            pys = ymin[t, None] + oy[None, :]
            valid = (pxs <= xmax[t, None]) & (pys <= ymax[t, None])
            cx = pxs + 0.5
            cy = pys + 0.5
            a = area[t, None]
            w0 = ((x1[t, None] - cx) * (y2[t, None] - cy) - (x2[t, None] - cx) * (y1[t, None] - cy)) / a
            w1 = ((x2[t, None] - cx) * (y0[t, None] - cy) - (x0[t, None] - cx) * (y2[t, None] - cy)) / a
            w2 = 1.0 - w0 - w1
            eps = -1e-7
            inside = valid & (w0 >= eps) & (w1 >= eps) & (w2 >= eps)
            if not inside.any():
                continue
            ti, ki = np.nonzero(inside)
            pix = pys[ti, ki] * width + pxs[ti, ki]
            ww0, ww1, ww2 = w0[ti, ki], w1[ti, ki], w2[ti, ki]
            tt = t[ti]
            dep = ww0 * z0[tt] + ww1 * z1[tt] + ww2 * z2[tt]
            # depth test: per-pixel minimum, then the candidate that achieved it
            zmin = zbuf.copy()
            np.minimum.at(zmin, pix, dep)
            win = np.nonzero(dep < zbuf[pix])[0]
            win = win[dep[win] == zmin[pix[win]]]
            wp = pix[win]
            zbuf[wp] = dep[win]
            fid[wp] = tt[win]
            b0[wp] = ww0[win]
            b1[wp] = ww1[win]
    return fid, b0, b1, zbuf
    f = faces
    x0, x1, x2 = px[f[:, 0]], px[f[:, 1]], px[f[:, 2]]
    y0, y1, y2 = py[f[:, 0]], py[f[:, 1]], py[f[:, 2]]
    z0, z1, z2 = pz[f[:, 0]], pz[f[:, 1]], pz[f[:, 2]]
    area = (x1 - x0) * (y2 - y0) - (x2 - x0) * (y1 - y0)
    xmin = np.clip(np.floor(np.minimum(np.minimum(x0, x1), x2)), 0, width - 1).astype(np.int64)
    xmax = np.clip(np.ceil(np.maximum(np.maximum(x0, x1), x2)), 0, width - 1).astype(np.int64)
    ymin = np.clip(np.floor(np.minimum(np.minimum(y0, y1), y2)), 0, height - 1).astype(np.int64)
    ymax = np.clip(np.ceil(np.maximum(np.maximum(y0, y1), y2)), 0, height - 1).astype(np.int64)
    ok = (np.abs(area) > 1e-10) & (np.minimum(np.minimum(z0, z1), z2) > 1e-4)
    ok &= (np.maximum(np.maximum(x0, x1), x2) >= 0) & (np.minimum(np.minimum(x0, x1), x2) <= width)
    ok &= (np.maximum(np.maximum(y0, y1), y2) >= 0) & (np.minimum(np.minimum(y0, y1), y2) <= height)
    size = np.maximum(xmax - xmin, ymax - ymin) + 1
    tri_all = np.nonzero(ok)[0]
    S = 1
    lower = 0
    while len(tri_all):
        sel = tri_all[(size[tri_all] <= S) & (size[tri_all] > lower)]
        if len(sel):
            oy, ox = np.divmod(np.arange(S * S), S)
            per = max(1, chunk_pixels // (S * S))
            for c0 in range(0, len(sel), per):
                t = sel[c0:c0 + per]
                pxs = xmin[t, None] + ox[None, :]
                pys = ymin[t, None] + oy[None, :]
                valid = (pxs <= xmax[t, None]) & (pys <= ymax[t, None])
                cx = pxs + 0.5
                cy = pys + 0.5
                a = area[t, None]
                w0 = ((x1[t, None] - cx) * (y2[t, None] - cy) - (x2[t, None] - cx) * (y1[t, None] - cy)) / a
                w1 = ((x2[t, None] - cx) * (y0[t, None] - cy) - (x0[t, None] - cx) * (y2[t, None] - cy)) / a
                w2 = 1.0 - w0 - w1
                eps = -1e-7
                inside = valid & (w0 >= eps) & (w1 >= eps) & (w2 >= eps)
                if not inside.any():
                    continue
                ti, ki = np.nonzero(inside)
                pix = pys[ti, ki] * width + pxs[ti, ki]
                ww0, ww1, ww2 = w0[ti, ki], w1[ti, ki], w2[ti, ki]
                tt = t[ti]
                dep = ww0 * z0[tt] + ww1 * z1[tt] + ww2 * z2[tt]
                # depth test: per-pixel minimum, then the candidate that achieved it
                zmin = zbuf.copy()
                np.minimum.at(zmin, pix, dep)
                win = np.nonzero(dep < zbuf[pix])[0]
                win = win[dep[win] == zmin[pix[win]]]
                wp = pix[win]
                zbuf[wp] = dep[win]
                fid[wp] = tt[win]
                b0[wp] = ww0[win]
                b1[wp] = ww1[win]
        tri_all = tri_all[size[tri_all] > S]
        lower = S
        S *= 2
    return fid, b0, b1, zbuf


def sample_texture(tex: np.ndarray, uv: np.ndarray) -> np.ndarray:
    """Bilinear lookup; uv in [0, 1] with v = 1 at the top row of the image.
    Returns (n, 1) for grayscale or (n, 3) for colour textures."""
    h, w = tex.shape[:2]
    x = np.clip(uv[:, 0], 0, 1) * (w - 1)
    y = (1 - np.clip(uv[:, 1], 0, 1)) * (h - 1)
    x0 = np.floor(x).astype(int)
    y0 = np.floor(y).astype(int)
    x1 = np.minimum(x0 + 1, w - 1)
    y1 = np.minimum(y0 + 1, h - 1)
    fx, fy = x - x0, y - y0
    if tex.ndim == 2:
        fx, fy = fx, fy
    else:
        fx, fy = fx[:, None], fy[:, None]
    v = (tex[y0, x0] * (1 - fx) * (1 - fy) + tex[y0, x1] * fx * (1 - fy)
         + tex[y1, x0] * (1 - fx) * fy + tex[y1, x1] * fx * fy)
    return v[:, None] if tex.ndim == 2 else v


def render(mesh: Mesh, view=(30.0, 20.0), size: int = 512, supersample: int = 2,
           background=(1.0, 1.0, 1.0), fov: float = 30.0, center=None, radius=None,
           silhouette_only: bool = False) -> RenderResult:
    """Render a mesh from a view (azimuth, elevation) or a named view."""
    if isinstance(view, str):
        view = NAMED_VIEWS[view]
    view = (float(view[0]), float(view[1]))
    W = H = int(size) * int(supersample)
    V = mesh.vertices
    if len(V) == 0:
        img = np.tile((np.asarray(background) * 255).astype(np.uint8), (size, size, 1))
        return RenderResult(img, np.zeros((size, size)), np.full((size, size), np.inf), view)
    if center is None:
        lo, hi = V.min(0), V.max(0)
        center = (lo + hi) / 2
    if radius is None:
        radius = float(np.linalg.norm(V - center, axis=1).max()) or 1.0
    cam = make_camera(center, radius, view, W, H, fov)
    px, py, pz = _project(cam, V)
    fid, w0, w1, zbuf = rasterize(px, py, pz, mesh.faces, W, H)
    hit = fid >= 0
    alpha = hit.astype(float)
    img = np.empty((W * H, 3))
    img[:] = np.asarray(background, float)
    if hit.any() and not silhouette_only:
        f = mesh.faces[fid[hit]]
        a, b = w0[hit, None], w1[hit, None]
        c = 1.0 - a - b
        N = mesh.normals if mesh.normals is not None else np.zeros_like(V)
        n = a * N[f[:, 0]] + b * N[f[:, 1]] + c * N[f[:, 2]]
        ln = np.linalg.norm(n, axis=1, keepdims=True)
        # fall back to the face normal where vertex normals cancel out
        fv = np.cross(V[f[:, 1]] - V[f[:, 0]], V[f[:, 2]] - V[f[:, 0]])
        fv /= np.maximum(np.linalg.norm(fv, axis=1, keepdims=True), 1e-12)
        n = np.where(ln > 1e-6, n / np.maximum(ln, 1e-12), fv)
        P = a * V[f[:, 0]] + b * V[f[:, 1]] + c * V[f[:, 2]]
        vdir = cam.eye - P
        vdir /= np.linalg.norm(vdir, axis=1, keepdims=True)
        flip = np.einsum("ij,ij->i", n, vdir) < 0
        n[flip] *= -1
        key = -cam.forward * 0.55 + cam.up * 0.65 - cam.right * 0.5
        key /= np.linalg.norm(key)
        fill = -cam.forward * 0.7 + cam.right * 0.7 - cam.up * 0.15
        fill /= np.linalg.norm(fill)
        top = np.array([0.0, 0.0, 1.0])
        kd = np.clip(n @ key, 0, None)
        fd = np.clip(n @ fill, 0, None)
        sky = 0.5 + 0.5 * (n @ top)
        half = key + vdir
        half /= np.linalg.norm(half, axis=1, keepdims=True)
        spec = np.clip(np.einsum("ij,ij->i", n, half), 0, None) ** 24
        # soft rim darkening gives yarn its matte, rounded look
        facing = np.clip(np.einsum("ij,ij->i", n, vdir), 0, 1)
        shade = 0.22 + 0.62 * kd + 0.2 * fd + 0.1 * sky
        shade *= 0.75 + 0.25 * facing
        col = mesh.face_colors[fid[hit]]
        if mesh.uvs is not None and mesh.texture is not None:
            uv = mesh.uvs[fid[hit]]
            uvp = a * uv[:, 0] + b * uv[:, 1] + c * uv[:, 2]
            col = col * sample_texture(mesh.texture, uvp)
        img[hit] = np.clip(col * shade[:, None] + 0.06 * spec[:, None], 0, 1)
    elif hit.any():
        img[hit] = 0.0
    img = img.reshape(H, W, 3)
    alpha = alpha.reshape(H, W)
    depth = zbuf.reshape(H, W)
    s = int(supersample)
    if s > 1:
        img = img.reshape(size, s, size, s, 3).mean(axis=(1, 3))
        alpha = alpha.reshape(size, s, size, s).mean(axis=(1, 3))
        depth = depth.reshape(size, s, size, s).min(axis=(1, 3))
    return RenderResult((np.clip(img, 0, 1) * 255 + 0.5).astype(np.uint8), alpha, depth, view)


def render_views(mesh: Mesh, views=("front", "right", "top", "iso"), size: int = 384, **kw) -> list:
    return [render(mesh, v, size=size, **kw) for v in views]


def contact_sheet(results: list, labels=None, cols: int | None = None, pad: int = 6,
                  background=(255, 255, 255)) -> Image.Image:
    """Tile several renders into one image."""
    if not results:
        return Image.new("RGB", (1, 1), background)
    ims = [r.to_pil() if isinstance(r, RenderResult) else r for r in results]
    cols = cols or len(ims)
    rows = (len(ims) + cols - 1) // cols
    w = max(i.width for i in ims)
    h = max(i.height for i in ims)
    lab_h = 16 if labels else 0
    sheet = Image.new("RGB", (cols * (w + pad) + pad, rows * (h + pad + lab_h) + pad), background)
    d = ImageDraw.Draw(sheet)
    for k, im in enumerate(ims):
        r, c = divmod(k, cols)
        x = pad + c * (w + pad)
        y = pad + r * (h + pad + lab_h)
        sheet.paste(im, (x, y + lab_h))
        if labels:
            d.text((x + 2, y + 1), str(labels[k]), fill=(60, 60, 60))
    return sheet
