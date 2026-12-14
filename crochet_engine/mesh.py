"""Turn the solved stitch graph into triangle meshes.

* ``surface_faces`` triangulates the fabric between consecutive rows (one
  vertex per stitch).  It is used by the solver (stuffing pressure) and for
  the smooth "surface" render style.
* ``yarn_mesh`` builds tube geometry for every stitch (the familiar "V"
  of a crochet stitch plus the loop along the top of the row) for the more
  realistic "yarn" render style.
"""

from __future__ import annotations

from collections import defaultdict, deque
from dataclasses import dataclass

import numpy as np

from .graph import PartGraph, StitchGraph
from .notation import parse_hex


@dataclass
class Mesh:
    vertices: np.ndarray  # (n, 3) float
    faces: np.ndarray  # (m, 3) int
    face_colors: np.ndarray  # (m, 3) float in [0, 1]
    normals: np.ndarray | None = None  # (n, 3) per-vertex normals
    uvs: np.ndarray | None = None  # (m, 3, 2) texture coordinates per face corner
    texture: np.ndarray | None = None  # (h, w) or (h, w, 3) float multiplier in [0, 1]

    def compute_normals(self) -> "Mesh":
        self.normals = vertex_normals(self.vertices, self.faces)
        return self

    @staticmethod
    def concat(meshes: list) -> "Mesh":
        meshes = [m for m in meshes if m is not None and len(m.faces)]
        if not meshes:
            return Mesh(np.zeros((0, 3)), np.zeros((0, 3), int), np.zeros((0, 3)))
        vs, fs, cs, ns, us = [], [], [], [], []
        off = 0
        any_uv = any(m.uvs is not None for m in meshes)
        for m in meshes:
            vs.append(m.vertices)
            fs.append(m.faces + off)
            cs.append(m.face_colors)
            ns.append(m.normals if m.normals is not None else vertex_normals(m.vertices, m.faces))
            if any_uv:
                # faces without a texture sample the tile's bright centre
                us.append(m.uvs if m.uvs is not None else np.full((len(m.faces), 3, 2), 0.5))
            off += len(m.vertices)
        tex = next((m.texture for m in meshes if m.texture is not None), None)
        return Mesh(np.vstack(vs), np.vstack(fs), np.vstack(cs), np.vstack(ns),
                    uvs=np.vstack(us) if any_uv else None, texture=tex)

    def bounds(self) -> tuple[np.ndarray, np.ndarray]:
        return self.vertices.min(0), self.vertices.max(0)


def vertex_normals(v: np.ndarray, f: np.ndarray) -> np.ndarray:
    n = np.zeros_like(v, dtype=float)
    if len(f) == 0:
        return n
    fn = np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]])
    for k in range(3):
        n[:, 0] += np.bincount(f[:, k], fn[:, 0], len(v))
        n[:, 1] += np.bincount(f[:, k], fn[:, 1], len(v))
        n[:, 2] += np.bincount(f[:, k], fn[:, 2], len(v))
    ln = np.linalg.norm(n, axis=1, keepdims=True)
    return n / np.maximum(ln, 1e-12)


# ---------------------------------------------------------- surface ----

def part_surface_faces(g: StitchGraph, pg: PartGraph, with_uv: bool = False):
    """Triangles (global node ids) covering the fabric of one part.

    Returns (faces, owner) where owner[i] is the stitch whose colour the face
    takes; with ``with_uv`` also (m, 3, 2) per-corner texture coordinates that
    map each stitch cell to one stitch tile (v = 0 at the row below, v = 1 at
    the stitch tops).
    """
    nodes = g.nodes
    faces: list = []
    owner: list = []
    uvs: list = []

    def add(a, b, c, own, uv):
        if a != b and b != c and a != c:
            faces.append((a, b, c))
            owner.append(own)
            uvs.append(uv)

    for ri, row in enumerate(pg.rows):
        pairs = list(zip(row, row[1:]))
        if pg.closed[ri] and len(row) >= 3:
            pairs.append((row[-1], row[0]))
        for a, b in pairs:
            pa_list, pb_list = nodes[a].parents, nodes[b].parents
            if not pa_list or not pb_list:
                continue
            pa, pb = pa_list[-1], pb_list[0]
            if pa == pb:
                add(a, b, pa, b, ((0, 1), (1, 1), (0.5, 0)))
            else:
                add(a, b, pb, b, ((0, 1), (1, 1), (1, 0)))
                add(a, pb, pa, b, ((0, 1), (1, 0), (0, 0)))
        for s in row:
            ps = nodes[s].parents
            for p1, p2 in zip(ps, ps[1:]):
                add(s, p2, p1, s, ((0.5, 1), (1, 0), (0, 0)))
    if pg.closer is not None:
        last = pg.rows[-1]
        c = pg.closer
        for a, b in list(zip(last, last[1:])) + [(last[-1], last[0])]:
            add(c, b, a, a, ((0.5, 1), (1, 0), (0, 0)))
    if not faces:
        empty = (np.zeros((0, 3), int), np.zeros(0, int))
        return empty + (np.zeros((0, 3, 2)),) if with_uv else empty
    F = np.array(faces, dtype=np.int64)
    O = np.array(owner, dtype=np.int64)
    UV = np.array(uvs, dtype=float)
    # drop duplicate triangles (can happen with degenerate patterns)
    key = np.sort(F, axis=1)
    _, keep = np.unique(key, axis=0, return_index=True)
    keep.sort()
    F, flipped = orient_faces(F[keep], return_flips=True)
    UV = UV[keep]
    UV[flipped] = UV[flipped][:, ::-1]
    if with_uv:
        return F, O[keep], UV
    return F, O[keep]


def orient_faces(F: np.ndarray, return_flips: bool = False):
    """Make winding consistent across each connected surface patch (BFS)."""
    F = F.copy()
    m = len(F)
    flips = np.zeros(m, bool)
    if m == 0:
        return (F, flips) if return_flips else F
    edge_faces: dict = defaultdict(list)
    for i, (a, b, c) in enumerate(F):
        for u, v in ((a, b), (b, c), (c, a)):
            edge_faces[(min(u, v), max(u, v))].append(i)
    visited = np.zeros(m, bool)

    def has_directed(fi, u, v):
        a, b, c = F[fi]
        return (a, b) == (u, v) or (b, c) == (u, v) or (c, a) == (u, v)

    for seed in range(m):
        if visited[seed]:
            continue
        visited[seed] = True
        dq = deque([seed])
        while dq:
            fi = dq.popleft()
            a, b, c = F[fi]
            for u, v in ((a, b), (b, c), (c, a)):
                for fj in edge_faces[(min(u, v), max(u, v))]:
                    if visited[fj]:
                        continue
                    # consistent neighbour traverses the shared edge as v->u
                    if has_directed(fj, u, v):
                        F[fj] = F[fj][::-1]
                        flips[fj] = True
                    visited[fj] = True
                    dq.append(fj)
    return (F, flips) if return_flips else F


_STITCH_TEX = None


def stitch_texture(size: int = 64) -> np.ndarray:
    """Procedural single-crochet tile (grayscale multiplier in [0, 1]).

    Two plump yarn legs form a "V" from the bottom centre to the top
    corners, with dark gaps between stitches and a dark groove along the row
    line, so individual stitches and rows can be counted on the model."""
    global _STITCH_TEX
    if _STITCH_TEX is not None and _STITCH_TEX.shape[0] == size:
        return _STITCH_TEX
    v, u = np.mgrid[0:size, 0:size] + 0.5
    u = u / size
    v = 1.0 - v / size  # image row 0 is the top of the tile (v = 1)

    def leg(x0, y0, x1, y1, width):
        dx, dy = x1 - x0, y1 - y0
        t = np.clip(((u - x0) * dx + (v - y0) * dy) / (dx * dx + dy * dy), 0, 1)
        d = np.hypot(u - (x0 + t * dx), v - (y0 + t * dy))
        prof = np.clip(1 - (d / width) ** 2, 0, 1)
        return np.sqrt(prof)  # rounded yarn cross-section

    left = leg(0.5, 0.1, 0.22, 0.88, 0.23)
    right = leg(0.5, 0.1, 0.78, 0.88, 0.23)
    yarn = np.maximum(left, right)
    # twist highlights along each leg
    tw = 0.9 + 0.1 * np.cos(2 * np.pi * (u * 3 + v * 5))
    tex = 0.5 + 0.5 * yarn * tw
    groove = np.clip(np.minimum(v, 1 - v) / 0.07, 0, 1)  # row lines
    tex *= 0.6 + 0.4 * groove
    _STITCH_TEX = np.clip(tex, 0, 1)
    return _STITCH_TEX


def surface_mesh(g: StitchGraph, pos: np.ndarray, shade_jitter: float = 0.035, seed: int = 0,
                 textured: bool = False) -> Mesh:
    """Smooth fabric surface; with ``textured`` every stitch cell carries a
    stitch texture so stitches and rows can be seen and counted."""
    meshes = []
    rng = np.random.default_rng(seed)
    for pg in g.parts:
        F, O, UV = part_surface_faces(g, pg, with_uv=True)
        if len(F) == 0:
            continue
        ids = np.unique(F)
        remap = -np.ones(len(g.nodes), dtype=np.int64)
        remap[ids] = np.arange(len(ids))
        V = pos[ids]
        Fl = remap[F]
        cols = np.array([parse_hex(g.nodes[o].color) for o in O])
        # gentle per-stitch brightness variation so individual stitches read
        jit = 1.0 + shade_jitter * (rng.random(len(g.nodes)) - 0.5) * 2
        cols = np.clip(cols * jit[O][:, None], 0, 1)
        m = Mesh(V, Fl, cols, uvs=UV if textured else None)
        m.compute_normals()
        meshes.append(m)
    out = Mesh.concat(meshes)
    if textured:
        out.texture = stitch_texture()
    return out


# -------------------------------------------------------------- yarn ----

def _tube(points: np.ndarray, radius: float, sides: int, color) -> tuple:
    """A tube along a polyline. Returns (V, F, colors)."""
    P = np.asarray(points, float)
    n = len(P)
    if n < 2:
        return None
    T = np.zeros_like(P)
    T[1:-1] = P[2:] - P[:-2]
    T[0] = P[1] - P[0]
    T[-1] = P[-1] - P[-2]
    T /= np.maximum(np.linalg.norm(T, axis=1, keepdims=True), 1e-9)
    ref = np.array([0.0, 0.0, 1.0]) if abs(T[0, 2]) < 0.9 else np.array([1.0, 0.0, 0.0])
    N0 = np.cross(T[0], ref)
    N0 /= np.linalg.norm(N0) + 1e-12
    Ns = [N0]
    for i in range(1, n):  # parallel transport frame
        v = Ns[-1] - np.dot(Ns[-1], T[i]) * T[i]
        ln = np.linalg.norm(v)
        Ns.append(v / ln if ln > 1e-9 else Ns[-1])
    Ns = np.array(Ns)
    Bs = np.cross(T, Ns)
    ang = np.linspace(0, 2 * np.pi, sides, endpoint=False)
    ca, sa = np.cos(ang), np.sin(ang)
    V = (P[:, None, :] + radius * (ca[None, :, None] * Ns[:, None, :] + sa[None, :, None] * Bs[:, None, :])).reshape(-1, 3)
    F = []
    for i in range(n - 1):
        for k in range(sides):
            a = i * sides + k
            b = i * sides + (k + 1) % sides
            c = (i + 1) * sides + k
            d = (i + 1) * sides + (k + 1) % sides
            F.append((a, b, d))
            F.append((a, d, c))
    # end caps
    capv = []
    for end, idx in ((0, 0), (n - 1, n - 1)):
        capv.append(P[idx])
    base = len(V)
    V = np.vstack([V, np.array(capv)])
    for k in range(sides):
        F.append((base, (k + 1) % sides, k))
        F.append((base + 1, (n - 1) * sides + k, (n - 1) * sides + (k + 1) % sides))
    F = np.array(F, dtype=np.int64)
    return V, F, np.tile(np.asarray(color, float), (len(F), 1))


def _bezier(p0, p1, p2, k=5):
    t = np.linspace(0, 1, k)[:, None]
    return (1 - t) ** 2 * p0 + 2 * (1 - t) * t * p1 + t ** 2 * p2


def yarn_mesh(g: StitchGraph, pos: np.ndarray, radius: float = 0.27, sides: int = 7,
              seed: int = 0, with_surface: bool = True) -> Mesh:
    """Stitch-level tube geometry.

    Each stitch is drawn as the familiar crochet "V": two plump yarn legs
    rising from the stitch it was worked into to the two top corners of the
    stitch.  Stitches nothing was worked into (the last row, chains) also
    show the loop across their top.
    """
    rng = np.random.default_rng(seed)
    surf = surface_mesh(g, pos, shade_jitter=0.0)
    node_n = np.zeros((len(g.nodes), 3))
    for pg in g.parts:
        F, _ = part_surface_faces(g, pg)
        if len(F):
            vn = vertex_normals(pos, F)
            used = np.unique(F)
            node_n[used] = vn[used]
    nodes = g.nodes
    has_child = np.zeros(len(nodes), bool)
    for nd in nodes:
        for p in nd.parents:
            has_child[p] = True
    Vs, Fs, Cs = [], [], []
    off = 0

    def push(res):
        nonlocal off
        if res is None:
            return
        V, F, C = res
        Vs.append(V)
        Fs.append(F + off)
        Cs.append(C)
        off += len(V)

    for pg in g.parts:
        for ri, row in enumerate(pg.rows):
            closed = pg.closed[ri]
            for k, s in enumerate(row):
                node = nodes[s]
                col = np.clip(np.array(parse_hex(node.color)) * (0.93 + 0.12 * rng.random()), 0, 1)
                p = pos[s]
                nrm = node_n[s]
                prev_id = row[k - 1] if k > 0 else (row[-1] if closed else None)
                next_id = row[k + 1] if k + 1 < len(row) else (row[0] if closed else None)
                if prev_id is not None and next_id is not None:
                    t = pos[next_id] - pos[prev_id]
                elif next_id is not None:
                    t = pos[next_id] - p
                elif prev_id is not None:
                    t = p - pos[prev_id]
                else:
                    t = np.array([1.0, 0, 0])
                t = t - np.dot(t, nrm) * nrm
                t = t / (np.linalg.norm(t) + 1e-9)
                w = node.width * 0.5
                lift = nrm * radius * 0.55
                left, right = p - t * w * 0.62 + lift, p + t * w * 0.62 + lift
                if node.kind == "ch" or not node.parents or not has_child[s]:
                    # visible top loop (open edge / chain)
                    push(_tube(_bezier(p - t * w * 0.9 + lift, p + lift * 1.5, p + t * w * 0.9 + lift, 5),
                               radius * 0.85, sides, col))
                if node.kind == "ch" or not node.parents:
                    continue
                base = pos[node.parents].mean(axis=0)
                base = base + 0.18 * (p - base) + lift
                bulge = nrm * radius * 0.9
                for top in (left, right):
                    mid = 0.5 * (base + top) + bulge + 0.12 * (top - p)
                    push(_tube(_bezier(base, mid, top, 5), radius, sides, col))
    if not Vs:
        return surf
    yarn = Mesh(np.vstack(Vs), np.vstack(Fs), np.vstack(Cs))
    yarn.compute_normals()
    if with_surface:
        # the fabric underneath, darker, fills the gaps between loops
        surf.face_colors = surf.face_colors * 0.6
        return Mesh.concat([surf, yarn])
    return yarn
