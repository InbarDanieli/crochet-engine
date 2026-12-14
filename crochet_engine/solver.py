"""Recover the 3D shape of the fabric from the stitch graph.

Two stages:

1. **Initial layout.**  Work in the round is laid out as a stack of rings
   (circles, or "stadium" ovals when started on a chain).  Each ring's
   circumference comes from its stitch count, and the ring sits one stitch
   height (along the fabric) above the previous one, which gives the
   classic results directly: 6 increases per round of sc stays flat, no
   increases makes a tube, decreases close it up, too many increases
   ruffles.  Work in rows is laid out flat.

2. **Relaxation.**  A position-based-dynamics spring system refines that
   guess.  Springs hold neighbouring stitches one stitch-width apart and a
   stitch one stitch-height above the stitch(es) it was worked into; weak
   bending springs keep columns of stitches straight (or folded at 90° for
   back/front-loop-only rounds); stuffed parts get an outward pressure.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .graph import PartGraph, StitchGraph
from .mesh import part_surface_faces

TWO_PI = 2 * np.pi


@dataclass
class SolverConfig:
    iterations: int = 1500
    flatten: float = 0.02  # pieces that start flat lie on a table (gentle pull to their plane)
    pressure: float = 0.008  # outward push for stuffed parts (fraction of stitch height per step)
    column_stiffness: float = 0.05
    row_bend_stiffness: float = 0.06
    fold_stiffness: float = 0.6
    omega: float = 1.6  # Jacobi over-relaxation factor (< 2)
    compress_softness: float = 0.3  # fabric bunches up more easily than it stretches
    seed: int = 0


# ------------------------------------------------------------ layout ----

def _stadium(u: np.ndarray, L: float, r: float) -> np.ndarray:
    """Points on a stadium (two half circles joined by straight segments of length L)."""
    r = max(r, 1e-3)
    P = 2 * L + TWO_PI * r / 1.0
    s = (np.asarray(u) % 1.0) * P
    x = np.empty_like(s)
    y = np.empty_like(s)
    a = s < L
    x[a], y[a] = L / 2 - s[a], -r
    b = (s >= L) & (s < L + np.pi * r)
    phi = -np.pi / 2 - (s[b] - L) / r
    x[b], y[b] = -L / 2 + r * np.cos(phi), r * np.sin(phi)
    c = (s >= L + np.pi * r) & (s < 2 * L + np.pi * r)
    x[c], y[c] = -L / 2 + (s[c] - L - np.pi * r), r
    d = s >= 2 * L + np.pi * r
    phi = np.pi / 2 - (s[d] - 2 * L - np.pi * r) / r
    x[d], y[d] = L / 2 + r * np.cos(phi), r * np.sin(phi)
    return np.stack([x, y], axis=1)


def _circmean(u: np.ndarray) -> float:
    a = np.asarray(u) * TWO_PI
    return (np.arctan2(np.sin(a).mean(), np.cos(a).mean()) / TWO_PI) % 1.0


def _init_round(g: StitchGraph, pg: PartGraph, pos: np.ndarray, rng) -> None:
    nodes = g.nodes
    u = {}
    L = 0.0
    r_prev, z_prev = 0.0, 0.0
    start = 0
    wave_f = None
    if pg.foundation == "ring" and pg.anchor is not None:
        pos[pg.anchor] = (0, 0, 0)
    elif pg.foundation == "chain_ring":
        chain = pg.rows[0]
        c = len(chain)
        r_prev = c * nodes[chain[0]].width / TWO_PI
        for k, nid in enumerate(chain):
            u[nid] = k / c
        xy = _stadium(np.array([u[n] for n in chain]), 0, r_prev)
        pos[chain, :2] = xy
        pos[chain, 2] = 0
        start = 1
    elif pg.foundation == "oval":
        chain = pg.rows[0]
        m = len(chain)
        wch = nodes[chain[0]].width
        L = max(m - 2, 0) * wch
        for k, nid in enumerate(chain):
            pos[nid] = (-L / 2 + k * wch, 0, 0)
        start = 1

    amp_prev = 0.0
    for ri in range(start, len(pg.rows)):
        row = pg.rows[ri]
        n = len(row)
        W = sum(nodes[s].width for s in row)
        hs = [nodes[s].height for s in row if nodes[s].kind != "ch"]
        h = float(np.mean(hs)) if hs else 0.5
        closed = pg.closed[ri]
        # --- angular parameter of each stitch -------------------------
        u0 = []
        for s in row:
            ps = [p for p in nodes[s].parents if p in u]
            u0.append(_circmean([u[p] for p in ps]) if ps else None)
        known = [k for k, v in enumerate(u0) if v is not None]
        if not known:
            uk = (np.arange(n) / n) if closed or ri == start else (np.arange(n) / max(n, 1))
            if pg.foundation == "ring":
                uk = uk + 0.5 / n
        else:
            diffs = []
            for a, b in zip(known, known[1:]):
                d = (u0[b] - u0[a] + 0.5) % 1.0 - 0.5
                diffs.append(d)
            sign = -1.0 if diffs and np.sum(diffs) < 0 else 1.0
            ks = np.arange(n)
            if closed:
                step = 1.0 / n
            else:
                per_prev = 2 * L + TWO_PI * max(r_prev, 1e-3)
                step = 1.0 / max(per_prev / max(np.mean([nodes[s].width for s in row]), 1e-3), n)
            off = _circmean(np.array([u0[k] for k in known]) - sign * step * np.array(known))
            uk = (off + sign * step * ks) % 1.0
        for s, val in zip(row, uk):
            u[s] = float(val)
        # --- radius / height of this ring -----------------------------
        if closed:
            r_nat = max((W - 2 * L) / TWO_PI, 0.02)
        else:
            r_nat = r_prev
        dr = r_nat - r_prev
        amp = amp_prev
        if abs(dr) <= h:
            r = r_nat
            dz = np.sqrt(max(h * h - dr * dr, 0.0))
        elif h < dr <= 1.06 * h:  # (practically) flat
            r = r_nat
            dz = 0.0
        elif dr > h:
            r = r_prev + h
            dz = 0.0
            P = 2 * L + TWO_PI * r
            excess = W / P
            if wave_f is None:
                wave_f = max(3, int(round(n / 10)))
            amp = max(amp_prev, P / (TWO_PI * wave_f) * np.sqrt(max(2 * (excess ** 2 - 1), 0)))
        else:
            r = max(r_prev - h, 0.02)
            dz = 0.0
        z = z_prev + dz
        xy = _stadium(uk, L, r)
        pos[row, 0] = xy[:, 0]
        pos[row, 1] = xy[:, 1]
        pos[row, 2] = z + (amp * np.sin(TWO_PI * (wave_f or 0) * uk) if amp > 0 else 0)
        r_prev, z_prev, amp_prev = r, z, amp
    if pg.closer is not None:
        last = pg.rows[-1]
        pos[pg.closer] = pos[last].mean(axis=0) + np.array([0, 0, 0.3])


def _init_flat(g: StitchGraph, pg: PartGraph, pos: np.ndarray, rng) -> None:
    nodes = g.nodes
    y_prev = 0.0
    start = 0
    if pg.foundation == "chain":
        chain = pg.rows[0]
        for k, nid in enumerate(chain):
            pos[nid] = (k * nodes[nid].width, 0, 0)
        start = 1
    elif pg.anchor is not None:
        pos[pg.anchor] = (0, 0, 0)
    sign_prev = 1.0
    wave_f = None
    for ri in range(start, len(pg.rows)):
        row = pg.rows[ri]
        n = len(row)
        hs = [nodes[s].height for s in row if nodes[s].kind != "ch"]
        h = float(np.mean(hs)) if hs else 0.5
        x0 = []
        for s in row:
            ps = nodes[s].parents
            x0.append(float(pos[ps, 0].mean()) if ps else None)
        known = [k for k, v in enumerate(x0) if v is not None]
        if len(known) >= 2 and x0[known[-1]] != x0[known[0]]:
            sign = 1.0 if x0[known[-1]] > x0[known[0]] else -1.0
        else:
            sign = -sign_prev
        widths = np.array([nodes[s].width for s in row])
        cum = np.cumsum(widths) - widths / 2
        total = widths.sum()
        c = float(np.mean([x0[k] for k in known])) if known else 0.0
        xs = c + sign * (cum - total / 2)
        span = (max(x0[k] for k in known) - min(x0[k] for k in known) + 1.0) if known else total
        y = y_prev + h
        z = np.zeros(n)
        if total > 1.5 * span and known:
            if wave_f is None:
                wave_f = max(2, int(round(n / 8)))
            amp = span / (TWO_PI * wave_f) * np.sqrt(max(2 * ((total / span) ** 2 - 1), 0))
            z = amp * np.sin(TWO_PI * wave_f * (xs - xs.min()) / max(total, 1e-6))
        pos[row, 0] = xs
        pos[row, 1] = y
        pos[row, 2] = z
        y_prev = y
        sign_prev = sign
    if pg.closer is not None:
        pos[pg.closer] = pos[pg.rows[-1]].mean(axis=0)


# ----------------------------------------------------------- springs ----

def _part_springs(g: StitchGraph, pg: PartGraph, pos: np.ndarray, cfg: SolverConfig):
    nodes = g.nodes
    I, J, R, K, S = [], [], [], [], []

    def add(a, b, rest, k, soft=1.0):
        if a != b:
            I.append(a)
            J.append(b)
            R.append(rest)
            K.append(k)
            S.append(soft)

    # stitches sharing a parent (increases) fan out: index of each child among its siblings
    sib_pos: dict = {}
    for row in pg.rows:
        k = 0
        while k < len(row):
            j = k
            while j + 1 < len(row) and nodes[row[j + 1]].parents and nodes[row[j + 1]].parents == nodes[row[k]].parents:
                j += 1
            m = j - k + 1
            for q in range(k, j + 1):
                sib_pos[row[q]] = (q - k) - (m - 1) / 2
            k = j + 1

    for ri, row in enumerate(pg.rows):
        for a, b in zip(row, row[1:]):
            add(a, b, 0.5 * (nodes[a].width + nodes[b].width), 1.0, cfg.compress_softness)
        if pg.closed[ri] and len(row) >= 3:
            add(row[-1], row[0], 0.5 * (nodes[row[-1]].width + nodes[row[0]].width), 1.0,
                cfg.compress_softness)
        # weak row bending: keep the curvature of the initial layout
        seq = row + (row[:2] if pg.closed[ri] and len(row) >= 4 else [])
        for a, b in zip(seq, seq[2:]):
            add(a, b, float(np.linalg.norm(pos[a] - pos[b])), cfg.row_bend_stiffness, cfg.compress_softness)
        for s in row:
            node = nodes[s]
            ps = node.parents
            if not ps:
                continue
            h = node.height
            k = len(ps)
            sib = sib_pos.get(s, 0.0) * node.width
            for j, p in enumerate(ps):
                if nodes[p].kind == "ring":
                    add(s, p, h, 1.0, 0.6)
                    continue
                off = (j - (k - 1) / 2) * nodes[p].width - sib
                add(s, p, float(np.hypot(h, off)), 1.0, 0.6)
            # column bending: stitch -> grandparent
            p = ps[len(ps) // 2]
            gps = nodes[p].parents
            if gps:
                gp = gps[len(gps) // 2]
                hp = nodes[p].height
                if node.loop in ("blo", "flo"):
                    add(s, gp, float(np.hypot(h, hp)), cfg.fold_stiffness)
                else:
                    # straight column, allowing the lean of the initial layout (edge increases)
                    add(s, gp, max(h + hp, float(np.linalg.norm(pos[s] - pos[gp]))) if pg.mode == "row"
                        else h + hp, cfg.column_stiffness)
    if pg.closer is not None:
        last = pg.rows[-1]
        h = np.mean([nodes[s].height for s in last])
        for s in last:
            add(pg.closer, s, 0.45 * h, 1.0)
    return I, J, R, K, S


def _relax(pos: np.ndarray, I, J, R, K, S, faces, cfg: SolverConfig, stuffed: bool,
           fixed: np.ndarray | None = None, h_ref: float = 1.0) -> np.ndarray:
    x = pos.copy()
    n = len(x)
    I = np.asarray(I, np.int64)
    J = np.asarray(J, np.int64)
    R = np.asarray(R, float)
    K = np.asarray(K, float)
    S = np.asarray(S, float)
    wsum = np.bincount(I, K, n) + np.bincount(J, K, n)
    wsum = np.maximum(wsum, 1e-9)
    use_p = stuffed and faces is not None and len(faces) > 0 and cfg.pressure > 0
    zspan = float(np.ptp(pos[:, 2])) if n else 0.0
    flat_z = float(np.median(pos[:, 2])) if (not stuffed and zspan < 0.3 * h_ref and cfg.flatten > 0) else None
    for it in range(cfg.iterations):
        if use_p:
            # pressure ramps up during the first half of the run
            ramp = min(1.0, 2.0 * it / max(cfg.iterations, 1))
            v0, v1, v2 = x[faces[:, 0]], x[faces[:, 1]], x[faces[:, 2]]
            fn = np.cross(v1 - v0, v2 - v0)
            # keep normals pointing outwards (positive enclosed volume)
            vol = np.einsum("ij,ij->i", v0 - x.mean(0), fn).sum()
            if vol < 0:
                fn = -fn
            vn = np.zeros_like(x)
            for k in range(3):
                for d in range(3):
                    vn[:, d] += np.bincount(faces[:, k], fn[:, d], n)
            ln = np.linalg.norm(vn, axis=1, keepdims=True)
            x += cfg.pressure * h_ref * ramp * vn / np.maximum(ln, 1e-9) * (ln > 1e-9)
        d = x[J] - x[I]
        L = np.linalg.norm(d, axis=1)
        C = (L - R) / np.maximum(L, 1e-9)
        Ke = np.where(C < 0, K * S, K)
        corr = (0.5 * Ke * C)[:, None] * d
        delta = np.zeros_like(x)
        for dim in range(3):
            delta[:, dim] = np.bincount(I, corr[:, dim], n) - np.bincount(J, corr[:, dim], n)
        x += cfg.omega * delta / wsum[:, None]
        if flat_z is not None:
            x[:, 2] -= cfg.flatten * (x[:, 2] - flat_z)
        if fixed is not None:
            x[fixed] = pos[fixed]
    return x


def solve_part(g: StitchGraph, pg: PartGraph, cfg: SolverConfig | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Return (node ids, positions) for one part in its local frame."""
    cfg = cfg or SolverConfig()
    rng = np.random.default_rng(cfg.seed + pg.index)
    pos = np.zeros((len(g.nodes), 3))
    if pg.mode == "round" or pg.foundation == "ring":
        _init_round(g, pg, pos, rng)
    else:
        _init_flat(g, pg, pos, rng)
    ids = [n for row in pg.rows for n in row]
    if pg.anchor is not None:
        ids.append(pg.anchor)
    if pg.closer is not None:
        ids.append(pg.closer)
    ids = np.array(sorted(set(ids)), dtype=np.int64)
    pos[ids] += rng.normal(scale=0.01, size=(len(ids), 3))
    I, J, R, K, S = _part_springs(g, pg, pos, cfg)
    if not I:
        return ids, pos[ids]
    remap = -np.ones(len(g.nodes), np.int64)
    remap[ids] = np.arange(len(ids))
    F, _ = part_surface_faces(g, pg)
    Fl = remap[F] if len(F) else None
    hs = [g.nodes[i].height for i in ids if g.nodes[i].height > 0]
    local = _relax(pos[ids], remap[I], remap[J], R, K, S, Fl, cfg, pg.stuffed,
                   h_ref=float(np.mean(hs)) if hs else 1.0)
    return ids, local


def _rotation_matrix(rx: float, ry: float, rz: float) -> np.ndarray:
    rx, ry, rz = np.radians([rx, ry, rz])
    Rx = np.array([[1, 0, 0], [0, np.cos(rx), -np.sin(rx)], [0, np.sin(rx), np.cos(rx)]])
    Ry = np.array([[np.cos(ry), 0, np.sin(ry)], [0, 1, 0], [-np.sin(ry), 0, np.cos(ry)]])
    Rz = np.array([[np.cos(rz), -np.sin(rz), 0], [np.sin(rz), np.cos(rz), 0], [0, 0, 1]])
    return Rz @ Ry @ Rx


def solve(g: StitchGraph, cfg: SolverConfig | None = None) -> np.ndarray:
    """Solve every part and place them in a shared world frame (z up)."""
    cfg = cfg or SolverConfig()
    pos = np.zeros((len(g.nodes), 3))
    cursor_x = 0.0
    for pg in g.parts:
        ids, local = solve_part(g, pg, cfg)
        if pg.mode == "row" and pg.foundation != "ring":
            # flat pieces: lay them in the x/z plane facing the default camera
            local = local[:, [0, 2, 1]] * np.array([1, -1, 1])
        if pg.position is not None or pg.rotation is not None:
            # position / rotation are about the centre of the part's bounding box
            local = local - (local.min(0) + local.max(0)) / 2
        if pg.rotation is not None:
            local = local @ _rotation_matrix(*pg.rotation).T
        if pg.position is not None:
            local = local + np.asarray(pg.position, float)
        elif len(g.parts) > 1:
            lo, hi = local.min(0), local.max(0)
            local = local + np.array([cursor_x - lo[0], -(lo[1] + hi[1]) / 2, -lo[2]])
            cursor_x += (hi[0] - lo[0]) + 2.0
        pos[ids] = local
    return pos
