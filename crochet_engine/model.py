"""High-level API: pattern text/JSON -> solved 3D model."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import numpy as np

from .graph import StitchGraph, build_graph
from .ir import Pattern, pattern_to_dict
from .mesh import Mesh, surface_mesh, yarn_mesh
from .parser import loads
from .render import NAMED_VIEWS, RenderResult, contact_sheet, render
from .solver import SolverConfig, solve


@dataclass
class CrochetModel:
    pattern: Pattern
    graph: StitchGraph
    positions: np.ndarray
    _meshes: dict = field(default_factory=dict, repr=False)

    # ---- geometry -------------------------------------------------------
    def mesh(self, style: str = "surface") -> Mesh:
        """style: 'stitch' (fabric with a stitch texture: every stitch and row
        visible and countable), 'yarn' (3D tube loops per stitch) or 'surface'
        (smooth, untextured; used for shape metrics)."""
        if style not in self._meshes:
            if style == "surface":
                self._meshes[style] = surface_mesh(self.graph, self.positions)
            elif style == "stitch":
                self._meshes[style] = surface_mesh(self.graph, self.positions, shade_jitter=0.0,
                                                   textured=True)
            elif style == "yarn":
                self._meshes[style] = yarn_mesh(self.graph, self.positions)
            else:
                raise ValueError(f"unknown style {style!r} (use 'stitch', 'yarn' or 'surface')")
        return self._meshes[style]

    def stitch_positions(self) -> np.ndarray:
        """(n, 3) positions of real stitches (no virtual ring / closing nodes)."""
        ids = [n.id for n in self.graph.nodes if n.kind not in ("ring", "close")]
        return self.positions[ids]

    def dimensions(self) -> dict:
        P = self.stitch_positions()
        if len(P) == 0:
            return {"x": 0.0, "y": 0.0, "z": 0.0}
        ext = P.max(0) - P.min(0)
        return {"x": float(ext[0]), "y": float(ext[1]), "z": float(ext[2])}

    # ---- rendering ------------------------------------------------------
    def render(self, view="iso", size: int = 512, style: str = "stitch", **kw) -> RenderResult:
        return render(self.mesh(style), view, size=size, **kw)

    def render_sheet(self, views=("front", "right", "top", "iso"), size: int = 320,
                     style: str = "stitch", cols: Optional[int] = None):
        mesh = self.mesh(style)
        lo, hi = mesh.bounds()
        center = (lo + hi) / 2
        radius = float(np.linalg.norm(mesh.vertices - center, axis=1).max())
        res = [render(mesh, v, size=size, center=center, radius=radius) for v in views]
        labels = [v if isinstance(v, str) else f"az {v[0]:.0f} el {v[1]:.0f}" for v in views]
        return contact_sheet(res, labels, cols=cols)

    # ---- reporting ------------------------------------------------------
    @property
    def diagnostics(self) -> list:
        return self.graph.diagnostics

    @property
    def ok(self) -> bool:
        return not self.graph.errors

    def report(self) -> dict:
        out = self.graph.summary()
        out["name"] = self.pattern.name
        out["dimensions_in_stitches"] = self.dimensions()
        return out

    def to_ir(self) -> dict:
        return pattern_to_dict(self.pattern)


def build_model(pattern, config: Optional[SolverConfig] = None) -> CrochetModel:
    """Parse (if needed), build the stitch graph and solve the 3D shape.

    `pattern` may be pattern text, a JSON string, a dict in the IR format,
    or a Pattern object.
    """
    pat = loads(pattern)
    g = build_graph(pat)
    pos = solve(g, config)
    return CrochetModel(pat, g, pos)


__all__ = ["CrochetModel", "build_model", "NAMED_VIEWS"]
