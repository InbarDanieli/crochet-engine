"""crochet-engine: crochet pattern -> 3D model -> renders and similarity scores."""

from .compare import compare_models, compare_to_image, evaluate
from .export import export_model
from .graph import StitchGraph, build_graph
from .ir import Pattern, pattern_from_dict, pattern_to_dict
from .model import CrochetModel, build_model
from .parser import loads, parse_pattern
from .render import render
from .solver import SolverConfig, solve

__version__ = "0.1.0"

__all__ = [
    "compare_models", "compare_to_image", "evaluate", "export_model",
    "CrochetModel", "Pattern", "SolverConfig", "StitchGraph", "build_graph", "build_model",
    "loads", "parse_pattern", "pattern_from_dict", "pattern_to_dict", "render", "solve",
]
