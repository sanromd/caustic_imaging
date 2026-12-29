"""caustic: design and verify refractive caustic lenses (freeform surfaces that project an image)."""
from .ot import Grid, solve_ot
from .lens import LensSpec, design_lens
from .trace import trace_lens, irradiance
from .targets import load_image, builtin_target, BUILTIN_TARGETS

__all__ = ["Grid", "solve_ot", "LensSpec", "design_lens", "trace_lens", "irradiance",
           "load_image", "builtin_target", "BUILTIN_TARGETS"]
__version__ = "0.1.0"
