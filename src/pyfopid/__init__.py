"""pyfopid: fractional-order modelling and control in Python."""

from .approx import ZPK, freqresp_zpk, oustaloup
from .controller import FOPID
from .fotf import FOTF, fopid_fotf
from .operators import caputo_derivative, fractional_integral, gl_derivative, gl_weights

__version__ = "0.1.0"

__all__ = [
    "FOPID",
    "FOTF",
    "ZPK",
    "caputo_derivative",
    "fopid_fotf",
    "fractional_integral",
    "freqresp_zpk",
    "gl_derivative",
    "gl_weights",
    "oustaloup",
    "__version__",
]
