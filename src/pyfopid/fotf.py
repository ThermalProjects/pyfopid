"""Fractional-order transfer functions (FOTF).

    G(s) = (b_1 s^beta_1 + ... + b_m s^beta_m) / (a_1 s^alpha_1 + ... + a_n s^alpha_n)

Provides exact frequency responses, time responses by the Grünwald-Letnikov
(GL) method, block-diagram algebra (series, parallel, feedback), stability
analysis for commensurate-order systems (Matignon's theorem) and Oustaloup
rational approximations.

Time-domain simulation
----------------------
With zero initial conditions, the GL discretisation of

    sum_i a_i D^{alpha_i} y = sum_i b_i D^{beta_i} u

on a uniform grid t_k = k h gives

    sum_i a_i h^{-alpha_i} sum_{j=0}^{k} w_j(alpha_i) y_{k-j}
        = sum_i b_i h^{-beta_i} sum_{j=0}^{k} w_j(beta_i) u_{k-j},

which is solved for y_k sample by sample. This is the first-order scheme of
Xue (2017, *Fractional-Order Control Systems*, De Gruyter) also used by FOMCON.
"""

from __future__ import annotations

import math
from fractions import Fraction
from numbers import Real

import numpy as np
from numpy.typing import ArrayLike, NDArray

from .approx import oustaloup
from .operators import gl_weights

__all__ = ["FOTF", "fopid_fotf"]

_ORDER_DECIMALS = 12  # orders are rounded to this many decimals when merged


def _terms(coeffs: ArrayLike, orders: ArrayLike) -> dict[float, float]:
    c = np.atleast_1d(np.asarray(coeffs, dtype=float))
    o = np.atleast_1d(np.asarray(orders, dtype=float))
    if c.shape != o.shape:
        raise ValueError("coefficients and orders must have the same length")
    out: dict[float, float] = {}
    for ci, oi in zip(c, o):
        key = round(float(oi), _ORDER_DECIMALS) + 0.0
        out[key] = out.get(key, 0.0) + float(ci)
    out = {k: v for k, v in out.items() if v != 0.0}
    return out or {0.0: 0.0}


def _mul(p: dict[float, float], q: dict[float, float]) -> dict[float, float]:
    out: dict[float, float] = {}
    for a, ca in p.items():
        for b, cb in q.items():
            key = round(a + b, _ORDER_DECIMALS) + 0.0
            out[key] = out.get(key, 0.0) + ca * cb
    out = {k: v for k, v in out.items() if v != 0.0}
    return out or {0.0: 0.0}


def _add(p: dict[float, float], q: dict[float, float]) -> dict[float, float]:
    out = dict(p)
    for k, v in q.items():
        out[k] = out.get(k, 0.0) + v
    out = {k: v for k, v in out.items() if v != 0.0}
    return out or {0.0: 0.0}


def _normalise(num: dict[float, float], den: dict[float, float]):
    """Multiply num and den by s^-m so that every order is >= 0 (same G(s))."""
    m = min(min(num), min(den))
    if m >= 0:
        return num, den
    shift = lambda p: {round(k - m, _ORDER_DECIMALS) + 0.0: v for k, v in p.items()}
    return shift(num), shift(den)


def _eval(p: dict[float, float], s: NDArray[np.complex128]) -> NDArray[np.complex128]:
    out = np.zeros_like(s, dtype=complex)
    for order, c in p.items():
        out += c * s**order
    return out


def _gl_kernel(p: dict[float, float], h: float, n: int) -> NDArray[np.float64]:
    """Combined GL weights sum_i c_i h^{-order_i} w(order_i) of length n."""
    k = np.zeros(n)
    for order, c in p.items():
        k += c * h ** (-order) * gl_weights(order, n)
    return k


class FOTF:
    """Fractional-order transfer function ``num(s) / den(s)``.

    Negative orders are allowed on input (e.g. ``s**-0.7``); numerator and
    denominator are then multiplied by the same power of ``s`` so that every
    stored order is non-negative.

    Parameters
    ----------
    num_coeffs, num_orders : array_like
        Numerator coefficients b_i and orders beta_i.
    den_coeffs, den_orders : array_like
        Denominator coefficients a_i and orders alpha_i.

    Examples
    --------
    >>> G = FOTF([1.0], [0.0], [0.8, 0.5, 1.0], [2.2, 0.9, 0.0])
    >>> s = FOTF.s()
    >>> H = 1 / (0.8 * s**2.2 + 0.5 * s**0.9 + 1)
    >>> bool(np.allclose(G.freqresp([1.0]), H.freqresp([1.0])))
    True
    """

    def __init__(
        self,
        num_coeffs: ArrayLike,
        num_orders: ArrayLike,
        den_coeffs: ArrayLike = (1.0,),
        den_orders: ArrayLike = (0.0,),
    ) -> None:
        self._num, self._den = _normalise(_terms(num_coeffs, num_orders), _terms(den_coeffs, den_orders))
        if all(v == 0.0 for v in self._den.values()):
            raise ValueError("denominator cannot be zero")

    # ------------------------------------------------------------ builders
    @classmethod
    def _from_terms(cls, num: dict[float, float], den: dict[float, float]) -> "FOTF":
        obj = cls.__new__(cls)
        obj._num, obj._den = _normalise(dict(num), dict(den))
        return obj

    @classmethod
    def s(cls) -> "FOTF":
        """The Laplace variable ``s`` as an FOTF (use ``s**alpha`` for powers)."""
        return cls([1.0], [1.0])

    @classmethod
    def gain(cls, k: float) -> "FOTF":
        return cls([float(k)], [0.0])

    # ---------------------------------------------------------- properties
    @property
    def num(self) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        """Numerator ``(coeffs, orders)`` sorted by decreasing order."""
        return self._as_arrays(self._num)

    @property
    def den(self) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        """Denominator ``(coeffs, orders)`` sorted by decreasing order."""
        return self._as_arrays(self._den)

    @staticmethod
    def _as_arrays(p):
        orders = np.array(sorted(p, reverse=True))
        return np.array([p[o] for o in orders]), orders

    # ------------------------------------------------------------ algebra
    @staticmethod
    def _coerce(other) -> "FOTF":
        if isinstance(other, FOTF):
            return other
        if isinstance(other, Real):
            return FOTF.gain(float(other))
        return NotImplemented

    def __add__(self, other):
        o = self._coerce(other)
        if o is NotImplemented:
            return o
        num = _add(_mul(self._num, o._den), _mul(o._num, self._den))
        return FOTF._from_terms(num, _mul(self._den, o._den))

    __radd__ = __add__

    def __neg__(self):
        return FOTF._from_terms({k: -v for k, v in self._num.items()}, self._den)

    def __sub__(self, other):
        o = self._coerce(other)
        if o is NotImplemented:
            return o
        return self + (-o)

    def __rsub__(self, other):
        return (-self) + other

    def __mul__(self, other):
        o = self._coerce(other)
        if o is NotImplemented:
            return o
        return FOTF._from_terms(_mul(self._num, o._num), _mul(self._den, o._den))

    __rmul__ = __mul__

    def __truediv__(self, other):
        o = self._coerce(other)
        if o is NotImplemented:
            return o
        if all(v == 0.0 for v in o._num.values()):
            raise ZeroDivisionError("division by a zero FOTF")
        return FOTF._from_terms(_mul(self._num, o._den), _mul(self._den, o._num))

    def __rtruediv__(self, other):
        o = self._coerce(other)
        if o is NotImplemented:
            return o
        return o / self

    def __pow__(self, alpha: float):
        """Real power, allowed for monomials ``c s^beta`` (e.g. ``s**0.5``)."""
        if len(self._num) == 1 and len(self._den) == 1:
            (bn, cn), = self._num.items()
            (bd, cd), = self._den.items()
            if cn / cd < 0 and not float(alpha).is_integer():
                raise ValueError("non-integer power of a negative gain")
            return FOTF([(cn / cd) ** alpha], [(bn - bd) * alpha])
        if float(alpha).is_integer() and alpha >= 0:
            out = FOTF.gain(1.0)
            for _ in range(int(alpha)):
                out = out * self
            return out
        raise ValueError("non-integer powers are only defined for monomials c*s^beta")

    def feedback(self, other: "FOTF | float" = 1.0, sign: int = -1) -> "FOTF":
        """Closed loop ``G / (1 - sign * G * H)`` (negative feedback by default)."""
        h = self._coerce(other)
        num = _mul(self._num, h._den)
        den = _add(_mul(self._den, h._den), {k: -sign * v for k, v in _mul(self._num, h._num).items()})
        return FOTF._from_terms(num, den)

    # ---------------------------------------------------------- frequency
    def freqresp(self, omega: ArrayLike) -> NDArray[np.complex128]:
        """Exact frequency response ``G(j omega)``."""
        s = 1j * np.asarray(omega, dtype=float)
        return _eval(self._num, s) / _eval(self._den, s)

    def bode(self, omega: ArrayLike) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        """Magnitude (dB) and unwrapped phase (degrees) at ``omega`` (rad/s)."""
        h = self.freqresp(omega)
        return 20 * np.log10(np.abs(h)), np.degrees(np.unwrap(np.angle(h)))

    def __call__(self, s: ArrayLike):
        s = np.asarray(s, dtype=complex)
        return _eval(self._num, s) / _eval(self._den, s)

    # --------------------------------------------------------------- time
    def lsim(self, u: ArrayLike, t: ArrayLike) -> NDArray[np.float64]:
        """Time response to input ``u`` on the uniform grid ``t`` (zero initial conditions).

        Uses the GL scheme described in the module docstring (first order in
        the step, full memory).
        """
        t = np.asarray(t, dtype=float)
        u = np.asarray(u, dtype=float)
        if t.ndim != 1 or u.shape != t.shape:
            raise ValueError("t and u must be 1-D arrays of equal length")
        n = t.size
        if n < 2:
            raise ValueError("need at least two samples")
        h = t[1] - t[0]
        if h <= 0 or not np.allclose(np.diff(t), h, rtol=1e-6, atol=0):
            raise ValueError("t must be uniformly spaced and increasing")
        W = _gl_kernel(self._den, h, n)
        V = _gl_kernel(self._num, h, n)
        if W[0] == 0.0:
            raise ValueError("denominator has no GL leading term; system not simulable")
        r = np.convolve(u, V)[:n]
        y = np.zeros(n)
        Wr = W[1:]
        for k in range(n):
            acc = r[k]
            if k:
                acc -= Wr[:k] @ y[k - 1 :: -1]
            y[k] = acc / W[0]
        return y

    def step(self, t: ArrayLike) -> NDArray[np.float64]:
        """Unit-step response on the uniform grid ``t``."""
        t = np.asarray(t, dtype=float)
        return self.lsim(np.ones_like(t), t)

    def impulse(self, t: ArrayLike) -> NDArray[np.float64]:
        """Impulse response (discrete impulse of area one at t = 0)."""
        t = np.asarray(t, dtype=float)
        u = np.zeros_like(t)
        u[0] = 1.0 / (t[1] - t[0])
        return self.lsim(u, t)

    # ---------------------------------------------------------- stability
    def commensurate_order(self, max_denominator: int = 100) -> float:
        """Largest q such that every denominator order is an integer multiple of q."""
        fracs = [Fraction(o).limit_denominator(max_denominator) for o in self._den if o != 0]
        if not fracs:
            return 1.0
        num_gcd = 0
        lcm_den = 1
        for f in fracs:
            lcm_den = lcm_den * f.denominator // math.gcd(lcm_den, f.denominator)
        for f in fracs:
            num_gcd = math.gcd(num_gcd, int(f * lcm_den))
        return num_gcd / lcm_den

    def poles_lambda(self, max_denominator: int = 100) -> tuple[NDArray[np.complex128], float]:
        """Roots of the denominator in the variable ``lambda = s^q``, and ``q``."""
        q = self.commensurate_order(max_denominator)
        degree = {round(o / q): c for o, c in self._den.items()}
        n = max(degree)
        poly = np.zeros(n + 1)
        for k, c in degree.items():
            poly[n - k] += c
        return np.roots(poly), q

    def is_stable(self, max_denominator: int = 100) -> bool:
        """BIBO stability of a commensurate-order system (Matignon, 1996).

        Stable if and only if every root ``lambda`` of the denominator in
        ``lambda = s^q`` satisfies ``|arg(lambda)| > q * pi / 2``. Orders are
        rationalised with denominators up to ``max_denominator``.
        """
        roots, q = self.poles_lambda(max_denominator)
        if roots.size == 0:
            return True
        return bool(np.all(np.abs(np.angle(roots)) > q * np.pi / 2 + 1e-12))

    # ------------------------------------------------------ approximation
    def oustaloup(self, wb: float = 1e-3, wh: float = 1e3, N: int = 5):
        """Integer-order approximation as a :class:`control.TransferFunction`.

        Every ``s^alpha`` term is replaced by its Oustaloup approximation in
        ``[wb, wh]`` (integer parts exact), then the numerator and denominator
        sums are formed and divided.
        """
        import control

        def approx(p):
            out = control.tf([0.0], [1.0])
            for order, c in p.items():
                out = out + c * oustaloup(order, wb, wh, N)
            return out

        return control.minreal(approx(self._num) / approx(self._den), verbose=False)

    # ---------------------------------------------------------------- misc
    def __repr__(self) -> str:
        def fmt(p):
            parts = []
            for o in sorted(p, reverse=True):
                c = p[o]
                parts.append(f"{c:g}" if o == 0 else f"{c:g} s^{o:g}")
            return " + ".join(parts).replace("+ -", "- ")

        return f"FOTF(({fmt(self._num)}) / ({fmt(self._den)}))"


def fopid_fotf(kp: float, ki: float, kd: float, lam: float, mu: float) -> FOTF:
    """FOTF of the ideal controller ``Kp + Ki s^-lam + Kd s^mu``."""
    s = FOTF.s()
    return kp + ki * s ** (-lam) + kd * s**mu
