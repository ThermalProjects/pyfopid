# Changelog

## Unreleased

- New `fotf` module with the `FOTF` class for fractional-order transfer functions with real orders:
  - algebra (`+`, `-`, `*`, `/`, powers of `s`) and `feedback`;
  - exact frequency response (`freqresp`, `bode`);
  - time responses by Grünwald–Letnikov (`lsim`, `step`, `impulse`);
  - stability test for commensurate orders (Matignon);
  - Oustaloup approximation to a `control.TransferFunction`.
- `fopid_fotf` and `FOPID.to_fotf()` return the ideal continuous controller as an `FOTF`.
- New example `examples/fotf_closed_loop.py`.

## 0.1.0 (2026-12-04)

- Grünwald-Letnikov weights, derivatives and integrals with short-memory option.
- Caputo derivative for arbitrary positive order with initial conditions.
- Oustaloup approximation of `s^alpha` for any real order.
- Discrete-time `FOPID` controller:
  - accumulated fractional integral `s^-λ = s^-1 · s^(1-λ)` (default) or direct GL;
  - derivative on error or on measurement, optional first-order filter;
  - conditional-integration anti-windup, optional integral clamp;
  - bumpless `reset(error, measurement, keep_integral)`;
  - continuous `tf()` model and C99 header export with the same options.
