import control
import numpy as np
import pytest
from scipy.special import gamma

from pyfopid import FOPID, FOTF, fopid_fotf

s = FOTF.s()


def mittag_leffler(alpha, z, terms=200):
    """One-parameter Mittag-Leffler function by its power series (moderate |z|)."""
    k = np.arange(terms)
    z = np.atleast_1d(np.asarray(z, dtype=float))
    return np.array([np.sum(zi**k / gamma(alpha * k + 1)) for zi in z])


# ------------------------------------------------------------ construction

def test_construction_and_s_algebra_agree():
    G = FOTF([1.0], [0.0], [0.8, 0.5, 1.0], [2.2, 0.9, 0.0])
    H = 1 / (0.8 * s**2.2 + 0.5 * s**0.9 + 1)
    w = np.logspace(-2, 2, 50)
    np.testing.assert_allclose(G.freqresp(w), H.freqresp(w), rtol=1e-12)


def test_like_terms_are_merged():
    G = FOTF([1.0, 2.0], [0.5, 0.5], [1.0], [0.0])
    coeffs, orders = G.num
    np.testing.assert_allclose(coeffs, [3.0])
    np.testing.assert_allclose(orders, [0.5])


def test_validation():
    with pytest.raises(ValueError):
        FOTF([1.0, 2.0], [0.0])
    with pytest.raises(ValueError):
        (s + 1) ** 0.5
    with pytest.raises(ZeroDivisionError):
        s / FOTF.gain(0.0)


# --------------------------------------------------------------- frequency

def test_freqresp_matches_closed_form():
    G = 2.0 / (s**0.6 + 3.0)
    w = np.logspace(-3, 3, 100)
    np.testing.assert_allclose(G.freqresp(w), 2.0 / ((1j * w) ** 0.6 + 3.0), rtol=1e-12)


def test_bode_phase_of_fractional_integrator():
    mag, ph = (1 / s**0.5).bode([0.01, 1.0, 100.0])
    np.testing.assert_allclose(mag, [20.0, 0.0, -20.0], atol=1e-10)
    np.testing.assert_allclose(ph, -45.0, atol=1e-10)


def test_algebra_series_parallel_feedback():
    G = 1 / (s**1.3 + 0.5 * s**0.4 + 1)
    C = fopid_fotf(1.5, 0.7, 0.2, 0.8, 0.6)
    w = np.logspace(-2, 2, 40)
    g, c = G.freqresp(w), C.freqresp(w)
    np.testing.assert_allclose((C * G).freqresp(w), c * g, rtol=1e-10)
    np.testing.assert_allclose((C + G).freqresp(w), c + g, rtol=1e-10)
    np.testing.assert_allclose((C - G).freqresp(w), c - g, rtol=1e-10)
    np.testing.assert_allclose((C * G).feedback().freqresp(w), c * g / (1 + c * g), rtol=1e-10)
    np.testing.assert_allclose(G.feedback(C).freqresp(w), g / (1 + g * c), rtol=1e-10)
    np.testing.assert_allclose(G.feedback(1, sign=+1).freqresp(w), g / (1 - g), rtol=1e-10)


# -------------------------------------------------------------------- time

def test_step_integer_first_order():
    t = np.arange(0, 5 + 1e-12, 1e-3)
    y = (1 / (s + 1)).step(t)
    assert np.max(np.abs(y - (1 - np.exp(-t)))) < 1e-3   # first-order scheme


@pytest.mark.parametrize("alpha", [0.5, 0.8, 1.2])
def test_step_matches_mittag_leffler(alpha):
    # y(t) = 1 - E_alpha(-t^alpha) for G = 1 / (s^alpha + 1)
    h = 1e-3
    t = np.arange(0, 3 + h / 2, h)
    y = (1 / (s**alpha + 1)).step(t)
    ref = 1 - mittag_leffler(alpha, -t[-1] ** alpha)
    assert abs(y[-1] - ref[0]) < 5e-3


def test_step_converges_first_order():
    G = 1 / (s**0.7 + 1)
    ref = 1 - mittag_leffler(0.7, -(2.0**0.7))[0]
    errs = []
    for h in (4e-3, 2e-3, 1e-3):
        t = np.arange(0, 2 + h / 2, h)
        errs.append(abs(G.step(t)[-1] - ref))
    orders = np.log2(np.array(errs[:-1]) / np.array(errs[1:]))
    assert np.all(orders > 0.8)


def test_controller_fotf_reproduces_discrete_fopid_exactly():
    # GL operators compose exactly, so the FOTF simulation of the ideal
    # controller equals the discrete FOPID with full memory (direct GL integral).
    dt = 1e-3
    t = np.arange(0, 3 + dt / 2, dt)
    e = np.sin(2 * t) + (t >= 1)
    kw = dict(kp=1.2, ki=0.8, kd=0.3, lam=0.7, mu=0.6)
    c = FOPID(**kw, dt=dt, memory=t.size, integral="gl")
    u_disc = np.array([c.step(x) for x in e])
    u_fotf = c.to_fotf().lsim(e, t)
    np.testing.assert_allclose(u_fotf, u_disc, rtol=1e-9, atol=1e-9)


PLANT = 1 / (0.8 * s**2.2 + 0.5 * s**0.9 + 1)


def test_closed_loop_step_reaches_setpoint():
    T = (fopid_fotf(kp=0.5, ki=0.3, kd=0.8, lam=0.9, mu=0.5) * PLANT).feedback()
    assert T.is_stable()
    t = np.arange(0, 80 + 1e-12, 1e-2)
    y = T.step(t)
    assert abs(y[-1] - 1.0) < 0.02


def test_matignon_verdict_agrees_with_simulation_for_unstable_loop():
    # Marginally unstable gains: Matignon predicts instability and the
    # simulated oscillation grows (amplitude about x3 every 100 s).
    T = (fopid_fotf(kp=0.8, ki=0.6, kd=0.3, lam=0.9, mu=0.5) * PLANT).feedback()
    assert not T.is_stable()
    t = np.arange(0, 300, 1e-2)
    y = T.step(t) - 1.0
    amp = [np.ptp(y[(t >= a) & (t < a + 50)]) for a in (50, 150, 250)]
    assert amp[0] < amp[1] < amp[2]


def test_lsim_input_validation():
    G = 1 / (s + 1)
    with pytest.raises(ValueError):
        G.lsim([1, 2, 3], [0, 1])
    with pytest.raises(ValueError):
        G.lsim([1, 1, 1], [0, 1, 3])


def test_impulse_of_first_order():
    t = np.arange(0, 5 + 1e-12, 1e-3)
    y = (1 / (s + 1)).impulse(t)
    assert np.max(np.abs(y[100:] - np.exp(-t[100:]))) < 5e-3


# --------------------------------------------------------------- stability

@pytest.mark.parametrize(
    "G, stable",
    [
        (1 / (s**0.5 + 1), True),
        (1 / (s**0.5 - 1), False),
        (1 / (s**1.6 + 1), True),
        (1 / (s**2.2 + 1), False),
        (1 / (0.8 * s**2.2 + 0.5 * s**0.9 + 1), True),
        (1 / (s**2 + 2 * s + 1), True),
        (1 / (s**2 - 1), False),
    ],
)
def test_matignon_stability(G, stable):
    assert G.is_stable() is stable


def test_commensurate_order():
    assert (1 / (0.8 * s**2.2 + 0.5 * s**0.9 + 1)).commensurate_order() == pytest.approx(0.1)
    assert (1 / (s**1.5 + s**0.5 + 1)).commensurate_order() == pytest.approx(0.5)


# ----------------------------------------------------------- approximation

def test_oustaloup_approximation_of_fotf():
    G = 1 / (s**1.3 + 0.5 * s**0.4 + 1)
    tf = G.oustaloup(1e-4, 1e4, 6)
    assert isinstance(tf, control.TransferFunction)
    w = np.logspace(-2, 2, 50)
    h = np.squeeze(tf(1j * w))
    np.testing.assert_allclose(np.abs(h), np.abs(G.freqresp(w)), rtol=0.02)


def test_repr():
    assert "s^0.5" in repr(1 / (s**0.5 + 1))
