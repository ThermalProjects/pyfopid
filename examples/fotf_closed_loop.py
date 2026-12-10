"""FOPID control of a fractional-order plant, analysed with pyfopid.FOTF.

Plant: G(s) = 1 / (0.8 s^2.2 + 0.5 s^0.9 + 1)
Run:   python examples/fotf_closed_loop.py
"""

import numpy as np

import pyfopid as pf

s = pf.FOTF.s()
G = 1 / (0.8 * s**2.2 + 0.5 * s**0.9 + 1)

cases = {
    "stable gains": pf.fopid_fotf(kp=0.5, ki=0.3, kd=0.8, lam=0.9, mu=0.5),
    "unstable gains": pf.fopid_fotf(kp=0.8, ki=0.6, kd=0.3, lam=0.9, mu=0.5),
}

t = np.arange(0, 80, 1e-2)
w = np.logspace(-2, 2, 400)
for name, C in cases.items():
    T = (C * G).feedback()
    roots, q = T.poles_lambda()
    margin = np.min(np.abs(np.angle(roots))) - q * np.pi / 2
    y = T.step(t)
    mag, _ = T.bode(w)
    print(f"{name:15s} stable={T.is_stable()!s:5s} Matignon margin={margin:+.4f} rad "
          f"y(80 s)={y[-1]:.3f} peak |T(jw)|={mag.max():.1f} dB")

try:
    import matplotlib.pyplot as plt

    for name, C in cases.items():
        plt.plot(t, (C * G).feedback().step(t), label=name)
    plt.axhline(1.0, color="k", lw=0.5)
    plt.xlabel("Time (s)")
    plt.ylabel("Output")
    plt.legend()
    plt.tight_layout()
    plt.show()
except ImportError:
    pass
