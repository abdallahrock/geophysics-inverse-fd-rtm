"""Quantify numerical (grid) dispersion of the 2nd-order-in-time/space acoustic FD scheme.

Theory
------
Substituting a monochromatic plane wave p = exp(i(kx - w t)) into the 1D
reduction of the discrete scheme gives the numerical dispersion relation

    sin(w*dt/2) / (dt/2)  =  c * sin(k*dx/2) / (dx/2)

so the numerical phase velocity is

    v_num(k)/c = (2/(k*dx*r)) * arcsin( r * sin(k*dx/2) ),     r = c*dt/dx  (Courant number)

As grid points per wavelength G = lambda/dx -> infinity, v_num/c -> 1; at coarse
sampling the scheme runs slow (v_num/c < 1).

Measurement method
-------------------
A naive "pick the envelope peak of the FD trace, divide offset by that time"
measurement is biased: the exact 2D point-source Green's function itself has a
singular onset and a long decaying tail (unlike the clean 3D impulse), which
skews the envelope peak away from the naive offset/c travel time even with
*zero* numerical dispersion. To isolate the purely numerical effect we instead:

  1. Run the FD solver with a given source wavelet s(t) at a known offset.
  2. Build the *exact* analytical trace by convolving the same s(t) with the
     exact 2D Green's function (see validate_analytical.py).
  3. Cross-correlate FD vs. analytical traces to get a lag. Both traces share
     the same continuum-geometry skew, so the residual lag isolates numerical
     dispersion only.
  4. Convert the lag to a velocity ratio using the analytical envelope-peak
     time as the reference travel time.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import matplotlib.pyplot as plt
from scipy.signal import hilbert

from geophys.acoustic2d import Acoustic2D, ricker
from fd_acoustic_2d.validate_analytical import green_2d, analytical_response

OUTDIR = Path(__file__).resolve().parents[1] / "results" / "fd_acoustic_2d"
OUTDIR.mkdir(parents=True, exist_ok=True)


def theoretical_v_ratio(G, r):
    """v_num/c as a function of grid points per wavelength G=lambda/dx and Courant r."""
    kh = 2 * np.pi / G  # k*dx
    x = r * np.sin(kh / 2)
    x = np.clip(x, -1, 1)
    return (2.0 / (kh * r)) * np.arcsin(x)


def measure_dispersion(f0, c0, dx, dz, dt, offset_m, n_abs=25):
    nx = nz = 2 * int(offset_m / dx) + 4 * n_abs
    src_ix = src_iz = nx // 2
    rec_ix, rec_iz = src_ix + int(round(offset_m / dx)), src_iz

    t0_travel = offset_m / c0
    nt = int(1.8 * t0_travel / dt)
    t = np.arange(nt) * dt
    src = ricker(t, f0)

    solver = Acoustic2D(nx, nz, dx, dz, dt, nt, c0, n_abs=n_abs)
    out = solver.run(src_ix, src_iz, src, rec_ix=rec_ix, rec_iz=rec_iz)
    fd_trace = out["seismograms"][:, 0]
    an_trace = analytical_response(offset_m, t, dt, c0, src)

    fd_n = fd_trace / np.max(np.abs(fd_trace))
    an_n = an_trace / np.max(np.abs(an_trace))

    # Bound the cross-correlation search window to roughly +-1/4 period: at
    # severe undersampling (G below ~8-9) an unbounded search is prone to
    # cycle skipping -- picking an adjacent-cycle alignment instead of the
    # true (small) travel-time shift, the same ambiguity that plagues
    # waveform-based travel-time picking (and full-waveform inversion) when
    # the starting model is far off.
    max_lag = 0.4 / f0
    max_lag_samples = max(1, int(round(max_lag / dt)))
    full = np.correlate(fd_n, an_n, mode="full")
    center = len(an_n) - 1
    window = full[center - max_lag_samples: center + max_lag_samples + 1]
    lag_samples = np.argmax(window) - max_lag_samples
    lag = lag_samples * dt  # positive => FD arrives later than analytical => slower

    t_ref = t[np.argmax(np.abs(hilbert(an_n)))]  # analytical envelope-peak time
    v_ratio = t_ref / (t_ref + lag)
    return v_ratio, lag


def main():
    c0 = 2000.0
    dx = dz = 10.0
    offset_m = 2000.0
    r = 0.5
    dt = r * dx / c0

    freqs = np.array([6, 9, 12, 15, 18, 21, 24, 27, 30])
    Gs = c0 / (freqs * dx)

    measured_ratios, lags = [], []
    for f0, G in zip(freqs, Gs):
        ratio, lag = measure_dispersion(f0, c0, dx, dz, dt, offset_m)
        measured_ratios.append(ratio)
        lags.append(lag)
        theory = theoretical_v_ratio(G, r)
        print(f"f0={f0:5.1f} Hz  G={G:6.2f}  lag={lag*1e3:+7.3f} ms  "
              f"measured v_num/c={ratio:.4f}  theory={theory:.4f}")

    G_curve = np.linspace(3, 45, 400)
    v_curve = theoretical_v_ratio(G_curve, r)

    fig, ax = plt.subplots(figsize=(7, 5))
    ax.plot(G_curve, v_curve, label=f"theory (1D dispersion relation), Courant r={r}")
    ax.plot(Gs, measured_ratios, "o", label="measured (FD vs. exact 2D Green's function)")
    ax.axhline(1.0, color="gray", linestyle=":", label="no dispersion")
    ax.axvline(10, color="orange", linestyle="--", alpha=0.6, label="rule-of-thumb G=10")
    ax.set_xlabel("grid points per wavelength  G = lambda / dx")
    ax.set_ylabel("v_numerical / v_true")
    ax.set_title("Grid dispersion of the 2nd-order acoustic FD scheme")
    ax.legend()
    fig.tight_layout()
    fig.savefig(OUTDIR / "dispersion_analysis.png", dpi=150)
    print(f"\nSaved plot to {OUTDIR / 'dispersion_analysis.png'}")


if __name__ == "__main__":
    main()
