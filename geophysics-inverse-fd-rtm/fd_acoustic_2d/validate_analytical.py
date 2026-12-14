"""Validate the 2D acoustic FD solver against the exact 2D wave-equation Green's function.

For  p_tt = c^2 * Laplacian(p) + delta(t) * delta(x,z)  in a homogeneous medium,
the exact time-domain Green's function is the classic 2D result

    G(r, t) = H(c*t - r) / (2*pi*c*sqrt((c*t)^2 - r^2))

(H = Heaviside step; note the non-causal-looking 1/sqrt singularity right at the
wavefront, and the long decaying "tail" behind it -- the signature difference
between 2D and 3D wave propagation). The response to an arbitrary source time
function s(t) is the convolution  p(r,t) = s(t) * G(r,t).

We inject the same s(t) as a point source in the FD grid, record pressure at a
fixed offset, and compare against this analytical convolution.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import matplotlib.pyplot as plt

from geophys.acoustic2d import Acoustic2D, ricker

OUTDIR = Path(__file__).resolve().parents[1] / "results" / "fd_acoustic_2d"
OUTDIR.mkdir(parents=True, exist_ok=True)


def green_2d(r, t, c):
    """Exact 2D acoustic Green's function (homogeneous medium), regularized at
    the integrable 1/sqrt singularity by clipping the argument away from 0."""
    arg = (c * t) ** 2 - r ** 2
    g = np.zeros_like(t)
    causal = arg > 0
    g[causal] = 1.0 / (2 * np.pi * c * np.sqrt(np.maximum(arg[causal], 1e-12)))
    return g


def analytical_response(offset, t, dt, c, src):
    g = green_2d(offset, t, c)
    # convolution in continuous time ~ discrete convolution * dt
    resp = np.convolve(src, g)[: len(t)] * dt
    return resp


def main():
    nx, nz = 401, 401
    dx = dz = 5.0
    c0 = 2000.0
    f0 = 20.0
    dt = 0.0005  # well inside CFL (limit ~2.5 ms... recompute below for safety)
    nt = 1200

    src_ix, src_iz = nx // 2, nz // 2
    offset_m = 400.0
    rec_ix = src_ix + int(round(offset_m / dx))
    rec_iz = src_iz

    t = np.arange(nt) * dt
    src = ricker(t, f0)

    solver = Acoustic2D(nx, nz, dx, dz, dt, nt, c0, n_abs=25)
    out = solver.run(src_ix, src_iz, src, rec_ix=rec_ix, rec_iz=rec_iz)
    fd_trace = out["seismograms"][:, 0]

    analytical = analytical_response(offset_m, t, dt, c0, src)

    # Normalize both by their peak absolute amplitude for shape comparison
    # (FD source injection and the delta-function Green's function differ by
    # a grid-cell-area scaling factor that is not the point of this check).
    fd_n = fd_trace / np.max(np.abs(fd_trace))
    an_n = analytical / np.max(np.abs(analytical))

    # time of first break: analytical t0 = offset/c
    t0_theory = offset_m / c0
    # cross-correlate to find the FD arrival-time shift relative to analytical
    xcorr = np.correlate(fd_n, an_n, mode="full")
    lag = (np.argmax(xcorr) - (len(an_n) - 1)) * dt
    print(f"Offset = {offset_m} m, theoretical first-break time = {t0_theory*1e3:.3f} ms")
    print(f"Cross-correlation lag (FD vs analytical) = {lag*1e3:.4f} ms "
          f"({lag/dt:.2f} samples)")

    rmse = np.sqrt(np.mean((fd_n - an_n) ** 2))
    print(f"Normalized RMSE between FD and analytical traces: {rmse:.4f}")

    fig, axes = plt.subplots(2, 1, figsize=(8, 7), sharex=True)
    axes[0].plot(t * 1e3, fd_n, label="FD solver")
    axes[0].plot(t * 1e3, an_n, "--", label="analytical Green's function")
    axes[0].axvline(t0_theory * 1e3, color="gray", linestyle=":", label="theoretical first break")
    axes[0].set_ylabel("normalized pressure")
    axes[0].legend()
    axes[0].set_title(f"FD vs analytical, offset = {offset_m:.0f} m, f0={f0} Hz")

    axes[1].plot(t * 1e3, fd_n - an_n)
    axes[1].set_xlabel("time (ms)")
    axes[1].set_ylabel("FD - analytical")
    fig.tight_layout()
    fig.savefig(OUTDIR / "validate_analytical.png", dpi=150)
    print(f"Saved plot to {OUTDIR / 'validate_analytical.png'}")


if __name__ == "__main__":
    main()
