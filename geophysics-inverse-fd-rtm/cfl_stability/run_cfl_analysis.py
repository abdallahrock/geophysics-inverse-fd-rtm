"""CFL stability for the 2nd-order-in-time, 2nd-order-in-space 2D acoustic FD scheme.

Derivation (von Neumann analysis)
----------------------------------
Scheme:  p^{n+1}_{j,k} = 2 p^n - p^{n-1} + c^2 dt^2 * Lap(p^n)

Plane-wave ansatz p^n_{j,k} = g^n exp(i(kx*j*dx + kz*k*dz)).  The central-difference
second derivative maps exp(i*k*x) to an eigenvalue -4/h^2 * sin^2(k*h/2), so

    Lap -> -[4/dx^2 * sin^2(kx*dx/2) + 4/dz^2 * sin^2(kz*dz/2)] * (plane wave)

Let S = c^2 dt^2 * [4/dx^2 sin^2(kx dx/2) + 4/dz^2 sin^2(kz dz/2)]  (S >= 0).
The update becomes the characteristic equation  g^2 - (2-S) g + 1 = 0.
Both roots satisfy |g| <= 1 (marginal stability) iff |2 - S| <= 2, i.e. 0 <= S <= 4.

S is maximised at the spatial Nyquist, kx*dx/2 = kz*dz/2 = pi/2, where
sin^2 = 1, giving S_max = 4 c^2 dt^2 (1/dx^2 + 1/dz^2).  Requiring S_max <= 4:

    c * dt * sqrt(1/dx^2 + 1/dz^2) <= 1        (CFL condition)

For dx = dz = h this reduces to the familiar  c*dt/h <= 1/sqrt(2) ~= 0.7071.

This script confirms that bound numerically by running the actual solver at
Courant numbers straddling the theoretical limit and checking whether the
peak amplitude stays bounded or blows up.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import matplotlib.pyplot as plt

from geophys.acoustic2d import Acoustic2D, ricker, courant_limit

OUTDIR = Path(__file__).resolve().parents[1] / "results" / "cfl"
OUTDIR.mkdir(parents=True, exist_ok=True)


def main():
    nx, nz = 101, 101
    dx = dz = 10.0
    c0 = 2000.0
    f0 = 15.0

    theoretical = courant_limit(dx, dz) / c0  # dt_max such that c*dt*sqrt(1/dx^2+1/dz^2)=1
    print(f"Theoretical CFL limit: dt_max = {theoretical*1e3:.4f} ms "
          f"(Courant number c*dt/h = {c0*theoretical/dx:.4f}, "
          f"expected 1/sqrt(2) = {1/np.sqrt(2):.4f})")

    courant_fracs = [0.5, 0.8, 0.95, 0.99, 1.0, 1.01, 1.05, 1.2]
    nt = 600
    results = []

    fig, ax = plt.subplots(figsize=(7, 5))
    for frac in courant_fracs:
        dt = frac * theoretical
        src = ricker(np.arange(nt) * dt, f0)
        solver = Acoustic2D(nx, nz, dx, dz, dt, nt, c0, n_abs=15)
        with np.errstate(over="ignore", invalid="ignore"):
            out = solver.run(nx // 2, nz // 2, src)
            peak = np.max(np.abs(out["final"]))
        amp_history = []
        # rerun tracking max |p| per step cheaply by reusing run() internals would need refactor;
        # instead re-run with snapshots every step on a coarse subset of steps for the plot.
        results.append((frac, dt, peak))
        stable = np.isfinite(peak) and peak < 1e3
        print(f"  Courant frac={frac:5.2f}  dt={dt*1e3:7.4f} ms  "
              f"final max|p|={peak:.3e}  -> {'stable' if stable else 'UNSTABLE'}")

    fracs = [r[0] for r in results]
    peaks = [min(r[2], 1e12) for r in results]  # clip for plotting
    ax.semilogy(fracs, peaks, "o-")
    ax.axvline(1.0, color="r", linestyle="--", label="theoretical CFL limit")
    ax.set_xlabel("Courant number / theoretical limit")
    ax.set_ylabel("max |pressure| after 600 steps (log scale)")
    ax.set_title("Numerical confirmation of the CFL stability limit")
    ax.legend()
    fig.tight_layout()
    fig.savefig(OUTDIR / "cfl_confirmation.png", dpi=150)
    print(f"\nSaved plot to {OUTDIR / 'cfl_confirmation.png'}")


if __name__ == "__main__":
    main()
