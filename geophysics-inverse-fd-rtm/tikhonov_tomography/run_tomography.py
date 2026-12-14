"""Synthetic straight-ray travel-time tomography with Tikhonov-regularized least squares.

Forward problem:  t_i = sum_j  L_ij * s_j        (L: ray-length-in-cell matrix, s: slowness)
This is a classic discrete linear inverse problem (ill-posed/ill-conditioned for sparse,
poorly crossing ray coverage), solved here by zeroth-order (damped) Tikhonov
regularization:

    minimize  ||L s - t_obs||^2 + lambda^2 ||s - s0||^2

The regularization parameter lambda is chosen via Morozov's discrepancy
principle (the largest lambda whose data misfit is still consistent with the
known noise level); the L-curve is also plotted but a curvature-based "corner"
pick turned out to be numerically unreliable here (see note below).
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import matplotlib.pyplot as plt

OUTDIR = Path(__file__).resolve().parents[1] / "results" / "tomography"
OUTDIR.mkdir(parents=True, exist_ok=True)

rng = np.random.default_rng(42)


def true_slowness_model(n):
    """Background slowness with a circular fast anomaly (lower slowness) and a
    square slow anomaly (higher slowness) -- a standard synthetic tomography target."""
    s0 = 1.0 / 2000.0  # background velocity 2000 m/s -> slowness
    s = np.full((n, n), s0)
    yy, xx = np.mgrid[0:n, 0:n]
    cy, cx, r = n * 0.3, n * 0.65, n * 0.14
    circle = (xx - cx) ** 2 + (yy - cy) ** 2 <= r ** 2
    s[circle] = 1.0 / 3200.0  # faster anomaly
    y0, y1, x0, x1 = int(n * 0.55), int(n * 0.8), int(n * 0.2), int(n * 0.45)
    s[y0:y1, x0:x1] = 1.0 / 1400.0  # slower anomaly
    return s, s0


def build_ray_matrix(n, n_sources, n_receivers):
    """Straight rays between sources on the left/bottom edges and receivers on
    the right/top edges (crosswell + surface style coverage), ray length per
    cell via a simple fine-step line integral (Siddon-lite sampling)."""
    # sources on left edge, receivers on right edge (crosswell geometry)
    src_y = np.linspace(0.05, 0.95, n_sources) * n
    rec_y = np.linspace(0.05, 0.95, n_receivers) * n
    src_pts = [(0.0, y) for y in src_y]
    rec_pts = [(float(n), y) for y in rec_y]

    rows = []
    for (sx, sy) in src_pts:
        for (rx, ry) in rec_pts:
            length = np.hypot(rx - sx, ry - sy)
            n_samples = int(4 * length)
            ts = np.linspace(0, 1, n_samples)
            xs = sx + (rx - sx) * ts
            ys = sy + (ry - sy) * ts
            ds = length / n_samples
            row = np.zeros(n * n)
            ix = np.clip(xs.astype(int), 0, n - 1)
            iy = np.clip(ys.astype(int), 0, n - 1)
            idx = iy * n + ix
            np.add.at(row, idx, ds)
            rows.append(row)
    return np.array(rows)


def main():
    n = 24
    s_true, s0 = true_slowness_model(n)
    s_true_vec = s_true.ravel()

    L = build_ray_matrix(n, n_sources=20, n_receivers=20)
    print(f"Ray matrix shape: {L.shape} (rays x cells), rank={np.linalg.matrix_rank(L)}/{L.shape[1]}")

    t_clean = L @ s_true_vec
    noise_std = 0.01 * np.std(t_clean)
    t_obs = t_clean + rng.normal(0, noise_std, size=t_clean.shape)
    expected_residual = np.sqrt(len(t_obs)) * noise_std  # Morozov discrepancy target

    s0_vec = np.full(n * n, s0)

    # --- L-curve for damped (zeroth-order) Tikhonov ---
    lambdas = np.logspace(-3, 1, 25)
    residual_norms, model_norms, models = [], [], []
    for lam in lambdas:
        A = np.vstack([L, lam * np.eye(n * n)])
        b = np.concatenate([t_obs - L @ s0_vec, np.zeros(n * n)])
        ds, *_ = np.linalg.lstsq(A, b, rcond=None)
        s_est = s0_vec + ds
        residual_norms.append(np.linalg.norm(L @ s_est - t_obs))
        model_norms.append(np.linalg.norm(ds))
        models.append(s_est)

    # Pick lambda via Morozov's discrepancy principle: the largest lambda (most
    # regularization) whose data misfit is still consistent with the known
    # noise level, ||L s - t_obs|| ~= sqrt(n_data) * noise_std. A curvature-based
    # L-curve "corner" was tried first but proved numerically unreliable here --
    # the flat, noise-floor-dominated part of the curve (small lambda) has tiny
    # genuine curvature but large *numerical-noise* curvature, which swamped the
    # true knee. The L-curve itself is still plotted below for inspection.
    residual_norms = np.array(residual_norms)
    best_idx = int(np.argmin(np.abs(residual_norms - expected_residual)))
    lam_best = lambdas[best_idx]
    s_best = models[best_idx]
    print(f"Expected residual norm (discrepancy principle): {expected_residual:.3e}")
    print(f"Chosen lambda = {lam_best:.3e} (index {best_idx}), "
          f"actual residual = {residual_norms[best_idx]:.3e}")

    rel_err = np.linalg.norm(s_best - s_true_vec) / np.linalg.norm(s_true_vec)
    print(f"Relative model error at discrepancy-principle lambda: {rel_err*100:.2f}%")

    # sanity check under- and over-regularized extremes
    rel_err_under = np.linalg.norm(models[2] - s_true_vec) / np.linalg.norm(s_true_vec)
    rel_err_over = np.linalg.norm(models[-2] - s_true_vec) / np.linalg.norm(s_true_vec)
    print(f"Relative model error, under-regularized (small lambda): {rel_err_under*100:.2f}%")
    print(f"Relative model error, over-regularized (large lambda):  {rel_err_over*100:.2f}%")

    fig, axes = plt.subplots(2, 3, figsize=(13, 8))
    v_true_img = 1.0 / s_true
    axes[0, 0].imshow(v_true_img, cmap="viridis")
    axes[0, 0].set_title("True velocity model (m/s)")

    axes[0, 1].imshow(1.0 / models[2].reshape(n, n), cmap="viridis",
                       vmin=v_true_img.min(), vmax=v_true_img.max())
    axes[0, 1].set_title(f"Under-regularized\n(lambda={lambdas[2]:.1e})")

    axes[0, 2].imshow(1.0 / s_best.reshape(n, n), cmap="viridis",
                       vmin=v_true_img.min(), vmax=v_true_img.max())
    axes[0, 2].set_title(f"Discrepancy-principle\nchoice\n(lambda={lam_best:.1e})")

    axes[1, 0].imshow(1.0 / models[-2].reshape(n, n), cmap="viridis",
                       vmin=v_true_img.min(), vmax=v_true_img.max())
    axes[1, 0].set_title(f"Over-regularized\n(lambda={lambdas[-2]:.1e})")

    axes[1, 1].loglog(residual_norms, model_norms, "o-", markersize=3)
    axes[1, 1].loglog([residual_norms[best_idx]], [model_norms[best_idx]], "r*", markersize=15)
    axes[1, 1].set_xlabel("||L s - t||  (residual norm)")
    axes[1, 1].set_ylabel("||s - s0||  (model norm)")
    axes[1, 1].set_title("L-curve")

    rel_errs = [np.linalg.norm(m - s_true_vec) / np.linalg.norm(s_true_vec) for m in models]
    axes[1, 2].semilogx(lambdas, rel_errs, "o-")
    axes[1, 2].axvline(lam_best, color="r", linestyle="--", label="discrepancy-principle choice")
    axes[1, 2].set_xlabel("lambda")
    axes[1, 2].set_ylabel("relative model error")
    axes[1, 2].set_title("True error vs. regularization\n(not available in real data)")
    axes[1, 2].legend()

    for ax in axes.ravel():
        if ax not in (axes[1, 1], axes[1, 2]):
            ax.set_xticks([]); ax.set_yticks([])

    fig.tight_layout()
    fig.savefig(OUTDIR / "tikhonov_tomography.png", dpi=150)
    print(f"\nSaved plot to {OUTDIR / 'tikhonov_tomography.png'}")


if __name__ == "__main__":
    main()
