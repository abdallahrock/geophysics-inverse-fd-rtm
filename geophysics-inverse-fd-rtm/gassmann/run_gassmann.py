"""Gassmann fluid substitution in a stiff carbonate: when does the fluid-related
velocity change become small enough that pressure (effective-stress) effects can
mask or mimic it?

Gassmann's equation relates the saturated-rock bulk modulus to the dry-frame
modulus, mineral modulus, fluid modulus and porosity:

    K_sat = K_dry + (1 - K_dry/K_min)^2 / (phi/K_fl + (1-phi)/K_min - K_dry/K_min^2)

Shear modulus is fluid-independent: mu_sat = mu_dry.

Vp = sqrt((K_sat + 4/3 mu) / rho),   rho = (1-phi)*rho_min + phi*rho_fl

Pressure sensitivity is modeled empirically through K_dry(P) and mu_dry(P),
using a saturating exponential form common for the stress-dependence of the
dry-frame moduli in carbonates (strong at low effective pressure, where
microcracks/soft pores close, then flattening out) -- carbonates are
particularly prone to this because their pore systems (vugs, microcracks,
moldic porosity) are far more pressure-sensitive than clean sandstones.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import matplotlib.pyplot as plt

OUTDIR = Path(__file__).resolve().parents[1] / "results" / "gassmann"
OUTDIR.mkdir(parents=True, exist_ok=True)


def gassmann_Ksat(K_dry, K_min, K_fl, phi):
    num = (1.0 - K_dry / K_min) ** 2
    den = phi / K_fl + (1.0 - phi) / K_min - K_dry / K_min ** 2
    return K_dry + num / den


def vp_vs(K_sat, mu, rho):
    vp = np.sqrt((K_sat + 4.0 / 3.0 * mu) / rho)
    vs = np.sqrt(mu / rho)
    return vp, vs


def dry_frame_moduli_vs_pressure(P, K_dry0, mu_dry0, dK, dmu, P_scale):
    """Stiff-carbonate-style stress sensitivity: moduli rise from a lower value
    at low effective pressure toward an asymptote as microcracks/compliant pores
    close, saturating exponentially with a characteristic pressure P_scale."""
    K_dry = K_dry0 + dK * (1.0 - np.exp(-P / P_scale))
    mu_dry = mu_dry0 + dmu * (1.0 - np.exp(-P / P_scale))
    return K_dry, mu_dry


def main():
    # Stiff carbonate mineral/fluid properties (representative, GPa / g/cc)
    K_min, rho_min = 76.0, 2.71     # calcite
    phi = 0.12                       # low-moderate porosity, stiff carbonate

    K_brine, rho_brine = 2.8, 1.03
    K_oil, rho_oil = 1.0, 0.80
    K_gas, rho_gas = 0.04, 0.25

    # Dry-frame moduli at a reference high effective pressure (fully closed cracks)
    K_dry0, mu_dry0 = 28.0, 24.0     # low-pressure asymptotic base (GPa)
    dK, dmu = 14.0, 10.0             # additional stiffening available with pressure
    P_scale = 8.0                    # MPa, characteristic closing pressure (carbonate: cracks close fast)

    P = np.linspace(1, 60, 200)      # effective pressure, MPa
    K_dry, mu_dry = dry_frame_moduli_vs_pressure(P, K_dry0, mu_dry0, dK, dmu, P_scale)

    results = {}
    for name, (K_fl, rho_fl) in {
        "brine": (K_brine, rho_brine),
        "oil": (K_oil, rho_oil),
        "gas": (K_gas, rho_gas),
    }.items():
        K_sat = gassmann_Ksat(K_dry, K_min, K_fl, phi)
        rho = (1 - phi) * rho_min + phi * rho_fl
        vp, vs = vp_vs(K_sat, mu_dry, rho)
        results[name] = dict(vp=vp, vs=vs, K_sat=K_sat, rho=rho)

    # --- Fluid effect: brine -> gas Vp change at each pressure ---
    dvp_fluid = results["brine"]["vp"] - results["gas"]["vp"]
    dvp_fluid_pct = dvp_fluid / results["brine"]["vp"] * 100

    # --- Pressure effect: Vp change from P to P+dP at fixed (brine) saturation ---
    dP_probe = 10.0  # MPa, a plausible depletion/injection pressure swing
    idx_dP = np.argmin(np.abs(P - dP_probe))
    dvp_pressure = results["brine"]["vp"] - np.roll(results["brine"]["vp"], idx_dP)
    dvp_pressure[:idx_dP] = np.nan  # invalid wrap-around region
    dvp_pressure_pct = dvp_pressure / results["brine"]["vp"] * 100

    print(f"{'P (MPa)':>8} {'dVp fluid (brine-gas), %':>26} {'dVp pressure (dP={:.0f} MPa), %'.format(dP_probe):>30}")
    for i in range(0, len(P), 30):
        pv = dvp_pressure_pct[i] if not np.isnan(dvp_pressure_pct[i]) else float("nan")
        print(f"{P[i]:8.1f} {dvp_fluid_pct[i]:26.2f} {pv:30.2f}")

    ratio = np.abs(dvp_pressure_pct) / np.abs(dvp_fluid_pct)
    below_fluid = ratio < 1.0
    if below_fluid.any():
        p_cross = P[np.nanargmax(below_fluid)]
        print(f"\nAt low effective pressure (< ~{p_cross:.1f} MPa), a {dP_probe:.0f} MPa pressure "
              f"swing shifts Vp *more* than the full brine->gas substitution does: in that "
              f"crack-dominated regime a pressure-depletion or injection event can fully mask "
              f"-- or be mistaken for -- a fluid change in time-lapse (4D) seismic. Above "
              f"~{p_cross:.1f} MPa, once the compliant pores/microcracks are closed, the dry "
              f"frame stiffens and stress-sensitivity drops below the fluid signal.")

    fig, axes = plt.subplots(2, 2, figsize=(11, 8))

    for name, style in [("brine", "-"), ("oil", "--"), ("gas", ":")]:
        axes[0, 0].plot(P, results[name]["vp"], style, label=name)
    axes[0, 0].set_xlabel("effective pressure (MPa)")
    axes[0, 0].set_ylabel("Vp (km/s)")
    axes[0, 0].set_title("Vp vs. pressure, by saturant (Gassmann)")
    axes[0, 0].legend()

    axes[0, 1].plot(P, dvp_fluid_pct, label="fluid effect (brine -> gas)")
    axes[0, 1].plot(P, dvp_pressure_pct, label=f"pressure effect (dP={dP_probe:.0f} MPa, brine)")
    axes[0, 1].set_xlabel("effective pressure (MPa)")
    axes[0, 1].set_ylabel("Vp change (%)")
    axes[0, 1].set_title("Fluid-substitution vs. pressure-change Vp sensitivity")
    axes[0, 1].legend()
    axes[0, 1].axhline(0, color="gray", lw=0.5)

    axes[1, 0].plot(P, K_dry, label="K_dry")
    axes[1, 0].plot(P, mu_dry, label="mu_dry")
    axes[1, 0].set_xlabel("effective pressure (MPa)")
    axes[1, 0].set_ylabel("modulus (GPa)")
    axes[1, 0].set_title("Assumed dry-frame stress sensitivity (carbonate)")
    axes[1, 0].legend()

    axes[1, 1].plot(P, ratio)
    axes[1, 1].axhline(1.0, color="r", linestyle="--", label="pressure effect = fluid effect")
    axes[1, 1].set_xlabel("effective pressure (MPa)")
    axes[1, 1].set_ylabel(f"|dVp_pressure(dP={dP_probe:.0f} MPa)| / |dVp_fluid(brine-gas)|")
    axes[1, 1].set_title("When pressure change can mask/mimic fluid substitution")
    axes[1, 1].legend()

    fig.tight_layout()
    fig.savefig(OUTDIR / "gassmann_pressure_vs_fluid.png", dpi=150)
    print(f"\nSaved plot to {OUTDIR / 'gassmann_pressure_vs_fluid.png'}")


if __name__ == "__main__":
    main()
