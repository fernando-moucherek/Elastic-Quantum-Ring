#!/usr/bin/env python3
"""
E03 - Energy and confinement scaling laws.

Manuscript: Elastic quantum ring
Manuscript ID: axioms-4742896

Polynomial family:
    n = 0
    k = l = 0
    q = s

The confinement strength is varied simultaneously
with the defect parameter.
"""

from pathlib import Path

import csv
import numpy as np
import scipy
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.ticker import (
    FixedLocator,
    FixedFormatter,
    NullFormatter,
)
from scipy.stats import linregress


# ============================================================
# 1. CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parents[1]

FIG_DIR = ROOT / "results" / "figures"
TAB_DIR = ROOT / "results" / "tables"

FIG_DIR.mkdir(parents=True, exist_ok=True)
TAB_DIR.mkdir(parents=True, exist_ok=True)

DELTAS = [0.25, 4.0, 9.0]

COLORS = [
    "#0072B2",
    "#D55E00",
    "#009E73",
]

B_GRID = np.geomspace(0.5, 3.0, 300)

TOL = 1.0e-10

# Reference values for dimensional verification.
MASS = 1.0
L0 = 1.0


# ============================================================
# 2. ANALYTICAL FUNCTIONS
# ============================================================

def D_parameter(delta):

    return np.sqrt(1.0 + 4.0 * delta)


def s_parameter(delta):

    return (1.0 + D_parameter(delta)) / 2.0


def energy_dimensionless(b, delta):

    s = s_parameter(delta)
    D = D_parameter(delta)

    return (
        s / b**2
        * (D + 3.0 - 2.0 * np.sqrt(delta))
    )


def confinement_dimensionless(b, delta):

    s = s_parameter(delta)

    return s**2 / b**4


def dimensional_parameters(b, delta):

    beta = b * L0

    a1 = delta / (2.0 * MASS)

    a2 = (
        s_parameter(delta)**2
        / (2.0 * MASS * beta**4)
    )

    return beta, a1, a2


def energy_eq24(beta, a1, a2):

    D = np.sqrt(1.0 + 8.0 * MASS * a1)

    return (
        -2.0 * np.sqrt(a1 * a2)
        + (1.0 + D)
        / (4.0 * MASS * beta**2)
        + (2.0 + D)
        * np.sqrt(a2 / (2.0 * MASS))
    )


def energy_eq25(beta, a1):

    D = np.sqrt(1.0 + 8.0 * MASS * a1)

    return (
        (1.0 + D)
        / (4.0 * MASS * beta**2)
        * (
            3.0 + D
            - np.sqrt(8.0 * MASS * a1)
        )
    )


def energy_general_termination(a1, a2, n=0):

    D = np.sqrt(1.0 + 8.0 * MASS * a1)

    return (
        -2.0 * np.sqrt(a1 * a2)
        + np.sqrt(a2 / (2.0 * MASS))
        * (4.0 * n + D + 3.0)
    )


def relative_error(a, b):

    return np.max(
        np.abs(a - b)
        / np.maximum(np.abs(b), 1.0e-30)
    )


# ============================================================
# 3. AUDIT
# ============================================================

def audit():

    print("=" * 76)
    print("E03 - ENERGY AND CONFINEMENT SCALING")
    print("=" * 76)

    print("NumPy:     ", np.__version__)
    print("SciPy:     ", scipy.__version__)
    print("Matplotlib:", matplotlib.__version__)

    print()
    print("Polynomial degree: n = 0")
    print("Sector: k = l = 0")
    print("Termination condition: q = s")
    print("IMPORTANT: confinement a2 is not fixed.")

    rows = []
    all_checks = []
    scan_rows = []

    for delta in DELTAS:

        b = B_GRID

        s = s_parameter(delta)

        E = energy_dimensionless(b, delta)
        A = confinement_dimensionless(b, delta)

        beta, a1, a2 = dimensional_parameters(
            b, delta
        )

        q = np.sqrt(
            2.0 * MASS * a2
        ) * beta**2

        E24 = (
            2.0 * MASS * L0**2
            * energy_eq24(beta, a1, a2)
        )

        E25 = (
            2.0 * MASS * L0**2
            * energy_eq25(beta, a1)
        )

        Eterm = (
            2.0 * MASS * L0**2
            * energy_general_termination(a1, a2)
        )

        regression_E = linregress(
            np.log(b), np.log(E)
        )

        regression_A = linregress(
            np.log(b), np.log(A)
        )

        slope_E = regression_E.slope
        slope_A = regression_A.slope

        ratio_E = (
            energy_dimensionless(2.0, delta)
            / energy_dimensionless(1.0, delta)
        )

        ratio_A = (
            confinement_dimensionless(2.0, delta)
            / confinement_dimensionless(1.0, delta)
        )

        invariant_E = E * b**2
        invariant_A = A * b**4

        error_E24 = relative_error(E24, E)
        error_E25 = relative_error(E25, E)
        error_Eterm = relative_error(Eterm, E)

        local_checks = {

            "Positive energy":
                np.all(E > 0),

            "Positive confinement":
                np.all(A > 0),

            "Finite energy and confinement":
                np.all(np.isfinite(E))
                and np.all(np.isfinite(A)),

            "Energy decreases monotonically":
                np.all(np.diff(E) < 0),

            "Confinement decreases monotonically":
                np.all(np.diff(A) < 0),

            "Energy slope equals -2":
                abs(slope_E + 2.0) < TOL,

            "Confinement slope equals -4":
                abs(slope_A + 4.0) < TOL,

            "Energy regression linearity":
                abs(regression_E.rvalue**2 - 1.0)
                < TOL,

            "Confinement regression linearity":
                abs(regression_A.rvalue**2 - 1.0)
                < TOL,

            "Energy doubling ratio equals 1/4":
                abs(ratio_E - 0.25) < TOL,

            "Confinement doubling ratio equals 1/16":
                abs(ratio_A - 0.0625) < TOL,

            "Energy scaling invariant":
                relative_error(
                    invariant_E,
                    invariant_E[0]
                ) < TOL,

            "Confinement scaling invariant":
                relative_error(
                    invariant_A,
                    invariant_A[0]
                ) < TOL,

            "Termination condition q=s":
                np.max(np.abs(q - s)) < TOL,

            "Agreement with Eq. (24)":
                error_E24 < TOL,

            "Agreement with Eq. (25)":
                error_E25 < TOL,

            "Agreement with termination energy":
                error_Eterm < TOL,
        }

        all_checks.extend(local_checks.values())

        print()
        print("-" * 76)

        print(f"delta                   = {delta:.8f}")
        print(f"s                       = {s:.12f}")
        print(f"Energy slope            = {slope_E:.12f}")
        print(f"Confinement slope       = {slope_A:.12f}")
        print(f"Energy regression R2    = {regression_E.rvalue**2:.12f}")
        print(f"Confinement R2          = {regression_A.rvalue**2:.12f}")
        print(f"E(2b)/E(b), b=1         = {ratio_E:.12f}")
        print(f"A(2b)/A(b), b=1         = {ratio_A:.12f}")
        print(f"E(b=1)                  = {energy_dimensionless(1, delta):.12f}")
        print(f"A(b=1)                  = {confinement_dimensionless(1, delta):.12f}")
        print(f"Relative error Eq. (24) = {error_E24:.4e}")
        print(f"Relative error Eq. (25) = {error_E25:.4e}")
        print(f"Termination error       = {error_Eterm:.4e}")

        print()

        for name, passed in local_checks.items():

            status = "PASS" if passed else "FAIL"

            print(f"{name:45s}: {status}")

        rows.append({

            "delta": delta,
            "s": s,
            "energy_slope": slope_E,
            "confinement_slope": slope_A,
            "energy_r2": regression_E.rvalue**2,
            "confinement_r2": regression_A.rvalue**2,
            "energy_doubling_ratio": ratio_E,
            "confinement_doubling_ratio": ratio_A,
            "E_b1": energy_dimensionless(1, delta),
            "A_b1": confinement_dimensionless(1, delta),
            "error_eq24": error_E24,
            "error_eq25": error_E25,
            "error_termination": error_Eterm,
            "status": (
                "PASS"
                if all(local_checks.values())
                else "FAIL"
            ),
        })

        for bi, Ei, Ai in zip(b, E, A):

            scan_rows.append([
                delta, bi, Ei, Ai
            ])


    # ========================================================
    # 4. PARABOLIC LIMIT AND CROSS-CONFIGURATION CHECKS
    # ========================================================

    print()
    print("=" * 76)
    print("PARABOLIC LIMIT: delta = 0")
    print("=" * 76)

    b = B_GRID

    E_par = energy_dimensionless(b, 0.0)
    A_par = confinement_dimensionless(b, 0.0)

    # Eq. (26):
    # E = 2/(m beta^2)
    #
    # Ebar = 2*m*L0^2*E = 4/b^2
    # Abar = 1/b^4

    cross_checks = {

        "Parabolic limit s=1":
            abs(s_parameter(0.0) - 1.0) < TOL,

        "Parabolic energy Eq. (26)":
            relative_error(
                E_par, 4.0 / b**2
            ) < TOL,

        "Parabolic confinement":
            relative_error(
                A_par, 1.0 / b**4
            ) < TOL,

        "Energy increases with delta":
            np.all(np.diff([
                energy_dimensionless(1.0, d)
                for d in DELTAS
            ]) > 0),

        "Confinement increases with delta":
            np.all(np.diff([
                confinement_dimensionless(1.0, d)
                for d in DELTAS
            ]) > 0),
    }

    all_checks.extend(cross_checks.values())

    for name, passed in cross_checks.items():

        status = "PASS" if passed else "FAIL"

        print(f"{name:45s}: {status}")


    # ========================================================
    # 5. EXPORT TABLES
    # ========================================================

    csv_file = TAB_DIR / "E03_scaling_audit.csv"

    with csv_file.open("w", newline="") as f:

        writer = csv.DictWriter(
            f,
            fieldnames=list(rows[0].keys()),
        )

        writer.writeheader()
        writer.writerows(rows)

    scan_file = TAB_DIR / "E03_scaling_scan.csv"

    np.savetxt(
        scan_file,
        np.asarray(scan_rows),
        delimiter=",",
        header="delta,b,E_dimensionless,a2_dimensionless",
        comments="",
    )

    print()
    print("=" * 76)
    print("E03 SUMMARY")
    print("=" * 76)

    print(f"Configurations: {len(rows)}")
    print(f"Total checks:   {len(all_checks)}")
    print(f"Passed:         {sum(all_checks)}")
    print(f"Failed:         {len(all_checks)-sum(all_checks)}")

    print(f"CSV output:     {csv_file}")
    print(f"Scan output:    {scan_file}")

    status = (
        "PASS"
        if all(all_checks)
        else "FAIL"
    )

    print(f"STATUS: {status}")
    print("=" * 76)

    if not all(all_checks):

        raise RuntimeError("E03 audit failed.")

    return rows


# ============================================================
# 6. RECONSTRUCTION OF FIGURE 3
# ============================================================

def generate_figure():

    plt.rcParams.update({

        "font.size": 12,
        "axes.labelsize": 14,
        "axes.titlesize": 13,
        "legend.fontsize": 11,
        "xtick.labelsize": 11,
        "ytick.labelsize": 11,
        "mathtext.fontset": "stix",
        "font.family": "DejaVu Sans",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })

    fig, axes = plt.subplots(
        1, 2,
        figsize=(11.0, 5.3),
        constrained_layout=False,
    )

    b = B_GRID

    for delta, color in zip(
        DELTAS, COLORS
    ):

        E = energy_dimensionless(b, delta)

        A = confinement_dimensionless(
            b, delta
        )

        axes[0].loglog(
            b,
            E,
            color=color,
            linewidth=2.2,
            label=rf"$\delta={delta:g}$",
        )

        axes[1].loglog(
            b,
            A,
            color=color,
            linewidth=2.2,
            label=rf"$\delta={delta:g}$",
        )

    axes[0].set_ylabel(
        r"$\overline{E}=2mL_0^2E_{0,0,0}$"
    )

    axes[1].set_ylabel(
        r"$\overline{a}_2=2mL_0^4a_2^{0,0,0}$"
    )

    axes[0].text(
        0.05,
        0.06,
        r"(a) $\overline{E}\propto b^{-2}$",
        transform=axes[0].transAxes,
        fontsize=12,
    )

    axes[1].text(
        0.05,
        0.06,
        r"(b) $\overline{a}_2\propto b^{-4}$",
        transform=axes[1].transAxes,
        fontsize=12,
    )

    for ax in axes:

        ax.set_xlabel(
            r"$b=|\beta|/L_0$"
        )

        ax.set_xlim(0.5, 3.0)

        ax.xaxis.set_major_locator(
            FixedLocator([0.5, 1.0, 2.0, 3.0])
        )

        ax.xaxis.set_major_formatter(
            FixedFormatter(["0.5", "1", "2", "3"])
        )

        ax.xaxis.set_minor_formatter(
            NullFormatter()
        )

        ax.grid(
            True,
            which="both",
            alpha=0.16,
        )

    handles, labels = axes[0].get_legend_handles_labels()

    fig.subplots_adjust(
        left=0.10,
        right=0.98,
        bottom=0.15,
        top=0.77,
        wspace=0.32,
    )

    fig.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.91),
        ncol=3,
        frameon=False,
    )

    fig.suptitle(
        r"$n=0,\quad k=l=0$: polynomial family ($a_2$ varies)",
        fontsize=13,
        y=0.97,
    )

    print()
    print("FIGURE FILES:")

    for extension in ["pdf", "png"]:

        filename = FIG_DIR / (
            "fig03_energia_confinamento_beta."
            + extension
        )

        fig.savefig(
            filename,
            dpi=400,
            bbox_inches="tight",
        )

        print(filename)

    plt.close(fig)


# ============================================================
# 7. MAIN
# ============================================================

if __name__ == "__main__":

    audit()
    generate_figure()

