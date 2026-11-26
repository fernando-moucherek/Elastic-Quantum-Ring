#!/usr/bin/env python3
"""
E01 - Tan-Inkson potential in DVIS geometry.

Manuscript: Elastic quantum ring
Manuscript ID: axioms-4742896

Reconstructed from the analytical expressions
reported in the original manuscript.
"""

from pathlib import Path

import csv
import numpy as np
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import scipy

from scipy.optimize import minimize_scalar


# ============================================================
# 1. CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parents[1]

FIG_DIR = ROOT / "results" / "figures"
TAB_DIR = ROOT / "results" / "tables"

FIG_DIR.mkdir(parents=True, exist_ok=True)
TAB_DIR.mkdir(parents=True, exist_ok=True)

Q = 1.0

DELTA_VALUES = [0.25, 4.0, 9.0]

COLORS = [
    "#0072B2",
    "#D55E00",
    "#009E73",
]

TOL = 1.0e-7


# ============================================================
# 2. ANALYTICAL FUNCTIONS
# ============================================================

def potential(x, delta, q):
    return (
        delta / x**2
        + q**2 * x**2
        - 2.0 * q * np.sqrt(delta)
    )


def potential_squared(x, delta, q):
    return (
        np.sqrt(delta) / x - q * x
    )**2


def derivative(x, delta, q):
    return (
        -2.0 * delta / x**3
        + 2.0 * q**2 * x
    )


def second_derivative(x, delta, q):
    return (
        6.0 * delta / x**4
        + 2.0 * q**2
    )


def analytical_minimum(delta, q):
    return (delta / q**2)**0.25


# ============================================================
# 3. AUDIT
# ============================================================

def audit():

    print("=" * 76)
    print("E01 - TAN-INKSON POTENTIAL")
    print("=" * 76)

    print("NumPy:     ", np.__version__)
    print("SciPy:     ", scipy.__version__)
    print("Matplotlib:", matplotlib.__version__)

    print(f"Fixed confinement parameter q = {Q}")
    print("Physical domain: x > 1")
    print()

    rows = []
    checks = []

    x_physical = np.linspace(1.000001, 10.0, 20000)

    for delta in DELTA_VALUES:

        x0 = analytical_minimum(delta, Q)

        numerical = minimize_scalar(
            potential_squared,
            args=(delta, Q),
            bounds=(0.01, 10.0),
            method="bounded",
            options={"xatol": 1.0e-13},
        )

        x_num = numerical.x

        error_x = abs(x0 - x_num)

        U_min = potential(x0, delta, Q)

        dU_min = derivative(x0, delta, Q)

        d2U_min = second_derivative(
            x0, delta, Q
        )

        accessible = x0 > 1.0

        U_boundary = potential(1.0, delta, Q)

        positive = np.all(
            potential(x_physical, delta, Q)
            >= -TOL
        )

        square_error = np.max(
            np.abs(
                potential(x_physical, delta, Q)
                - potential_squared(
                    x_physical, delta, Q
                )
            )
        )

        monotonic = np.all(
            derivative(x_physical, delta, Q) > 0
        )

        local_checks = {
            "Optimizer success": numerical.success,
            "Minimum position": error_x < TOL,
            "Zero potential minimum": abs(U_min) < TOL,
            "Stationary condition": abs(dU_min) < TOL,
            "Positive curvature": d2U_min > 0,
            "Analytical curvature": abs(
                d2U_min - 8.0 * Q**2
            ) < TOL,
            "Potential positivity": positive,
            "Squared-form equivalence": square_error < TOL,
            "Accessibility criterion": (
                accessible == (delta > Q**2)
            ),
            "Monotonicity criterion": (
                monotonic == (delta <= Q**2)
            ),
        }

        checks.extend(local_checks.values())

        print("-" * 76)
        print(f"delta = {delta:.4f}")
        print(f"x0 analytical       = {x0:.12f}")
        print(f"x0 numerical        = {x_num:.12f}")
        print(f"Absolute error      = {error_x:.4e}")
        print(f"U(x0)               = {U_min:.4e}")
        print(f"U'(x0)              = {dU_min:.4e}")
        print(f"U''(x0)             = {d2U_min:.8f}")
        print(f"U(1)                = {U_boundary:.8f}")
        print(f"Accessible minimum  = {accessible}")
        print(f"Monotonic exterior  = {monotonic}")
        print(f"Squared-form error  = {square_error:.4e}")

        print()

        for name, passed in local_checks.items():

            status = "PASS" if passed else "FAIL"

            print(f"{name:30s}: {status}")

        rows.append({
            "delta": delta,
            "q": Q,
            "x0_analytical": x0,
            "x0_numerical": x_num,
            "absolute_error": error_x,
            "U_min": U_min,
            "U_prime_min": dU_min,
            "U_second_min": d2U_min,
            "U_boundary": U_boundary,
            "accessible_minimum": accessible,
            "monotonic_exterior": monotonic,
            "square_form_error": square_error,
            "status": (
                "PASS"
                if all(local_checks.values())
                else "FAIL"
            ),
        })

    csv_file = TAB_DIR / "E01_potential_audit.csv"

    with csv_file.open("w", newline="") as f:

        writer = csv.DictWriter(
            f,
            fieldnames=list(rows[0].keys()),
        )

        writer.writeheader()
        writer.writerows(rows)

    print()
    print("=" * 76)
    print("E01 SUMMARY")
    print("=" * 76)
    print(f"Configurations: {len(rows)}")
    print(f"Total checks:   {len(checks)}")
    print(f"Passed:         {sum(checks)}")
    print(f"Failed:         {len(checks) - sum(checks)}")
    print(f"CSV output:     {csv_file}")

    status = "PASS" if all(checks) else "FAIL"

    print(f"STATUS: {status}")
    print("=" * 76)

    if not all(checks):
        raise RuntimeError("E01 audit failed.")


# ============================================================
# 4. FIGURE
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

    fig, ax = plt.subplots(
        figsize=(8.0, 5.0),
        constrained_layout=False,
    )

    x = np.linspace(1.0, 3.0, 3000)

    ax.axvspan(
        0.65,
        1.0,
        color="gray",
        alpha=0.12,
        zorder=0,
    )

    ax.axvspan(
        0.65,
        1.0,
        facecolor="none",
        edgecolor="0.7",
        hatch="////",
        linewidth=0,
        zorder=0,
    )

    ax.axvline(
        1.0,
        color="0.35",
        linestyle="--",
        linewidth=1.2,
    )

    for delta, color in zip(
        DELTA_VALUES, COLORS
    ):

        U = potential(x, delta, Q)

        ax.plot(
            x,
            U,
            color=color,
            linewidth=2.2,
            label=rf"$\delta={delta:g}$",
        )

        x0 = analytical_minimum(delta, Q)

        if x0 > 1.0:

            ax.scatter(
                x0,
                potential(x0, delta, Q),
                color=color,
                s=40,
                zorder=5,
            )

    ax.text(
        0.82,
        4.3,
        "Excluded region",
        rotation=90,
        ha="center",
        va="center",
        color="0.35",
        fontsize=11,
    )

    ax.set_xlim(0.65, 3.0)
    ax.set_ylim(-0.25, 9.0)

    ax.set_xlabel(r"$x=\rho/|\beta|$")

    ax.set_ylabel(
        r"$U(x)=2m\beta^2V(\rho)$"
    )

    ax.set_title(r"$q=1$")

    ax.grid(
        alpha=0.18,
        linewidth=0.6,
    )

    fig.subplots_adjust(
        left=0.13,
        right=0.98,
        bottom=0.14,
        top=0.80,
    )

    ax.legend(
        loc="lower center",
        bbox_to_anchor=(0.5, 1.075),
        ncol=3,
        frameon=False,
    )

    pdf_file = (
        FIG_DIR / "fig01_potencial_tan_inkson.pdf"
    )

    png_file = (
        FIG_DIR / "fig01_potencial_tan_inkson.png"
    )

    fig.savefig(
        pdf_file,
        bbox_inches="tight",
    )

    fig.savefig(
        png_file,
        dpi=400,
        bbox_inches="tight",
    )

    plt.close(fig)

    print()
    print("FIGURE FILES:")
    print(pdf_file)
    print(png_file)


# ============================================================
# 5. MAIN
# ============================================================

if __name__ == "__main__":

    audit()
    generate_figure()

