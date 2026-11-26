#!/usr/bin/env python3
"""
E02 - Normalized radial probability density
in the DVIS geometry.

Manuscript: Elastic quantum ring
Manuscript ID: axioms-4742896

Reconstructed from the analytical expressions
in the submitted manuscript.

Additional results:
    - Exact probability maximum
    - Numerical normalization
    - Radial expectation values
    - Standard deviation
    - Near-core localization probability
"""

from pathlib import Path

import csv
import numpy as np
import scipy
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt

from scipy.integrate import quad
from scipy.optimize import minimize_scalar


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

EPSABS = 1.0e-11
EPSREL = 1.0e-11

TOL_NORM = 1.0e-9
TOL_PEAK = 1.0e-7


# ============================================================
# 2. ANALYTICAL FUNCTIONS
# ============================================================

def s_parameter(delta):

    return (
        1.0 + np.sqrt(1.0 + 4.0 * delta)
    ) / 2.0


def radial_amplitude(x, s):

    x = np.asarray(x)

    return np.exp(
        s * np.log(x)
        - 0.5 * s * (x**2 - 1.0)
    )


def unnormalized_density(x, s):

    x = np.asarray(x)

    weight = np.sqrt(
        np.maximum(x**2 - 1.0, 0.0)
    )

    return weight * radial_amplitude(x, s)**2


def normalization(s):

    value, error = quad(
        lambda x: unnormalized_density(x, s),
        1.0,
        np.inf,
        epsabs=EPSABS,
        epsrel=EPSREL,
        limit=300,
    )

    return value, error


def probability_density(x, s, norm):

    return unnormalized_density(x, s) / norm


def exact_peak(s):

    return np.sqrt(
        (
            4.0 * s
            + 1.0
            + np.sqrt(8.0 * s + 1.0)
        ) / (4.0 * s)
    )


def log_density_derivative(x, s):

    return (
        x / (x**2 - 1.0)
        + 2.0 * s / x
        - 2.0 * s * x
    )


def log_density_second_derivative(x, s):

    return (
        -(x**2 + 1.0) / (x**2 - 1.0)**2
        - 2.0 * s / x**2
        - 2.0 * s
    )


def radial_moment(order, s, norm):

    value, error = quad(
        lambda x: (
            x**order
            * probability_density(x, s, norm)
        ),
        1.0,
        np.inf,
        epsabs=EPSABS,
        epsrel=EPSREL,
        limit=300,
    )

    return value, error


# ============================================================
# 3. PHYSICAL AND NUMERICAL AUDIT
# ============================================================

def audit():

    print("=" * 76)
    print("E02 - RADIAL PROBABILITY DENSITY")
    print("=" * 76)

    print("NumPy:     ", np.__version__)
    print("SciPy:     ", scipy.__version__)
    print("Matplotlib:", matplotlib.__version__)

    print("Physical domain: x > 1")
    print("Polynomial degree: n = 0")
    print("Angular and longitudinal sector: k = l = 0")
    print("Termination condition: q = s")

    rows = []
    all_checks = []

    for delta in DELTAS:

        s = s_parameter(delta)
        q = s

        norm, quad_error = normalization(s)

        integral, integral_error = radial_moment(
            0, s, norm
        )

        mean_x, mean_error = radial_moment(
            1, s, norm
        )

        mean_x2, mean2_error = radial_moment(
            2, s, norm
        )

        variance = mean_x2 - mean_x**2
        sigma_x = np.sqrt(max(variance, 0.0))

        rms_x = np.sqrt(mean_x2)

        x_peak = exact_peak(s)

        numerical_peak = minimize_scalar(
            lambda x: -probability_density(
                x, s, norm
            ),
            bounds=(1.000000001, 5.0),
            method="bounded",
            options={"xatol": 1.0e-13},
        )

        x_peak_num = numerical_peak.x

        peak_error = abs(x_peak - x_peak_num)

        P_max = probability_density(
            x_peak, s, norm
        )

        P_boundary = probability_density(
            1.0, s, norm
        )

        P_tail = probability_density(
            10.0, s, norm
        )

        near_core, core_error = quad(
            lambda x: probability_density(
                x, s, norm
            ),
            1.0,
            1.5,
            epsabs=EPSABS,
            epsrel=EPSREL,
            limit=300,
        )

        tail_mass, tail_error = quad(
            lambda x: probability_density(
                x, s, norm
            ),
            10.0,
            np.inf,
            epsabs=EPSABS,
            epsrel=EPSREL,
            limit=300,
        )

        x0_tip = (delta / q**2)**0.25

        grid = np.linspace(
            1.0, 10.0, 20000
        )

        density_grid = probability_density(
            grid, s, norm
        )

        local_checks = {

            "Positive normalization":
                norm > 0,

            "Quadrature accuracy":
                quad_error < 1.0e-9,

            "Unit probability":
                abs(integral - 1.0) < TOL_NORM,

            "Nonnegative density":
                np.all(density_grid >= 0),

            "Finite density":
                np.all(np.isfinite(density_grid)),

            "Vanishing boundary density":
                abs(P_boundary) < 1.0e-14,

            "Nonzero boundary amplitude":
                radial_amplitude(1.0, s) > 0,

            "Gaussian tail":
                P_tail < 1.0e-10,

            "Negligible tail probability":
                tail_mass < 1.0e-10,

            "Peak optimizer success":
                numerical_peak.success,

            "Exact vs numerical peak":
                peak_error < TOL_PEAK,

            "Peak stationarity":
                abs(
                    log_density_derivative(x_peak, s)
                ) < 1.0e-9,

            "Negative log-density curvature":
                log_density_second_derivative(
                    x_peak, s
                ) < 0,

            "Peak in physical domain":
                x_peak > 1.0,

            "Positive variance":
                variance > 0,

            "Mean in physical domain":
                mean_x > 1.0,

            "Valid near-core probability":
                0.0 < near_core < 1.0,

            "Excluded TIP minimum":
                x0_tip < 1.0,

            "Polynomial tuning":
                abs(q - s) < 1.0e-14,

            "Consistency s(s-1)=delta":
                abs(s * (s - 1.0) - delta)
                < 1.0e-12,
        }

        all_checks.extend(local_checks.values())

        print()
        print("-" * 76)
        print(f"delta                  = {delta:.8f}")
        print(f"s                      = {s:.12f}")
        print(f"q                      = {q:.12f}")
        print(f"Normalization integral = {norm:.12e}")
        print(f"Quadrature error       = {quad_error:.4e}")
        print(f"Integrated probability = {integral:.12f}")
        print(f"x_peak analytical      = {x_peak:.12f}")
        print(f"x_peak numerical       = {x_peak_num:.12f}")
        print(f"Peak absolute error    = {peak_error:.4e}")
        print(f"Maximum density        = {P_max:.12f}")
        print(f"Mean radius            = {mean_x:.12f}")
        print(f"Mean squared radius    = {mean_x2:.12f}")
        print(f"RMS radius             = {rms_x:.12f}")
        print(f"Variance               = {variance:.12f}")
        print(f"Radial dispersion      = {sigma_x:.12f}")
        print(f"TIP minimum x0         = {x0_tip:.12f}")
        print(f"P(1 < x < 1.5)         = {near_core:.12f}")
        print(f"Tail probability       = {tail_mass:.4e}")
        print(f"Boundary density       = {P_boundary:.4e}")

        print()

        for name, passed in local_checks.items():

            status = "PASS" if passed else "FAIL"

            print(f"{name:36s}: {status}")

        rows.append({

            "delta": delta,
            "s": s,
            "q": q,
            "normalization_scaled": norm,
            "quadrature_error": quad_error,
            "integrated_probability": integral,
            "integral_error": integral_error,
            "x_peak_analytical": x_peak,
            "x_peak_numerical": x_peak_num,
            "peak_error": peak_error,
            "P_max": P_max,
            "mean_x": mean_x,
            "mean_x2": mean_x2,
            "rms_x": rms_x,
            "variance": variance,
            "sigma_x": sigma_x,
            "x0_tip": x0_tip,
            "near_core_probability": near_core,
            "tail_probability": tail_mass,
            "status": (
                "PASS"
                if all(local_checks.values())
                else "FAIL"
            ),
        })


    # ========================================================
    # 4. CROSS-CONFIGURATION CHECKS
    # ========================================================

    peaks = np.array([
        row["x_peak_analytical"]
        for row in rows
    ])

    dispersions = np.array([
        row["sigma_x"]
        for row in rows
    ])

    core_probs = np.array([
        row["near_core_probability"]
        for row in rows
    ])

    cross_checks = {

        "Peak moves toward inner boundary":
            np.all(np.diff(peaks) < 0),

        "Radial dispersion decreases":
            np.all(np.diff(dispersions) < 0),

        "Near-core probability increases":
            np.all(np.diff(core_probs) > 0),
    }

    all_checks.extend(cross_checks.values())

    print()
    print("=" * 76)
    print("CROSS-CONFIGURATION CHECKS")
    print("=" * 76)

    for name, passed in cross_checks.items():

        status = "PASS" if passed else "FAIL"

        print(f"{name:40s}: {status}")


    # ========================================================
    # 5. SAVE RESULTS
    # ========================================================

    csv_file = (
        TAB_DIR / "E02_radial_probability_audit.csv"
    )

    with csv_file.open("w", newline="") as f:

        writer = csv.DictWriter(
            f,
            fieldnames=list(rows[0].keys()),
        )

        writer.writeheader()
        writer.writerows(rows)

    print()
    print("=" * 76)
    print("E02 SUMMARY")
    print("=" * 76)

    print(f"Configurations: {len(rows)}")
    print(f"Total checks:   {len(all_checks)}")
    print(f"Passed:         {sum(all_checks)}")
    print(f"Failed:         {len(all_checks)-sum(all_checks)}")

    print(f"CSV output:     {csv_file}")

    status = (
        "PASS" if all(all_checks) else "FAIL"
    )

    print(f"STATUS: {status}")
    print("=" * 76)

    if not all(all_checks):

        raise RuntimeError("E02 audit failed.")

    return rows


# ============================================================
# 6. FIGURE STYLE
# ============================================================

def set_style():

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


def save_figure(fig, name):

    for extension in ["pdf", "png"]:

        filename = FIG_DIR / f"{name}.{extension}"

        fig.savefig(
            filename,
            dpi=400,
            bbox_inches="tight",
        )

        print(filename)

    plt.close(fig)


# ============================================================
# 7. RECONSTRUCTION OF ORIGINAL FIGURE 2
# ============================================================

def generate_original_figure(rows):

    fig, ax = plt.subplots(
        figsize=(8.0, 5.0),
        constrained_layout=False,
    )

    x = np.linspace(1.0, 3.5, 5000)

    ax.axvspan(
        0.65, 1.0,
        color="gray",
        alpha=0.12,
        zorder=0,
    )

    ax.axvspan(
        0.65, 1.0,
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

    for row, color in zip(rows, COLORS):

        delta = row["delta"]
        s = row["s"]
        norm = row["normalization_scaled"]

        P = probability_density(x, s, norm)

        ax.plot(
            x,
            P,
            color=color,
            linewidth=2.2,
            label=rf"$\delta={delta:g}$",
        )

    ymax = max(
        row["P_max"] for row in rows
    )

    ax.text(
        0.82,
        0.5 * ymax,
        "Excluded region",
        rotation=90,
        ha="center",
        va="center",
        color="0.35",
        fontsize=11,
    )

    ax.set_xlim(0.65, 3.5)
    ax.set_ylim(0, 1.12 * ymax)

    ax.set_xlabel(r"$x=\rho/|\beta|$")
    ax.set_ylabel(r"$\mathcal{P}(x)$")

    ax.set_title(
        r"$n=0,\quad k=l=0,\quad q=s$"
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

    ax.grid(alpha=0.18, linewidth=0.6)

    save_figure(
        fig,
        "fig02_densidade_radial",
    )


# ============================================================
# 8. NEW FIGURE: QUANTITATIVE LOCALIZATION
# ============================================================

def generate_localization_figure():

    delta_grid = np.geomspace(
        0.01, 100.0, 150
    )

    peaks = []
    means = []
    sigmas = []
    core_probs = []

    for delta in delta_grid:

        s = s_parameter(delta)
        norm, _ = normalization(s)

        mean_x, _ = radial_moment(
            1, s, norm
        )

        mean_x2, _ = radial_moment(
            2, s, norm
        )

        sigma_x = np.sqrt(
            max(mean_x2 - mean_x**2, 0.0)
        )

        core_prob, _ = quad(
            lambda x: probability_density(
                x, s, norm
            ),
            1.0,
            1.5,
            epsabs=EPSABS,
            epsrel=EPSREL,
        )

        peaks.append(exact_peak(s))
        means.append(mean_x)
        sigmas.append(sigma_x)
        core_probs.append(core_prob)

    fig, axes = plt.subplots(
        1, 3,
        figsize=(13.5, 4.2),
        constrained_layout=True,
    )

    axes[0].semilogx(
        delta_grid,
        peaks,
        linewidth=2.0,
        label=r"$x_{\mathrm{peak}}$",
    )

    axes[0].semilogx(
        delta_grid,
        means,
        linestyle="--",
        linewidth=2.0,
        label=r"$\langle x\rangle$",
    )

    axes[0].axhline(
        1.0,
        color="gray",
        linestyle=":",
    )

    axes[0].set_ylabel("Dimensionless radius")
    axes[0].set_title("(a) Radial localization")
    axes[0].legend(frameon=False)

    axes[1].semilogx(
        delta_grid,
        sigmas,
        color=COLORS[1],
        linewidth=2.0,
    )

    axes[1].set_ylabel(r"$\sigma_x$")
    axes[1].set_title("(b) Radial dispersion")

    axes[2].semilogx(
        delta_grid,
        core_probs,
        color=COLORS[2],
        linewidth=2.0,
    )

    axes[2].set_ylabel(
        r"$P(1<x<1.5)$"
    )

    axes[2].set_title("(c) Near-core probability")
    axes[2].set_ylim(0.0, 1.02)

    for ax in axes:

        ax.set_xlabel(r"$\delta$")
        ax.grid(alpha=0.2)

        for delta in DELTAS:

            ax.axvline(
                delta,
                color="gray",
                alpha=0.35,
                linestyle=":",
                linewidth=0.8,
            )

    fig.suptitle(
        r"$n=0,\quad k=l=0,\quad q=s(\delta)$"
    )

    save_figure(
        fig,
        "fig04_quantitative_localization",
    )

    csv_file = (
        TAB_DIR / "E02_localization_scan.csv"
    )

    np.savetxt(
        csv_file,
        np.column_stack([
            delta_grid,
            peaks,
            means,
            sigmas,
            core_probs,
        ]),
        delimiter=",",
        header=(
            "delta,x_peak,mean_x,"
            "sigma_x,near_core_probability"
        ),
        comments="",
    )

    print(csv_file)


# ============================================================
# 9. MAIN
# ============================================================

if __name__ == "__main__":

    results = audit()

    set_style()

    print()
    print("FIGURE AND TABLE FILES:")

    generate_original_figure(results)
    generate_localization_figure()

