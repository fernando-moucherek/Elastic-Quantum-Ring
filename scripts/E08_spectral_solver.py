#!/usr/bin/env python3
"""
E08 - Initial independent spectral calculation.

Fixed confinement parameters.
No polynomial termination imposed.
"""

from pathlib import Path
import sys
import csv

import numpy as np
import scipy
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt


ROOT = Path(__file__).resolve().parents[1]

sys.path.insert(0, str(ROOT))

from src.spectral_solver import (
    solve_spectrum,
    tan_inkson,
    probability_density,
    count_nodes,
)

FIG_DIR = ROOT / "results" / "figures"
TAB_DIR = ROOT / "results" / "tables"

FIG_DIR.mkdir(parents=True, exist_ok=True)
TAB_DIR.mkdir(parents=True, exist_ok=True)

DELTAS = [0.25, 4.0, 9.0]

Q = 1.0
G = 0.0

N_STATES = 5

N_ELEMENTS = 2400
X_MAX = 12.0

COLORS = [
    "#0072B2",
    "#D55E00",
    "#009E73",
    "#CC79A7",
    "#56B4E9",
]

CHECKS = []
ROWS = []
RESULTS = []


print("=" * 76)
print("E08 - INDEPENDENT RADIAL SPECTRAL SOLVER")
print("=" * 76)

print("NumPy:     ", np.__version__)
print("SciPy:     ", scipy.__version__)
print("Matplotlib:", matplotlib.__version__)

print("Method: linear finite elements")
print("Coordinate: x = cosh(u)")
print("Boundary: generalized Neumann")
print("Fixed q:", Q)
print("gamma squared:", G)
print("Elements:", N_ELEMENTS)
print("Outer boundary:", X_MAX)


# ============================================================
# 1. INITIAL SPECTRAL CALCULATIONS
# ============================================================

for delta in DELTAS:

    result = solve_spectrum(

        delta=delta,
        q=Q,
        gamma_squared=G,

        n_states=N_STATES,

        n_elements=N_ELEMENTS,
        x_max=X_MAX,

        boundary="neumann",
    )

    RESULTS.append(result)

    energies = result.energies

    nodes = [

        count_nodes(result, i)

        for i in range(N_STATES)
    ]

    polynomial_s = (
        1+np.sqrt(1+4*delta)
    )/2

    tuning_distance = abs(
        Q-polynomial_s
    )

    checks = {

        "Finite eigenvalues":
            np.all(np.isfinite(energies)),

        "Positive eigenvalues":
            np.all(energies > 0),

        "Strict spectral ordering":
            np.all(np.diff(energies) > 0),

        "Weighted orthogonality":
            result.orthogonality_error < 1e-9,

        "Generalized eigenvalue residual":
            np.max(result.residuals) < 1e-7,

        "Correct radial node sequence":
            nodes == list(range(N_STATES)),

        "Outer boundary condition":
            np.max(
                np.abs(
                    result.wavefunctions[:, -1]
                )
            ) < 1e-14,

        "Outside constant-polynomial family":
            tuning_distance > 1e-8,

        "Finite wavefunctions":
            np.all(
                np.isfinite(
                    result.wavefunctions
                )
            ),
    }

    CHECKS.extend(checks.values())

    print()
    print("-" * 76)
    print(f"delta = {delta:.4f}")
    print(f"q = {Q:.8f}")
    print(f"q(n=0 tuned) = {polynomial_s:.8f}")

    print(
        f"Distance from n=0 tuning = "
        f"{tuning_distance:.8f}"
    )

    print()

    print(
        f"{'n_r':>6}"
        f"{'epsilon':>20}"
        f"{'nodes':>10}"
        f"{'matrix residual':>20}"
    )

    for i in range(N_STATES):

        print(
            f"{i:6d}"
            f"{energies[i]:20.12f}"
            f"{nodes[i]:10d}"
            f"{result.residuals[i]:20.6e}"
        )

        ROWS.append({

            "delta": delta,
            "q": Q,
            "gamma_squared": G,

            "radial_index": i,

            "epsilon": energies[i],

            "nodes": nodes[i],

            "matrix_residual":
                result.residuals[i],

            "orthogonality_error":
                result.orthogonality_error,

            "boundary":
                result.boundary,

            "n_elements":
                N_ELEMENTS,

            "x_max":
                X_MAX,

        })

    print()

    for name, passed in checks.items():

        print(
            f"{name:42s}: "
            f"{'PASS' if passed else 'FAIL'}"
        )

    print(
        "Orthogonality error:",
        result.orthogonality_error,
    )


# ============================================================
# 2. EXPORT SPECTRAL RESULTS
# ============================================================

csv_file = TAB_DIR/"E08_fixed_q_spectrum.csv"

with csv_file.open("w", newline="") as f:

    writer = csv.DictWriter(
        f,
        fieldnames=list(ROWS[0].keys()),
    )

    writer.writeheader()
    writer.writerows(ROWS)


# ============================================================
# 3. SUMMARY
# ============================================================

print()
print("=" * 76)
print("E08 SUMMARY")
print("=" * 76)

print("Configurations:", len(RESULTS))
print("Eigenstates:", len(ROWS))

print("Total checks:", len(CHECKS))
print("Passed:", sum(CHECKS))
print("Failed:", len(CHECKS)-sum(CHECKS))

print(
    "Maximum matrix residual:",
    max(
        np.max(r.residuals)
        for r in RESULTS
    ),
)

print(
    "Maximum orthogonality error:",
    max(
        r.orthogonality_error
        for r in RESULTS
    ),
)

print("CSV output:", csv_file)

print(
    "STATUS:",
    "PASS" if all(CHECKS) else "FAIL",
)

print("=" * 76)

if not all(CHECKS):

    raise SystemExit(1)


# ============================================================
# 4. SCIENTIFIC FIGURES
# ============================================================

plt.rcParams.update({

    "font.size": 11,
    "axes.labelsize": 12,
    "axes.titlesize": 12,
    "legend.fontsize": 10,
    "mathtext.fontset": "stix",
    "font.family": "DejaVu Sans",
    "pdf.fonttype": 42,
})


def save_figure(fig, name):

    for ext in ["pdf", "png"]:

        path = FIG_DIR/f"{name}.{ext}"

        fig.savefig(
            path,
            dpi=400,
            bbox_inches="tight",
            pad_inches=0.12,
        )

        print(path)

    plt.close(fig)


# ------------------------------------------------------------
# Figure A: Potential and discrete radial energies
# ------------------------------------------------------------

fig, axes = plt.subplots(
    1, 3, figsize=(13.5, 4.8)
)

for ax, result in zip(axes, RESULTS):

    x = result.x

    V = tan_inkson(
        x, result.delta, result.q
    )

    upper = result.energies[-1]

    ax.plot(
        x,
        V,
        color="0.2",
        lw=2.0,
        label=r"$U(x)$",
    )

    for i, epsilon in enumerate(
        result.energies
    ):

        # Draw each level across the classically
        # accessible part of the exterior potential.

        allowed = x[V <= epsilon]

        if len(allowed) > 0:

            left = allowed[0]
            right = allowed[-1]

            ax.hlines(

                epsilon,
                left,
                right,

                color=COLORS[i],
                linewidth=2.0,

            )

            ax.text(
                right+0.12,
                epsilon,
                rf"$n_r={i}$",
                color=COLORS[i],
                va="center",
                fontsize=9,
            )

    ax.axvspan(
        0.7, 1,
        color="gray",
        alpha=0.15,
    )

    ax.axvline(
        1,
        color="0.4",
        ls="--",
    )

    ax.set_xlim(0.7, 8.0)
    ax.set_ylim(-0.5, upper*1.18)

    ax.set_title(
        rf"$\delta={result.delta:g}$"
    )

    ax.set_xlabel(
        r"$x=\rho/|\beta|$"
    )

    ax.set_ylabel(
        r"$U(x),\ \varepsilon_{n_r}$"
    )

    ax.grid(alpha=0.16)

fig.subplots_adjust(
    left=0.07,
    right=0.98,
    bottom=0.15,
    top=0.80,
    wspace=0.32,
)

fig.suptitle(

    r"Fixed confinement: "
    r"$q=1,\ \gamma=0$",

    y=0.96,
)

save_figure(
    fig,
    "fig10_fixed_confinement_spectrum",
)


# ------------------------------------------------------------
# Figure B: Radial wavefunctions and densities
# ------------------------------------------------------------

result = RESULTS[1]

fig, axes = plt.subplots(
    1, 2,
    figsize=(11.0, 5.0),
)

for i in range(N_STATES):

    x = result.x
    R = result.wavefunctions[i]

    P = probability_density(
        result, i
    )

    label = rf"$n_r={i}$"

    axes[0].plot(

        x,
        R,

        color=COLORS[i],
        lw=1.8,
        label=label,

    )

    axes[1].plot(

        x,
        P,

        color=COLORS[i],
        lw=1.8,

    )

axes[0].axhline(
    0,
    color="0.4",
    lw=0.7,
)

axes[0].set_title(
    "(a) Radial eigenfunctions"
)

axes[1].set_title(
    "(b) Radial probability densities"
)

axes[0].set_ylabel(r"$R(x)$")
axes[1].set_ylabel(r"$\mathcal{P}(x)$")

for ax in axes:

    ax.axvspan(
        0.8, 1,
        color="gray",
        alpha=0.15,
    )

    ax.axvline(
        1,
        color="0.4",
        ls="--",
    )

    ax.set_xlim(0.8, 8)

    ax.set_xlabel(
        r"$x=\rho/|\beta|$"
    )

    ax.grid(alpha=0.16)

handles, labels = (
    axes[0].get_legend_handles_labels()
)

fig.subplots_adjust(
    left=0.10,
    right=0.98,
    bottom=0.15,
    top=0.75,
    wspace=0.30,
)

fig.suptitle(

    r"Single fixed Hamiltonian: "
    r"$\delta=4,\ q=1,\ \gamma=0$",

    y=0.98,

)

fig.legend(

    handles,
    labels,

    loc="upper center",

    bbox_to_anchor=(0.5, 0.91),

    frameon=False,
    ncol=5,

)

save_figure(

    fig,

    "fig11_fixed_confinement_wavefunctions",

)
