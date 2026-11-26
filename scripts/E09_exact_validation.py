#!/usr/bin/env python3
"""
E09 - Independent validation against exact solutions.

Project: Elastic Quantum Ring
Manuscript: axioms-4742896

Benchmarks:
    n = 0: six exact solutions
    n = 1: twelve exact solutions
    n = 2: eighteen exact solutions

Total: 36 independent tuned Hamiltonians.
"""

from pathlib import Path
import sys
import csv

import numpy as np
import scipy
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt

from scipy.integrate import quad
from numpy.polynomial.legendre import leggauss


# ============================================================
# CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parents[1]

sys.path.insert(0, str(ROOT))

from src.spectral_solver import (
    solve_spectrum,
    count_nodes,
    probability_density,
)

FIG_DIR = ROOT / "results" / "figures"
TAB_DIR = ROOT / "results" / "tables"

FIG_DIR.mkdir(parents=True, exist_ok=True)
TAB_DIR.mkdir(parents=True, exist_ok=True)

DELTAS = [0.0, 0.25, 1.0, 4.0, 9.0, 25.0]

N_ELEMENTS = 4800
QUADRATURE_ORDER = 8

TOL_ENERGY = 1e-4
TOL_FIDELITY = 1e-6
TOL_WAVEFUNCTION = 1e-3
TOL_RESIDUAL = 1e-7
TOL_ORTHOGONALITY = 1e-9
TOL_TAIL = 1e-10

CHECKS = []
ROWS = []
PROFILES = {}

COLORS = {
    0: "#009E73",
    1: "#0072B2",
    2: "#D55E00",
}


# ============================================================
# 1. ANALYTICAL FUNCTIONS
# ============================================================

def s_parameter(delta):

    return (
        1 + np.sqrt(1 + 4*delta)
    )/2


def exact_energy(delta, q, degree):

    D = np.sqrt(1 + 4*delta)

    return q*(
        4*degree
        + D + 3
        - 2*np.sqrt(delta)
    )


def exact_radial(x, case):

    x = np.asarray(x)

    s = case["s"]
    q = case["q"]

    polynomial = (
        1
        +case["g1"]*x**2
        +case["g2"]*x**4
    )

    envelope = np.exp(
        s*np.log(x)
        -0.5*q*(x**2-1)
    )

    return envelope*polynomial


def exact_normalization(case):

    integral, error = quad(

        lambda x:
            np.sqrt(x*x-1)
            *exact_radial(x, case)**2,

        1.0,
        np.inf,

        epsabs=1e-11,
        epsrel=1e-11,
        limit=500,
    )

    if (
        not np.isfinite(integral)
        or integral <= 0
    ):
        raise RuntimeError(
            "Invalid exact normalization"
        )

    return integral, error


# ============================================================
# 2. LOAD ANALYTICAL BENCHMARKS
# ============================================================

def load_csv(path):

    with path.open("r", newline="") as f:

        return list(csv.DictReader(f))


def load_benchmarks():

    cases = []

    # --------------------------------------------------------
    # Degree zero
    # --------------------------------------------------------

    for delta in DELTAS:

        s = s_parameter(delta)
        q = s

        cases.append({

            "degree": 0,
            "delta": delta,
            "s": s,
            "q": q,
            "gamma_squared": 0.0,
            "g1": 0.0,
            "g2": 0.0,
            "radial_index": 0,

            "epsilon_reference":
                exact_energy(delta, q, 0),

            "source": "E05",

        })

    # --------------------------------------------------------
    # Degree one and degree two
    # --------------------------------------------------------

    for degree, filename in [

        (1, "E06_n1_solutions.csv"),
        (2, "E07_n2_solutions.csv"),

    ]:

        path = TAB_DIR/filename

        if not path.exists():

            raise FileNotFoundError(path)

        rows = load_csv(path)

        for r in rows:

            if abs(
                float(r["gamma_squared"])
            ) > 1e-10:

                continue

            if r["status"] != "PASS":

                raise RuntimeError(
                    f"Unvalidated benchmark: {r}"
                )

            delta = float(r["delta"])
            q = float(r["q"])

            cases.append({

                "degree": degree,
                "delta": delta,
                "s": float(r["s"]),
                "q": q,
                "gamma_squared": 0.0,

                "g1": float(r["g1"]),

                "g2":
                    float(r["g2"])
                    if degree == 2
                    else 0.0,

                "radial_index":
                    int(r["nodes"]),

                "epsilon_reference":
                    float(r["epsilon"]),

                "source":
                    f"E0{degree+5}",

            })

    cases.sort(

        key=lambda r: (
            r["degree"],
            r["delta"],
            r["q"],
        )
    )

    counts = {

        degree: sum(
            r["degree"] == degree
            for r in cases
        )

        for degree in [0, 1, 2]
    }

    if counts != {0: 6, 1: 12, 2: 18}:

        raise RuntimeError(
            f"Unexpected benchmark counts: {counts}"
        )

    print("Degree n=0:", counts[0])
    print("Degree n=1:", counts[1])
    print("Degree n=2:", counts[2])
    print("Total benchmarks:", len(cases))

    return cases


# ============================================================
# 3. CONTROL OF THE OUTER BOUNDARY
# ============================================================

def choose_x_max(case, norm):

    q = case["q"]

    # Use a conservative Gaussian decay scale,
    # followed by explicit tail verification.

    x_max = max(
        12.0,
        np.sqrt(80.0/q),
    )

    for attempt in range(12):

        tail, _ = quad(

            lambda x:
                np.sqrt(x*x-1)
                *exact_radial(x, case)**2/norm,

            x_max,
            np.inf,

            epsabs=1e-13,
            epsrel=1e-9,
            limit=300,
        )

        if tail < TOL_TAIL:

            return x_max, tail

        x_max *= 1.25

    raise RuntimeError(
        "Unable to control exact probability tail"
    )


# ============================================================
# 4. INDEPENDENT WEIGHTED COMPARISON
# ============================================================

def compare_wavefunctions(
    result,
    state,
    case,
    exact_norm,
):

    # Integrate over the actual piecewise-linear
    # finite-element representation in u.
    #
    # Weight: sinh(u)^2.

    u = result.u
    R = result.wavefunctions[state]

    left = u[:-1]
    right = u[1:]

    h = right-left

    points, weights = leggauss(10)

    N0 = (1-points)/2
    N1 = (1+points)/2

    uq = (
        (left+right)[:, None]/2
        +h[:, None]*points[None, :]/2
    )

    R_fem = (
        R[:-1, None]*N0[None, :]
        +R[1:, None]*N1[None, :]
    )

    xq = np.cosh(uq)

    R_exact = (
        exact_radial(xq, case)
        /np.sqrt(exact_norm)
    )

    integration_weight = (

        h[:, None]/2

        *weights[None, :]

        *np.sinh(uq)**2

    )

    fem_norm = np.sum(
        integration_weight*R_fem**2
    )

    exact_domain_norm = np.sum(
        integration_weight*R_exact**2
    )

    overlap = np.sum(

        integration_weight
        *R_fem
        *R_exact
    )

    phase = (
        1.0 if overlap >= 0
        else -1.0
    )

    fidelity = overlap**2

    error_inside = np.sum(

        integration_weight

        *(phase*R_fem-R_exact)**2
    )

    # The FEM function is extended by zero
    # outside the truncated domain.

    tail = max(
        1.0-exact_domain_norm,
        0.0,
    )

    l2_error = np.sqrt(
        error_inside+tail
    )

    return {

        "fem_norm": float(fem_norm),

        "exact_domain_norm":
            float(exact_domain_norm),

        "overlap": float(overlap),

        "fidelity": float(fidelity),

        "l2_error": float(l2_error),

        "phase": phase,

    }


# ============================================================
# 5. BENCHMARK VALIDATION
# ============================================================

def validate_case(case):

    degree = case["degree"]
    delta = case["delta"]
    q = case["q"]
    nr = case["radial_index"]

    epsilon_exact = exact_energy(
        delta, q, degree
    )

    reference_error = abs(

        epsilon_exact
        -case["epsilon_reference"]

    )/abs(epsilon_exact)

    norm, norm_error = (
        exact_normalization(case)
    )

    x_max, tail = choose_x_max(
        case, norm
    )

    result = solve_spectrum(

        delta=delta,

        q=q,

        gamma_squared=0.0,

        n_states=max(4, nr+2),

        n_elements=N_ELEMENTS,

        x_max=x_max,

        boundary="neumann",

        quadrature_order=QUADRATURE_ORDER,

        tol=1e-11,

    )

    epsilon_num = result.energies[nr]

    signed_error = (
        epsilon_num-epsilon_exact
    )

    energy_error = abs(
        signed_error/epsilon_exact
    )

    nodes = count_nodes(
        result, nr
    )

    comparison = compare_wavefunctions(

        result,
        nr,
        case,
        norm,

    )

    fidelity = comparison["fidelity"]

    l2_error = comparison["l2_error"]

    checks = {

        "Reference energy consistency":
            reference_error < 1e-10,

        "Positive exact normalization":
            norm > 0,

        "Exact normalization accuracy":
            norm_error/norm < 1e-8,

        "Negligible exact tail":
            tail < TOL_TAIL,

        "Correct radial node count":
            nodes == nr,

        "Relative eigenvalue error":
            energy_error < TOL_ENERGY,

        "Variational upper-bound consistency":
            signed_error >= (
                -1e-8*abs(epsilon_exact)
            ),

        "Independent FEM normalization":
            abs(
                comparison["fem_norm"]-1
            ) < 1e-9,

        "Exact norm on numerical domain":
            abs(
                comparison["exact_domain_norm"]-1
            ) < 1e-9,

        "Wavefunction fidelity":
            (
                1-TOL_FIDELITY
                < fidelity
                <= 1+1e-9
            ),

        "Weighted L2 wavefunction error":
            l2_error < TOL_WAVEFUNCTION,

        "Matrix eigenvalue residual":
            result.residuals[nr]
            < TOL_RESIDUAL,

        "Weighted orthogonality":
            result.orthogonality_error
            < TOL_ORTHOGONALITY,

    }

    CHECKS.extend(checks.values())

    passed = all(checks.values())

    row = {

        "degree": degree,
        "delta": delta,
        "q": q,
        "radial_index": nr,

        "epsilon_exact":
            epsilon_exact,

        "epsilon_fem":
            epsilon_num,

        "signed_energy_error":
            signed_error,

        "relative_energy_error":
            energy_error,

        "energy_error_percent":
            100*energy_error,

        "reference_energy_error":
            reference_error,

        "nodes": nodes,

        "fidelity": fidelity,

        "infidelity":
            max(0.0, 1-fidelity),

        "wavefunction_l2_error":
            l2_error,

        "matrix_residual":
            result.residuals[nr],

        "orthogonality_error":
            result.orthogonality_error,

        "fem_norm":
            comparison["fem_norm"],

        "exact_tail_probability":
            tail,

        "n_elements": N_ELEMENTS,

        "quadrature_order":
            QUADRATURE_ORDER,

        "x_max": x_max,

        "status":
            "PASS" if passed else "FAIL",

    }

    if delta == 4.0:

        key = (degree, nr)

        PROFILES[key] = {

            "case": case,

            "x": result.x,

            "R_fem":
                comparison["phase"]
                *result.wavefunctions[nr],

            "R_exact":
                exact_radial(
                    result.x, case
                )/np.sqrt(norm),

            "P_fem":
                probability_density(
                    result, nr
                ),

            "P_exact":
                np.sqrt(
                    result.x**2-1
                )
                *exact_radial(
                    result.x, case
                )**2/norm,

            "relative_energy_error":
                energy_error,

        }

    print(

        f"{degree:3d}"
        f"{delta:8.2f}"
        f"{nr:5d}"
        f"{q:12.6f}"
        f"{epsilon_exact:15.8f}"
        f"{epsilon_num:15.8f}"
        f"{energy_error:13.3e}"
        f"{l2_error:13.3e}"
        f"{row['status']:>8}"

    )

    if not passed:

        for name, ok in checks.items():

            if not ok:

                print("    FAIL:", name)

    return row


# ============================================================
# 6. EXPORT
# ============================================================

def save_results(rows):

    path = (
        TAB_DIR/"E09_exact_validation.csv"
    )

    with path.open("w", newline="") as f:

        writer = csv.DictWriter(

            f,

            fieldnames=list(
                rows[0].keys()
            ),

        )

        writer.writeheader()
        writer.writerows(rows)

    print("CSV:", path)


# ============================================================
# 7. FIGURE STYLE
# ============================================================

def set_style():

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


# ============================================================
# 8. EXACT VERSUS NUMERICAL EIGENVALUES
# ============================================================

def figure_energy_validation(rows):

    fig, axes = plt.subplots(

        1, 2,

        figsize=(11.5, 5.2),

    )

    for degree in [0, 1, 2]:

        selected = [

            r for r in rows

            if r["degree"] == degree

        ]

        exact = np.array([

            r["epsilon_exact"]

            for r in selected

        ])

        numerical = np.array([

            r["epsilon_fem"]

            for r in selected

        ])

        errors = np.array([

            r["relative_energy_error"]

            for r in selected

        ])

        color = COLORS[degree]

        axes[0].scatter(

            exact,
            numerical,

            color=color,

            s=35,

            alpha=0.8,

            label=rf"$n={degree}$",

        )

        axes[1].scatter(

            exact,

            np.maximum(errors, 1e-16),

            color=color,

            s=35,

            alpha=0.8,

            label=rf"$n={degree}$",

        )

    max_energy = max(

        r["epsilon_exact"]

        for r in rows

    )

    axes[0].plot(

        [0, max_energy*1.05],

        [0, max_energy*1.05],

        color="0.3",

        ls="--",

        lw=1.1,

    )

    axes[0].set_xlabel(
        r"Exact eigenvalue $\varepsilon_{\rm exact}$"
    )

    axes[0].set_ylabel(
        r"FEM eigenvalue $\varepsilon_{\rm FEM}$"
    )

    axes[0].set_title(
        "(a) Eigenvalue agreement"
    )

    axes[0].set_aspect(
        "equal", adjustable="box"
    )

    axes[1].set_yscale("log")

    axes[1].axhline(

        TOL_ENERGY,

        color="0.4",

        ls="--",

        lw=1.0,

        label="Acceptance threshold",

    )

    axes[1].set_xlabel(
        r"Exact eigenvalue $\varepsilon_{\rm exact}$"
    )

    axes[1].set_ylabel(
        "Relative eigenvalue error"
    )

    axes[1].set_title(
        "(b) Numerical accuracy"
    )

    axes[1].legend(
        loc="best",
        frameon=False,
    )

    for ax in axes:

        ax.grid(
            alpha=0.18,
            which="both",
        )

    handles, labels = (
        axes[0].get_legend_handles_labels()
    )

    fig.subplots_adjust(

        left=0.10,
        right=0.98,
        bottom=0.15,
        top=0.75,
        wspace=0.33,

    )

    fig.suptitle(

        "Independent FEM validation: "
        "36 exact benchmarks",

        y=0.98,

    )

    fig.legend(

        handles,
        labels,

        loc="upper center",

        bbox_to_anchor=(0.5, 0.91),

        ncol=3,

        frameon=False,

    )

    save_figure(

        fig,

        "fig12_exact_eigenvalue_validation",

    )


# ============================================================
# 9. EXACT VERSUS NUMERICAL WAVEFUNCTIONS
# ============================================================

def figure_wavefunction_validation():

    keys = [

        (0, 0),

        (1, 0),
        (1, 1),

        (2, 0),
        (2, 1),
        (2, 2),

    ]

    fig, axes = plt.subplots(

        2, 3,

        figsize=(13.5, 8.0),

    )

    for ax, key in zip(
        axes.flat, keys
    ):

        profile = PROFILES[key]

        case = profile["case"]

        degree, nr = key

        x = profile["x"]

        ax.plot(

            x,

            profile["R_exact"],

            color="#0072B2",

            lw=2.4,

            label="Exact",

        )

        ax.plot(

            x,

            profile["R_fem"],

            color="#D55E00",

            lw=1.5,

            ls="--",

            label="FEM",

        )

        ax.axhline(
            0,
            color="0.5",
            lw=0.7,
        )

        ax.axvspan(
            0.8,
            1.0,
            color="gray",
            alpha=0.12,
        )

        ax.axvline(
            1.0,
            color="0.4",
            ls="--",
            lw=0.8,
        )

        ax.set_xlim(0.8, 5.5)

        ax.set_title(

            rf"$n={degree},\ "
            rf"n_r={nr},\ "
            rf"q={case['q']:.4f}$"

        )

        ax.set_xlabel(
            r"$x=\rho/|\beta|$"
        )

        ax.set_ylabel(r"$R(x)$")

        ax.grid(alpha=0.16)

        ax.text(

            0.96,

            0.95,

            (
                "Rel. energy error\n"

                f"{profile['relative_energy_error']:.2e}"
            ),

            transform=ax.transAxes,

            ha="right",

            va="top",

            fontsize=8,

        )

    handles, labels = (
        axes[0, 0].get_legend_handles_labels()
    )

    fig.subplots_adjust(

        left=0.08,
        right=0.98,
        bottom=0.09,
        top=0.82,

        hspace=0.38,
        wspace=0.33,

    )

    fig.suptitle(

        r"Exact and FEM radial eigenfunctions: "
        r"$\delta=4,\ \gamma=0$",

        y=0.97,

    )

    fig.legend(

        handles,
        labels,

        loc="upper center",

        bbox_to_anchor=(0.5, 0.92),

        frameon=False,

        ncol=2,

    )

    save_figure(

        fig,

        "fig13_exact_wavefunction_validation",

    )


# ============================================================
# 10. VALIDATION SUMMARY BY POLYNOMIAL DEGREE
# ============================================================

def print_degree_summary(rows):

    print()
    print("=" * 95)
    print("VALIDATION BY POLYNOMIAL DEGREE")
    print("=" * 95)

    print(

        f"{'Degree':>8}"

        f"{'Cases':>8}"

        f"{'Max energy error':>20}"

        f"{'Max L2 error':>20}"

        f"{'Min fidelity':>20}"

    )

    for degree in [0, 1, 2]:

        selected = [

            r for r in rows

            if r["degree"] == degree

        ]

        max_energy_error = max(

            r["relative_energy_error"]

            for r in selected

        )

        max_l2_error = max(

            r["wavefunction_l2_error"]

            for r in selected

        )

        min_fidelity = min(

            r["fidelity"]

            for r in selected

        )

        print(

            f"{degree:8d}"

            f"{len(selected):8d}"

            f"{max_energy_error:20.6e}"

            f"{max_l2_error:20.6e}"

            f"{min_fidelity:20.12f}"

        )


# ============================================================
# MAIN
# ============================================================

if __name__ == "__main__":

    print("=" * 100)
    print("E09 - EXACT SPECTRAL VALIDATION")
    print("=" * 100)

    print("NumPy:     ", np.__version__)
    print("SciPy:     ", scipy.__version__)
    print("Matplotlib:", matplotlib.__version__)

    print("FEM elements:", N_ELEMENTS)

    print(
        "Quadrature order:",
        QUADRATURE_ORDER,
    )

    print()

    cases = load_benchmarks()

    print()

    print(

        f"{'n':>3}"

        f"{'delta':>8}"

        f"{'nr':>5}"

        f"{'q':>12}"

        f"{'Exact energy':>15}"

        f"{'FEM energy':>15}"

        f"{'Rel. error':>13}"

        f"{'L2 error':>13}"

        f"{'Status':>8}"

    )

    for case in cases:

        ROWS.append(
            validate_case(case)
        )

    save_results(ROWS)

    print_degree_summary(ROWS)

    print()
    print("=" * 76)
    print("E09 SUMMARY")
    print("=" * 76)

    print("Benchmarks:", len(ROWS))

    print(

        "Passed benchmarks:",

        sum(
            r["status"] == "PASS"
            for r in ROWS
        ),

    )

    print("Total checks:", len(CHECKS))
    print("Passed:", sum(CHECKS))
    print("Failed:", len(CHECKS)-sum(CHECKS))

    print(

        "Maximum relative energy error:",

        max(
            r["relative_energy_error"]
            for r in ROWS
        ),

    )

    print(

        "Maximum wavefunction L2 error:",

        max(
            r["wavefunction_l2_error"]
            for r in ROWS
        ),

    )

    print(

        "Minimum fidelity:",

        min(
            r["fidelity"]
            for r in ROWS
        ),

    )

    print(

        "Maximum exact tail probability:",

        max(
            r["exact_tail_probability"]
            for r in ROWS
        ),

    )

    print(

        "Maximum matrix residual:",

        max(
            r["matrix_residual"]
            for r in ROWS
        ),

    )

    print(

        "STATUS:",

        "PASS" if all(CHECKS)
        else "FAIL",

    )

    print("=" * 76)

    if not all(CHECKS):

        raise SystemExit(1)

    set_style()

    figure_energy_validation(ROWS)

    figure_wavefunction_validation()

