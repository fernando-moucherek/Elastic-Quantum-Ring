#!/usr/bin/env python3
"""
E06 - First-degree polynomial solutions.

Manuscript: Elastic quantum ring
ID: axioms-4742896

Analytical and numerical investigation of:
    - Polynomial termination
    - Positive confinement roots
    - Boundary admissibility
    - Radial normalization
    - Physical node counting
    - Radial equation residual
"""

from pathlib import Path

import csv
import numpy as np
import sympy as sp
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt

from scipy.integrate import quad


# ============================================================
# CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parents[1]

FIG_DIR = ROOT / "results" / "figures"
TAB_DIR = ROOT / "results" / "tables"

FIG_DIR.mkdir(parents=True, exist_ok=True)
TAB_DIR.mkdir(parents=True, exist_ok=True)

DELTAS = [
    0.0,
    0.25,
    1.0,
    4.0,
    9.0,
    25.0,
]

# Ratio gamma^2/s

GAMMA_RATIOS = [
    0.0,
    0.25,
    0.75,
    1.0,
    1.25,
    2.0,
    4.0,
    6.0,
    10.0,
]

TOL = 1e-9
SYMBOLIC_CHECKS = []
NUMERICAL_CHECKS = []

BLUE = "#0072B2"
ORANGE = "#D55E00"
GREEN = "#009E73"


# ============================================================
# 1. SYMBOLIC AUDIT
# ============================================================

def symbolic_audit():

    print("=" * 76)
    print("E06.01 - SYMBOLIC AUDIT")
    print("=" * 76)

    q, s, G, xi = sp.symbols(
        "q s G xi", real=True
    )

    D = 2*s - 1

    mu = (5*q + G - s)/4
    nu = (s - G - q)/4

    g1 = -2*mu/(2+D)

    f = 1 + g1*xi

    termination = (
        2*mu**2
        -(3+D+2*q)*mu
        +q*(2+D)
    )

    expected = (
        5*q**2
        +(6*G-10*s-12)*q
        +(G-s)*(G-5*s-4)
    )

    # Heun equation multiplied by 2*xi*(xi-1).

    residual = sp.expand(
        2*xi*(xi-1)*sp.diff(f, xi, 2)
        + (
            -2*q*xi*(xi-1)
            +(2+D)*(xi-1)
            +xi
        )*sp.diff(f, xi)
        + (
            2*mu*(xi-1)
            +2*nu*xi
        )*f
    )

    boundary = (
        (s-q-G)*(1+g1)
        +2*g1
    )

    h = G-s

    discriminant = (
        (6*h-4*s-12)**2
        -20*h*(h-4*s-4)
    )

    discriminant_expected = (
        16*h**2
        +32*(s-2)*h
        +16*(s+3)**2
    )

    checks = {

        "Spectral condition mu+nu=q":
            mu+nu-q,

        "Termination polynomial":
            8*termination-expected,

        "Heun residual factorization":
            residual
            -expected*xi/(4*(2*s+1)),

        "Inner boundary compatibility":
            boundary
            -expected/(2*(2*s+1)),

        "Discriminant expansion":
            discriminant-discriminant_expected,
    }

    for name, expression in checks.items():

        result = sp.simplify(expression)

        passed = result == 0

        SYMBOLIC_CHECKS.append(passed)

        print(
            f"{name:45s}: "
            f"{'PASS' if passed else 'FAIL'}"
        )

        if not passed:
            print("Residual:", result)

    print()

    if not all(SYMBOLIC_CHECKS):
        raise RuntimeError(
            "Symbolic audit failed."
        )


# ============================================================
# 2. ANALYTICAL PARAMETERS
# ============================================================

def s_parameter(delta):

    return (
        1.0+np.sqrt(1.0+4.0*delta)
    )/2.0


def termination_coefficients(s, G):

    return np.array([
        5.0,
        6.0*G-10.0*s-12.0,
        (G-s)*(G-5.0*s-4.0),
    ])


def positive_roots(s, G):

    coefficients = termination_coefficients(
        s, G
    )

    roots = np.roots(coefficients)

    admissible = []

    for root in roots:

        if abs(root.imag) < TOL:

            value = float(root.real)

            if value > TOL:

                admissible.append(value)

    return sorted(admissible)


def expected_root_count(s, G):

    if np.isclose(
        G, s,
        atol=TOL,
        rtol=0.0,
    ):
        return 1

    if np.isclose(
        G, 5.0*s+4.0,
        atol=TOL,
        rtol=0.0,
    ):
        return 0

    if G < s:
        return 2

    if G < 5.0*s+4.0:
        return 1

    return 0


def heun_parameters(s, G, q):

    mu = (
        5.0*q+G-s
    )/4.0

    nu = (
        s-G-q
    )/4.0

    g1 = (
        -2.0*mu/(2.0*s+1.0)
    )

    return mu, nu, g1


def energy_dimensionless(delta, q):

    D = np.sqrt(1.0+4.0*delta)

    return q*(
        D+7.0-2.0*np.sqrt(delta)
    )


# ============================================================
# 3. RADIAL WAVEFUNCTION
# ============================================================

def envelope(x, s, q):

    x = np.asarray(x)

    return np.exp(
        s*np.log(x)
        -0.5*q*(x**2-1.0)
    )


def radial(x, s, q, g1):

    return (
        envelope(x, s, q)
        *(1.0+g1*x**2)
    )


def weight(x):

    return np.sqrt(
        np.maximum(x**2-1.0, 0.0)
    )


def normalization(s, q, g1):

    integral, error = quad(
        lambda x: (
            weight(x)
            *radial(x, s, q, g1)**2
        ),
        1.0,
        np.inf,
        epsabs=1e-11,
        epsrel=1e-11,
        limit=500,
    )

    return integral, error


def probability(x, s, q, g1, norm):

    return (
        weight(x)
        *radial(x, s, q, g1)**2
        /norm
    )


# ============================================================
# 4. INDEPENDENT RADIAL EQUATION RESIDUAL
# ============================================================

def radial_residual(x, delta, G, q, g1):

    s = s_parameter(delta)
    D = 2.0*s-1.0

    F = 1.0+g1*x**2
    F1 = 2.0*g1*x
    F2 = 2.0*g1

    L = s/x-q*x
    L1 = -s/x**2-q

    R = F

    R1 = F1+L*F

    R2 = (
        F2
        +2.0*L*F1
        +(L1+L**2)*F
    )

    alpha_beta2 = q*(D+7.0)

    T1 = R2

    T2 = (
        x/(x**2-1.0)*R1
    )

    T3 = (
        -G/(x**2-1.0)
        -delta/x**2
        -q**2*x**2
        +alpha_beta2
    )*R

    residual = T1+T2+T3

    scale = (
        np.abs(T1)
        +np.abs(T2)
        +np.abs(T3)
        +1.0
    )

    return np.max(
        np.abs(residual)/scale
    )


# ============================================================
# 5. NODE COUNT
# ============================================================

def node_information(g1):

    if g1 >= 0.0:
        return 0, np.nan

    x_node = np.sqrt(-1.0/g1)

    if x_node > 1.0+TOL:
        return 1, x_node

    return 0, np.nan


# ============================================================
# 6. NUMERICAL AUDIT
# ============================================================

def numerical_audit():

    print("=" * 76)
    print("E06.02 - NUMERICAL AUDIT")
    print("=" * 76)

    rows = []
    configurations = []

    for delta in DELTAS:

        s = s_parameter(delta)

        G_values = [
            ratio*s
            for ratio in GAMMA_RATIOS
        ]

        # Include the exact upper threshold.

        G_values.append(5.0*s+4.0)

        for G in sorted(set(G_values)):

            roots = positive_roots(s, G)

            expected_count = (
                expected_root_count(s, G)
            )

            count_pass = (
                len(roots) == expected_count
            )

            NUMERICAL_CHECKS.append(
                count_pass
            )

            configurations.append({

                "delta": delta,
                "s": s,
                "gamma_squared": G,
                "positive_roots": len(roots),
                "expected_roots": expected_count,
                "status": (
                    "PASS"
                    if count_pass
                    else "FAIL"
                ),
            })

            for index, q in enumerate(roots):

                mu, nu, g1 = (
                    heun_parameters(s, G, q)
                )

                norm, norm_error = (
                    normalization(s, q, g1)
                )

                integrated, _ = quad(
                    lambda x: probability(
                        x, s, q, g1, norm
                    ),
                    1.0,
                    np.inf,
                    epsabs=1e-11,
                    epsrel=1e-11,
                    limit=500,
                )

                nodes, x_node = (
                    node_information(g1)
                )

                branch = (
                    "q_minus"
                    if len(roots) == 2
                    and index == 0
                    else "q_plus"
                )

                expected_nodes = (
                    1
                    if branch == "q_minus"
                    else 0
                )

                E = energy_dimensionless(
                    delta, q
                )

                coeff = (
                    termination_coefficients(s, G)
                )

                poly_residual = abs(
                    np.polyval(coeff, q)
                )

                poly_scale = (
                    np.sum(
                        np.abs(coeff)
                        *np.array([q*q, q, 1])
                    )
                    +1.0
                )

                polynomial_error = (
                    poly_residual/poly_scale
                )

                # Analytic regular-boundary relation:
                #
                # R'(1) = G R(1).

                boundary_R = 1.0+g1

                boundary_R1 = (
                    (s-q)*(1.0+g1)
                    +2.0*g1
                )

                boundary_error = abs(
                    boundary_R1-G*boundary_R
                )/(
                    1.0
                    +abs(boundary_R1)
                    +abs(G*boundary_R)
                )

                grid = np.linspace(
                    1.0001, 8.0, 3000
                )

                ode_error = radial_residual(
                    grid,
                    delta,
                    G,
                    q,
                    g1,
                )

                checks = {

                    "Positive q":
                        q > 0,

                    "True degree-one polynomial":
                        abs(g1) > TOL,

                    "Spectral termination":
                        abs(mu+nu-q) < TOL,

                    "Polynomial termination":
                        polynomial_error < TOL,

                    "Regular inner boundary":
                        boundary_error < TOL,

                    "Nonzero boundary amplitude":
                        abs(boundary_R) > TOL,

                    "Positive normalization":
                        norm > 0,

                    "Accurate quadrature":
                        norm_error/max(norm, 1e-30)
                        < 1e-8,

                    "Unit integrated probability":
                        abs(integrated-1.0) < TOL,

                    "Positive energy":
                        E > 0,

                    "Expected node count":
                        nodes == expected_nodes,

                    "Radial differential residual":
                        ode_error < 1e-8,
                }

                NUMERICAL_CHECKS.extend(
                    checks.values()
                )

                passed = all(checks.values())

                row = {

                    "delta": delta,
                    "s": s,
                    "gamma_squared": G,
                    "gamma_squared_over_s": G/s,
                    "branch": branch,
                    "q": q,
                    "mu": mu,
                    "nu": nu,
                    "g1": g1,
                    "epsilon": E,
                    "confinement_2m_beta4_a2":
                        q*q,
                    "nodes": nodes,
                    "radial_index": nodes,
                    "x_node": x_node,
                    "normalization_scaled": norm,
                    "integrated_probability":
                        integrated,
                    "polynomial_error":
                        polynomial_error,
                    "boundary_error":
                        boundary_error,
                    "ode_error":
                        ode_error,
                    "status": (
                        "PASS"
                        if passed
                        else "FAIL"
                    ),
                }

                rows.append(row)

                if not passed:

                    print("FAILED CASE:", row)

                    for name, ok in checks.items():

                        if not ok:
                            print("  FAIL:", name)

    save_csv(
        TAB_DIR/"E06_n1_solutions.csv",
        rows,
    )

    save_csv(
        TAB_DIR/"E06_n1_admissibility.csv",
        configurations,
    )

    print()
    print(
        f"Parameter configurations: "
        f"{len(configurations)}"
    )

    print(
        f"Admissible polynomial solutions: "
        f"{len(rows)}"
    )

    print(
        f"Nodeless solutions: "
        f"{sum(r['nodes']==0 for r in rows)}"
    )

    print(
        f"One-node solutions: "
        f"{sum(r['nodes']==1 for r in rows)}"
    )

    print(
        f"Maximum radial residual: "
        f"{max(r['ode_error'] for r in rows):.6e}"
    )

    print(
        f"Maximum boundary error: "
        f"{max(r['boundary_error'] for r in rows):.6e}"
    )

    return rows


def save_csv(path, rows):

    with path.open("w", newline="") as handle:

        writer = csv.DictWriter(
            handle,
            fieldnames=list(rows[0].keys()),
        )

        writer.writeheader()
        writer.writerows(rows)

    print("CSV:", path)


# ============================================================
# 7. REPRESENTATIVE RESULTS
# ============================================================

def representative_table(rows):

    print()
    print("=" * 100)
    print("REPRESENTATIVE SOLUTIONS: gamma = 0")
    print("=" * 100)

    print(
        f"{'delta':>8}"
        f"{'branch':>12}"
        f"{'q':>14}"
        f"{'epsilon':>14}"
        f"{'g1':>14}"
        f"{'nodes':>8}"
        f"{'x_node':>14}"
    )

    for r in rows:

        if abs(r["gamma_squared"]) < TOL:

            print(
                f"{r['delta']:8.2f}"
                f"{r['branch']:>12}"
                f"{r['q']:14.8f}"
                f"{r['epsilon']:14.8f}"
                f"{r['g1']:14.8f}"
                f"{r['nodes']:8d}"
                f"{r['x_node']:14.8f}"
            )


# ============================================================
# 8. GRAPHICAL STYLE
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
        "ps.fonttype": 42,
    })


def save_figure(fig, name):

    for extension in ["pdf", "png"]:

        path = FIG_DIR/f"{name}.{extension}"

        fig.savefig(
            path,
            dpi=400,
            bbox_inches="tight",
            pad_inches=0.12,
        )

        print(path)

    plt.close(fig)


# ============================================================
# 9. CONFINEMENT BRANCHES
# ============================================================

def figure_branches():

    fig, axes = plt.subplots(
        1, 2,
        figsize=(10.5, 5.0),
    )

    for ax, delta in zip(
        axes, [0.25, 4.0]
    ):

        s = s_parameter(delta)

        threshold = (
            5.0*s+4.0
        )/s

        ratios = np.linspace(
            0.0,
            threshold+0.5,
            700,
        )

        lower = []
        upper = []

        for ratio in ratios:

            G = ratio*s

            roots = positive_roots(s, G)

            if len(roots) == 2:

                lower.append(roots[0])
                upper.append(roots[1])

            elif len(roots) == 1:

                lower.append(np.nan)
                upper.append(roots[0])

            else:

                lower.append(np.nan)
                upper.append(np.nan)

        ax.plot(
            ratios,
            lower,
            color=BLUE,
            linewidth=2.2,
            label=r"$q_-$: one node",
        )

        ax.plot(
            ratios,
            upper,
            color=ORANGE,
            linewidth=2.2,
            label=r"$q_+$: nodeless",
        )

        ax.axvline(
            1.0,
            color="0.5",
            linestyle="--",
            linewidth=1.1,
        )

        ax.axvline(
            threshold,
            color="0.5",
            linestyle=":",
            linewidth=1.1,
        )

        ax.axvspan(
            threshold,
            threshold+0.5,
            color="gray",
            alpha=0.12,
        )

        ax.set_xlabel(
            r"$\gamma^2/s$"
        )

        ax.set_ylabel(
            r"Confinement parameter $q$"
        )

        ax.set_title(
            rf"$\delta={delta:g}$"
        )

        ax.set_xlim(
            0, threshold+0.5
        )

        ax.set_ylim(bottom=0)

        ax.grid(alpha=0.18)

    handles, labels = (
        axes[0].get_legend_handles_labels()
    )

    fig.subplots_adjust(
        left=0.10,
        right=0.98,
        bottom=0.15,
        top=0.76,
        wspace=0.32,
    )

    fig.suptitle(
        r"Admissible first-degree polynomial branches",
        y=0.98,
        fontsize=13,
    )

    fig.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.91),
        frameon=False,
        ncol=2,
    )

    save_figure(
        fig,
        "fig06_n1_confinement_branches",
    )


# ============================================================
# 10. WAVEFUNCTION AND PROBABILITY
# ============================================================

def figure_wavefunctions(rows):

    delta = 4.0

    selected = [

        r for r in rows

        if r["delta"] == delta

        and abs(r["gamma_squared"]) < TOL
    ]

    x = np.linspace(
        1.0, 5.0, 4000
    )

    fig, axes = plt.subplots(
        1, 2,
        figsize=(11.0, 5.0),
    )

    for row, color in zip(
        selected, [BLUE, ORANGE]
    ):

        s = row["s"]
        q = row["q"]
        g1 = row["g1"]
        norm = row["normalization_scaled"]

        R = radial(
            x, s, q, g1
        )/np.sqrt(norm)

        # Choose a positive boundary amplitude.

        if R[0] < 0:
            R = -R

        P = probability(
            x, s, q, g1, norm
        )

        name = (
            r"$q_-$"
            if row["branch"] == "q_minus"
            else r"$q_+$"
        )

        label = (
            name
            +rf"$={q:.4f}$"
            +f", nodes={row['nodes']}"
        )

        axes[0].plot(
            x, R,
            color=color,
            linewidth=2.2,
            label=label,
        )

        axes[1].plot(
            x, P,
            color=color,
            linewidth=2.2,
            label=label,
        )

        if row["nodes"] == 1:

            x_node = row["x_node"]

            for ax in axes:

                ax.scatter(
                    x_node,
                    0.0,
                    color=color,
                    s=35,
                    zorder=6,
                )

    axes[0].axhline(
        0.0,
        color="0.4",
        linewidth=0.8,
    )

    for ax in axes:

        ax.axvspan(
            0.8, 1.0,
            color="gray",
            alpha=0.13,
        )

        ax.axvline(
            1.0,
            color="0.4",
            linestyle="--",
        )

        ax.set_xlim(0.8, 5.0)

        ax.set_xlabel(
            r"$x=\rho/|\beta|$"
        )

        ax.grid(alpha=0.18)

    axes[0].set_title(
        "(a) Radial eigenfunctions"
    )

    axes[1].set_title(
        "(b) Radial probability densities"
    )

    axes[0].set_ylabel(r"$R(x)$")
    axes[1].set_ylabel(r"$\mathcal{P}(x)$")

    handles, labels = (
        axes[0].get_legend_handles_labels()
    )

    fig.subplots_adjust(
        left=0.10,
        right=0.98,
        bottom=0.15,
        top=0.76,
        wspace=0.30,
    )

    fig.suptitle(
        r"$n=1,\ \delta=4,\ \gamma=0$:"
        r" distinct tuned Hamiltonians",
        y=0.98,
        fontsize=13,
    )

    fig.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.91),
        ncol=2,
        frameon=False,
    )

    save_figure(
        fig,
        "fig07_n1_radial_solutions",
    )


# ============================================================
# MAIN
# ============================================================

if __name__ == "__main__":

    symbolic_audit()

    rows = numerical_audit()

    representative_table(rows)

    checks = (
        SYMBOLIC_CHECKS
        +NUMERICAL_CHECKS
    )

    print()
    print("=" * 76)
    print("E06 SUMMARY")
    print("=" * 76)

    print(
        "Symbolic checks:  ",
        len(SYMBOLIC_CHECKS),
    )

    print(
        "Numerical checks: ",
        len(NUMERICAL_CHECKS),
    )

    print("Total checks:     ", len(checks))
    print("Passed:           ", sum(checks))
    print("Failed:           ", len(checks)-sum(checks))

    status = (
        "PASS" if all(checks)
        else "FAIL"
    )

    print("STATUS:", status)
    print("=" * 76)

    if not all(checks):
        raise SystemExit(1)

    set_style()

    figure_branches()
    figure_wavefunctions(rows)

