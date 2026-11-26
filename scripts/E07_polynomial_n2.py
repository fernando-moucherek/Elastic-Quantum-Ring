#!/usr/bin/env python3
"""
E07 - Second-degree polynomial solutions.

Manuscript: Elastic quantum ring
ID: axioms-4742896
"""

from pathlib import Path
import csv

import numpy as np
import sympy as sp
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from scipy.integrate import quad


ROOT = Path(__file__).resolve().parents[1]
FIG_DIR = ROOT / "results" / "figures"
TAB_DIR = ROOT / "results" / "tables"

FIG_DIR.mkdir(parents=True, exist_ok=True)
TAB_DIR.mkdir(parents=True, exist_ok=True)

DELTAS = [0.0, 0.25, 1.0, 4.0, 9.0, 25.0]

RATIOS = [
    0.0, 0.25, 0.75, 1.0,
    1.25, 2.0, 4.0, 6.0,
    8.0, 10.0, 15.0, 25.0,
]

TOL = 1e-9

CHECKS = []

COLORS = {
    0: "#009E73",
    1: "#0072B2",
    2: "#D55E00",
}


# ============================================================
# 1. SYMBOLIC AUDIT
# ============================================================

def symbolic_audit():

    print("=" * 76)
    print("E07.01 - SYMBOLIC AUDIT")
    print("=" * 76)

    q, s, G, xi = sp.symbols(
        "q s G xi", real=True
    )

    h = G-s

    mu = (9*q+G-s)/4
    nu = (s-G-q)/4

    g1 = -2*mu/(2*s+1)

    g2 = (
        (2*s+2+2*q-2*mu)*g1
        +4*q
    )/(2*(2*s+3))

    g3 = (
        (4*s+8+4*q-2*mu)*g2
        +2*q*g1
    )/(3*(2*s+5))

    F2 = (
        45*q**3
        +(59*h-76*s-308)*q**2
        +(
            15*h**2-88*h*s-200*h
            +32*s**2+224*s+320
        )*q
        +h*(h-4*s-4)*(h-8*s-16)
    )

    denominator = (
        48*(2*s+1)*(2*s+3)*(2*s+5)
    )

    f = 1+g1*xi+g2*xi**2

    residual = (
        2*xi*(xi-1)*sp.diff(f, xi, 2)
        +(
            -2*q*xi*(xi-1)
            +(2*s+1)*(xi-1)
            +xi
        )*sp.diff(f, xi)
        +(2*mu*(xi-1)+2*nu*xi)*f
    )

    boundary = (
        (s-q-G)*f.subs(xi, 1)
        +2*sp.diff(f, xi).subs(xi, 1)
    )

    tests = {

        "Spectral condition":
            mu+nu-2*q,

        "Cubic termination polynomial":
            g3+F2/denominator,

        "Heun residual factorization":
            residual
            -3*(2*s+5)*g3*xi**2,

        "Inner boundary identity":
            boundary
            -6*(2*s+5)*g3,

        "Degree of termination polynomial":
            sp.Poly(F2, q).degree()-3,
    }

    results = []

    for name, expr in tests.items():

        result = sp.simplify(expr)

        passed = result == 0

        results.append(passed)
        CHECKS.append(passed)

        print(
            f"{name:45s}: "
            f"{'PASS' if passed else 'FAIL'}"
        )

        if not passed:
            print("Residual:", result)

    if not all(results):
        raise RuntimeError("Symbolic audit failed.")

    print()
    print("Cubic polynomial:")
    print(sp.collect(sp.expand(F2), q))


# ============================================================
# 2. POLYNOMIAL COEFFICIENTS
# ============================================================

def s_parameter(delta):

    return (1+np.sqrt(1+4*delta))/2


def cubic_coefficients(s, G):

    h = G-s

    return np.array([

        45.0,

        59*h-76*s-308,

        15*h*h-88*h*s-200*h
        +32*s*s+224*s+320,

        h*(h-4*s-4)*(h-8*s-16),

    ])


def positive_roots(s, G):

    roots = np.roots(
        cubic_coefficients(s, G)
    )

    return sorted([

        float(r.real)

        for r in roots

        if abs(r.imag) < TOL
        and r.real > TOL

    ])


def polynomial_coefficients(s, G, q):

    mu = (9*q+G-s)/4
    nu = (s-G-q)/4

    g1 = -2*mu/(2*s+1)

    g2 = (
        (2*s+2+2*q-2*mu)*g1
        +4*q
    )/(2*(2*s+3))

    g3 = (
        (4*s+8+4*q-2*mu)*g2
        +2*q*g1
    )/(3*(2*s+5))

    return mu, nu, g1, g2, g3


# ============================================================
# 3. RADIAL FUNCTIONS
# ============================================================

def envelope(x, s, q):

    x = np.asarray(x)

    return np.exp(
        s*np.log(x)
        -0.5*q*(x*x-1)
    )


def radial(x, s, q, g1, g2):

    return (
        envelope(x, s, q)
        *(1+g1*x*x+g2*x**4)
    )


def weight(x):

    return np.sqrt(
        np.maximum(x*x-1, 0)
    )


def normalization(s, q, g1, g2):

    return quad(

        lambda x:
            weight(x)
            *radial(x, s, q, g1, g2)**2,

        1,
        np.inf,

        epsabs=1e-11,
        epsrel=1e-11,
        limit=500,
    )


def probability(x, s, q, g1, g2, norm):

    return (
        weight(x)
        *radial(x, s, q, g1, g2)**2
        /norm
    )


def physical_nodes(g1, g2):

    roots = np.roots([g2, g1, 1])

    return sorted([

        np.sqrt(r.real)

        for r in roots

        if abs(r.imag) < TOL
        and r.real > 1+TOL

    ])


# ============================================================
# 4. ORIGINAL RADIAL EQUATION RESIDUAL
# ============================================================

def ode_residual(x, delta, G, q, g1, g2):

    s = s_parameter(delta)
    D = 2*s-1

    F = 1+g1*x*x+g2*x**4

    F1 = 2*g1*x+4*g2*x**3

    F2 = 2*g1+12*g2*x*x

    L = s/x-q*x
    L1 = -s/x**2-q

    R1 = F1+L*F

    R2 = (
        F2+2*L*F1+(L1+L*L)*F
    )

    T1 = R2

    T2 = x/(x*x-1)*R1

    T3 = (
        -G/(x*x-1)
        -delta/x**2
        -q*q*x*x
        +q*(D+11)
    )*F

    scale = (
        abs(T1)+abs(T2)+abs(T3)+1
    )

    return np.max(
        abs(T1+T2+T3)/scale
    )


# ============================================================
# 5. CSV OUTPUT
# ============================================================

def save_csv(path, rows):

    with path.open("w", newline="") as f:

        writer = csv.DictWriter(
            f,
            fieldnames=list(rows[0].keys()),
        )

        writer.writeheader()
        writer.writerows(rows)

    print("CSV:", path)


# ============================================================
# 6. NUMERICAL AUDIT
# ============================================================

def numerical_audit():

    rows = []
    configurations = []

    print()
    print("=" * 76)
    print("E07.02 - NUMERICAL AUDIT")
    print("=" * 76)

    grid = np.linspace(
        1.0001, 10, 4000
    )

    for delta in DELTAS:

        s = s_parameter(delta)

        G_values = sorted(set(

            [r*s for r in RATIOS]

            +[s, 5*s+4, 9*s+16]

        ))

        for G in G_values:

            roots = positive_roots(s, G)

            configurations.append({

                "delta": delta,
                "s": s,
                "gamma_squared": G,
                "gamma_squared_over_s": G/s,
                "positive_roots": len(roots),

            })

            for index, q in enumerate(roots):

                mu, nu, g1, g2, g3 = (
                    polynomial_coefficients(
                        s, G, q
                    )
                )

                norm, norm_error = (
                    normalization(s, q, g1, g2)
                )

                integrated, _ = quad(

                    lambda x: probability(
                        x, s, q, g1, g2, norm
                    ),

                    1,
                    np.inf,

                    epsabs=1e-11,
                    epsrel=1e-11,
                    limit=500,
                )

                nodes = physical_nodes(g1, g2)

                epsilon = q*(
                    2*s+10-2*np.sqrt(delta)
                )

                R_boundary = 1+g1+g2

                R1_boundary = (
                    (s-q)*R_boundary
                    +2*g1+4*g2
                )

                boundary_error = abs(
                    R1_boundary-G*R_boundary
                )/(
                    1
                    +abs(R1_boundary)
                    +abs(G*R_boundary)
                )

                coeff = cubic_coefficients(
                    s, G
                )

                polynomial_error = abs(
                    np.polyval(coeff, q)
                )/(
                    1+np.sum(
                        abs(coeff)
                        *np.array([q**3, q*q, q, 1])
                    )
                )

                residual = ode_residual(
                    grid, delta, G, q, g1, g2
                )

                tests = {

                    "Positive confinement":
                        q > 0,

                    "True degree-two polynomial":
                        abs(g2) > TOL,

                    "Spectral termination":
                        abs(mu+nu-2*q) < TOL,

                    "Series termination":
                        abs(g3) < TOL,

                    "Cubic polynomial residual":
                        polynomial_error < TOL,

                    "Inner boundary":
                        boundary_error < TOL,

                    "Nonzero boundary amplitude":
                        abs(R_boundary) > TOL,

                    "Positive normalization":
                        norm > 0,

                    "Quadrature accuracy":
                        norm_error/max(norm, 1e-30)
                        < 1e-8,

                    "Normalized probability":
                        abs(integrated-1) < TOL,

                    "Positive transverse energy":
                        epsilon > 0,

                    "Valid node count":
                        len(nodes) in [0, 1, 2],

                    "Original radial equation":
                        residual < 1e-8,

                }

                CHECKS.extend(tests.values())

                passed = all(tests.values())

                row = {

                    "delta": delta,
                    "s": s,
                    "gamma_squared": G,
                    "gamma_squared_over_s": G/s,
                    "root_order": index+1,
                    "q": q,
                    "epsilon": epsilon,
                    "g1": g1,
                    "g2": g2,
                    "g3": g3,
                    "nodes": len(nodes),
                    "radial_index": len(nodes),

                    "x_node_1":
                        nodes[0]
                        if len(nodes) >= 1
                        else np.nan,

                    "x_node_2":
                        nodes[1]
                        if len(nodes) >= 2
                        else np.nan,

                    "normalization_scaled": norm,
                    "integrated_probability":
                        integrated,
                    "polynomial_error":
                        polynomial_error,
                    "boundary_error":
                        boundary_error,
                    "ode_error": residual,

                    "status":
                        "PASS" if passed else "FAIL",

                }

                rows.append(row)

                if not passed:

                    print("FAILED CASE:", row)

                    for name, ok in tests.items():

                        if not ok:
                            print("FAIL:", name)

    save_csv(
        TAB_DIR/"E07_n2_solutions.csv",
        rows,
    )

    save_csv(
        TAB_DIR/"E07_n2_admissibility.csv",
        configurations,
    )

    print()
    print("Parameter configurations:", len(configurations))
    print("Admissible solutions:", len(rows))

    for n in [0, 1, 2]:

        print(
            f"Solutions with {n} nodes:",
            sum(r["nodes"] == n for r in rows),
        )

    print(
        "Maximum radial residual:",
        max(r["ode_error"] for r in rows),
    )

    print(
        "Maximum boundary error:",
        max(r["boundary_error"] for r in rows),
    )

    return rows


# ============================================================
# 7. REPRESENTATIVE SOLUTIONS
# ============================================================

def representative_table(rows):

    print()
    print("=" * 110)
    print("REPRESENTATIVE SOLUTIONS: gamma = 0")
    print("=" * 110)

    print(
        f"{'delta':>8}"
        f"{'root':>6}"
        f"{'q':>14}"
        f"{'epsilon':>14}"
        f"{'g1':>13}"
        f"{'g2':>13}"
        f"{'nodes':>8}"
        f"{'x_node_1':>14}"
        f"{'x_node_2':>14}"
    )

    for r in rows:

        if abs(r["gamma_squared"]) < TOL:

            print(
                f"{r['delta']:8.2f}"
                f"{r['root_order']:6d}"
                f"{r['q']:14.8f}"
                f"{r['epsilon']:14.8f}"
                f"{r['g1']:13.6f}"
                f"{r['g2']:13.6f}"
                f"{r['nodes']:8d}"
                f"{r['x_node_1']:14.8f}"
                f"{r['x_node_2']:14.8f}"
            )


# ============================================================
# 8. FIGURES
# ============================================================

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


def figure_wavefunctions(rows):

    selected = [
        r for r in rows
        if r["delta"] == 4
        and abs(r["gamma_squared"]) < TOL
    ]

    x = np.linspace(1, 6, 5000)

    fig, axes = plt.subplots(
        1, 2, figsize=(12, 5.4)
    )

    for r in selected:

        s = r["s"]
        q = r["q"]
        g1 = r["g1"]
        g2 = r["g2"]
        norm = r["normalization_scaled"]
        nodes = r["nodes"]

        R = radial(
            x, s, q, g1, g2
        )/np.sqrt(norm)

        if R[0] < 0:
            R = -R

        P = probability(
            x, s, q, g1, g2, norm
        )

        color = COLORS[nodes]

        label = (
            rf"$q={q:.4f}$"
            +f", nodes={nodes}"
        )

        axes[0].plot(
            x, R,
            color=color,
            lw=2,
            label=label,
        )

        axes[1].plot(
            x, P,
            color=color,
            lw=2,
        )

        for node in physical_nodes(g1, g2):

            for ax in axes:

                ax.scatter(
                    node, 0,
                    color=color,
                    s=30,
                    zorder=5,
                )

    axes[0].axhline(
        0, color="0.4", lw=0.8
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
            alpha=0.13,
        )

        ax.axvline(
            1,
            color="0.4",
            ls="--",
        )

        ax.set_xlim(0.8, 6)

        ax.set_xlabel(
            r"$x=\rho/|\beta|$"
        )

        ax.grid(alpha=0.18)

    handles, labels = (
        axes[0].get_legend_handles_labels()
    )

    fig.subplots_adjust(
        left=0.09,
        right=0.98,
        bottom=0.14,
        top=0.74,
        wspace=0.30,
    )

    fig.suptitle(
        r"$n=2,\ \delta=4,\ \gamma=0$:"
        r" distinct tuned Hamiltonians",
        y=0.98,
    )

    fig.legend(
        handles, labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.91),
        ncol=3,
        frameon=False,
        fontsize=10,
    )

    save_figure(
        fig,
        "fig08_n2_radial_solutions",
    )


def figure_branches():

    fig, axes = plt.subplots(
        1, 2, figsize=(12, 5.4)
    )

    for ax, delta in zip(axes, [0.25, 4]):

        s = s_parameter(delta)

        ratio_max = 9+16/s+0.5

        ratios = np.linspace(
            0, ratio_max, 1200
        )

        values = {
            0: [], 1: [], 2: []
        }

        for ratio in ratios:

            G = ratio*s

            found = {
                0: [], 1: [], 2: []
            }

            for q in positive_roots(s, G):

                _, _, g1, g2, _ = (
                    polynomial_coefficients(
                        s, G, q
                    )
                )

                nodes = len(
                    physical_nodes(g1, g2)
                )

                found[nodes].append(q)

            for n in [0, 1, 2]:

                values[n].append(
                    found[n][0]
                    if len(found[n]) == 1
                    else np.nan
                )

        for n in [0, 1, 2]:

            ax.plot(
                ratios,
                values[n],
                color=COLORS[n],
                lw=2.2,
                label=f"{n} nodes",
            )

        for threshold in [
            1, 5+4/s, 9+16/s
        ]:

            ax.axvline(
                threshold,
                color="0.5",
                ls=":",
                lw=1,
            )

        ax.set_title(
            rf"$\delta={delta:g}$"
        )

        ax.set_xlabel(r"$\gamma^2/s$")
        ax.set_ylabel(r"$q$")

        ax.set_ylim(bottom=0)
        ax.grid(alpha=0.18)

    handles, labels = (
        axes[0].get_legend_handles_labels()
    )

    fig.subplots_adjust(
        left=0.09,
        right=0.98,
        bottom=0.14,
        top=0.76,
        wspace=0.30,
    )

    fig.suptitle(
        "Second-degree polynomial solutions",
        y=0.98,
    )

    fig.legend(
        handles, labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.91),
        frameon=False,
        ncol=3,
    )

    save_figure(
        fig,
        "fig09_n2_confinement_branches",
    )


# ============================================================
# MAIN
# ============================================================

if __name__ == "__main__":

    symbolic_audit()

    rows = numerical_audit()

    representative_table(rows)

    print()
    print("=" * 76)
    print("E07 SUMMARY")
    print("=" * 76)

    print("Total checks:", len(CHECKS))
    print("Passed:      ", sum(CHECKS))
    print("Failed:      ", len(CHECKS)-sum(CHECKS))

    print(
        "STATUS:",
        "PASS" if all(CHECKS) else "FAIL",
    )

    print("=" * 76)

    if not all(CHECKS):
        raise SystemExit(1)

    plt.rcParams.update({

        "font.size": 11,
        "mathtext.fontset": "stix",
        "font.family": "DejaVu Sans",
        "pdf.fonttype": 42,

    })

    figure_wavefunctions(rows)
    figure_branches()

