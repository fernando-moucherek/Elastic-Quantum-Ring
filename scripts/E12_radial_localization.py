#!/usr/bin/env python3
"""
E12 - Radial localization and spatial observables.

Project: Elastic Quantum Ring
Manuscript: axioms-4742896
"""

from pathlib import Path
import sys
import csv

import numpy as np
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt

from numpy.polynomial.legendre import leggauss
from scipy.integrate import cumulative_trapezoid
from scipy.optimize import minimize_scalar


ROOT = Path(__file__).resolve().parents[1]

sys.path.insert(0, str(ROOT))

from src.spectral_solver import (
    solve_spectrum,
    count_nodes,
)

TAB = ROOT / "results" / "tables"
FIG = ROOT / "results" / "figures"

TAB.mkdir(parents=True, exist_ok=True)
FIG.mkdir(parents=True, exist_ok=True)

N_SCAN = 2400
N_FINAL = 4800
N_STATES = 3

CHECKS = []
AUDIT = []

COLORS = [
    "#0072B2",
    "#D55E00",
    "#009E73",
]


# ============================================================
# UTILITIES
# ============================================================

def section(title):

    print()
    print("=" * 90)
    print(title)
    print("=" * 90)


def check(name, condition):

    passed = bool(condition)

    CHECKS.append(passed)

    AUDIT.append({

        "test": name,

        "status":
            "PASS" if passed else "FAIL",

    })

    if not passed:
        print("FAIL:", name)

    return passed


def save_csv(filename, rows):

    path = TAB / filename

    with path.open("w", newline="") as f:

        writer = csv.DictWriter(

            f,

            fieldnames=list(rows[0]),

        )

        writer.writeheader()
        writer.writerows(rows)

    print("CSV:", path)


def domain(delta, q, G):

    return max(

        12.0,

        np.sqrt(80.0/q),

        4*(delta/q**2)**0.25,

        4*(G/q**2)**0.25,

    )


def solve(delta, q, G, N=N_SCAN, X=None):

    if X is None:

        X = domain(delta, q, G)

    return solve_spectrum(

        delta=delta,

        q=q,

        gamma_squared=G,

        n_states=N_STATES,

        n_elements=N,

        x_max=X,

        boundary="neumann",

        quadrature_order=8,

        tol=1e-11,

    )


# ============================================================
# QUADRATURE OF PIECEWISE-LINEAR FEM WAVEFUNCTION
# ============================================================

def integrate_observables(result, nr):

    u = result.u
    R = result.wavefunctions[nr]

    points, weights = leggauss(12)

    h = np.diff(u)

    uq = (

        (u[:-1]+u[1:])[:, None]/2

        +h[:, None]*points[None, :]/2

    )

    xq = np.cosh(uq)
    pq = np.sinh(uq)

    Rq = (

        R[:-1, None]*(1-points)/2

        +R[1:, None]*(1+points)/2

    )

    du = (

        h[:, None]/2

        *weights[None, :]

    )

    density_u = pq**2*Rq**2

    norm = np.sum(
        du*density_u
    )

    def expect(f):

        return np.sum(
            du*density_u*f
        )/norm

    mean_x = expect(xq)

    mean_x2 = expect(xq**2)

    variance = (
        mean_x2-mean_x**2
    )

    sigma = np.sqrt(
        max(variance, 0.0)
    )

    # IPR_x = integral P(x)^2 dx
    #
    # P(x) = sinh(u)*R(u)^2
    # dx = sinh(u) du

    ipr = np.sum(

        du*pq**3*Rq**4

    )/norm**2

    # Exact partial-element quadrature
    # for probability x in [1, 1.5].

    u_core = np.arccosh(1.5)

    left = u[:-1]

    right = np.minimum(
        u[1:], u_core
    )

    active = right > left

    left_c = left[active]
    right_c = right[active]

    hc = right_c-left_c

    uc = (

        (left_c+right_c)[:, None]/2

        +hc[:, None]*points[None, :]/2

    )

    Rc = np.interp(
        uc.ravel(), u, R
    ).reshape(uc.shape)

    p_core = np.sum(

        hc[:, None]/2

        *weights[None, :]

        *np.sinh(uc)**2

        *Rc**2

    )/norm

    # Densely evaluate the piecewise-linear
    # interpolant for cumulative probabilities.

    ud = np.linspace(

        0.0,

        u[-1],

        max(20001, 8*len(u)),

    )

    xd = np.cosh(ud)

    Rd = np.interp(
        ud, u, R
    )

    density_ud = (

        np.sinh(ud)**2

        *Rd**2

    )/norm

    cdf = cumulative_trapezoid(

        density_ud,

        ud,

        initial=0,

    )

    cdf_error = abs(
        cdf[-1]-1.0
    )

    cdf /= cdf[-1]

    x10, x50, x90 = np.interp(

        [0.1, 0.5, 0.9],

        cdf,

        xd,

    )

    # Global probability maximum:
    # locate grid candidates, then refine each.

    Px = (

        np.sinh(ud)

        *Rd**2

    )/norm

    maxima = np.where(

        (Px[1:-1] >= Px[:-2])

        & (Px[1:-1] >= Px[2:])

        & (Px[1:-1] > 1e-10*np.max(Px))

    )[0]+1

    candidates = []

    def probability_u_coordinate(value):

        wave = np.interp(
            value, u, R
        )

        return (

            np.sinh(value)

            *wave**2

            /norm

        )

    for i in maxima:

        maximum = minimize_scalar(

            lambda value:
                -probability_u_coordinate(value),

            bounds=(ud[i-1], ud[i+1]),

            method="bounded",

            options={"xatol": 1e-12},

        )

        candidates.append((

            -maximum.fun,

            np.cosh(maximum.x),

        ))

    if not candidates:

        raise RuntimeError(
            "No probability maximum found"
        )

    Pmax, x_peak = max(candidates)

    return {

        "norm": norm,

        "mean_x": mean_x,

        "mean_x2": mean_x2,

        "variance_x": variance,

        "sigma_x": sigma,

        "x_peak": x_peak,

        "peak_density": Pmax,

        "near_core_probability": p_core,

        "x10": x10,

        "x50": x50,

        "x90": x90,

        "central_width_80":
            x90-x10,

        "ipr_x": ipr,

        "effective_width":
            1/ipr,

        "cdf_normalization_error":
            cdf_error,

        "probability_maxima":
            len(maxima),

    }


# ============================================================
# SPECTRUM AND OBSERVABLE AUDIT
# ============================================================

def calculate(delta, q, G, N=N_SCAN, X=None):

    result = solve(
        delta, q, G, N, X
    )

    rows = []

    for nr in range(N_STATES):

        obs = integrate_observables(
            result, nr
        )

        name = (

            f"delta={delta:.5g} "

            f"q={q:.5g} "

            f"G={G:.5g} "

            f"N={N} nr={nr}"

        )

        tests = {

            "normalization":
                abs(obs["norm"]-1) < 1e-9,

            "positive variance":
                obs["variance_x"] > 0,

            "physical mean":
                obs["mean_x"] > 1,

            "physical peak":
                obs["x_peak"] > 1,

            "core probability":
                0 <= obs["near_core_probability"] <= 1,

            "quantile ordering":

                1 < obs["x10"]
                < obs["x50"]
                < obs["x90"]
                < result.x_max,

            "positive IPR":
                obs["ipr_x"] > 0,

            "CDF consistency":

                obs["cdf_normalization_error"]
                < 1e-6,

            "radial nodes":
                count_nodes(result, nr) == nr,

            "matrix residual":

                result.residuals[nr]
                < 1e-7,

        }

        for label, condition in tests.items():

            check(
                name+" "+label,
                condition,
            )

        rows.append({

            "delta": delta,

            "q": q,

            "gamma_squared": G,

            "radial_index": nr,

            "epsilon":
                result.energies[nr],

            **obs,

            "N": N,

            "x_max":
                result.x_max,

            "status":
                "PASS" if all(tests.values())
                else "FAIL",

        })

    return rows, result


# ============================================================
# E12A - LOCALIZATION VERSUS CONFINEMENT
# ============================================================

def experiment_A():

    section(
        "E12A - LOCALIZATION VERSUS CONFINEMENT"
    )

    rows = []

    for delta in [0.25, 4.0, 9.0]:

        for q in np.geomspace(
            0.3, 5.0, 41
        ):

            data, _ = calculate(
                delta, q, 0.0
            )

            rows.extend(data)

        print("Completed delta =", delta)

    save_csv(
        "E12A_confinement_localization.csv",
        rows,
    )

    return rows


# ============================================================
# E12B - LOCALIZATION VERSUS DELTA
# ============================================================

def experiment_B():

    section(
        "E12B - LOCALIZATION VERSUS DELTA"
    )

    rows = []

    for q in [0.5, 1.0, 2.0]:

        for delta in np.linspace(
            0, 25, 51
        ):

            data, _ = calculate(
                delta, q, 0.0
            )

            rows.extend(data)

        print("Completed q =", q)

    save_csv(
        "E12B_delta_localization.csv",
        rows,
    )

    return rows


# ============================================================
# E12C - ANGULAR LOCALIZATION
# ============================================================

def experiment_C():

    section(
        "E12C - ANGULAR LOCALIZATION"
    )

    rows = []

    for delta in [0.25, 4.0, 9.0]:

        for G in np.linspace(
            0, 60, 61
        ):

            data, _ = calculate(
                delta, 1.0, G
            )

            rows.extend(data)

        print("Completed delta =", delta)

    save_csv(
        "E12C_angular_localization.csv",
        rows,
    )

    return rows


# ============================================================
# E12D - CONVERGENCE OF SPATIAL OBSERVABLES
# ============================================================

def experiment_D():

    section(
        "E12D - SPATIAL OBSERVABLE CONVERGENCE"
    )

    cases = [

        (0.25, 1.0, 0.0),

        (4.0, 1.0, 0.0),

        (9.0, 1.0, 0.0),

        (4.0, 0.3, 0.0),

        (4.0, 5.0, 0.0),

        (4.0, 1.0, 16.0),

        (4.0, 1.0, 60.0),

        (25.0, 0.5, 0.0),

    ]

    fields = [

        "mean_x",

        "sigma_x",

        "near_core_probability",

        "x50",

        "x90",

        "ipr_x",

    ]

    rows = []

    for index, (delta, q, G) in enumerate(
        cases, start=1
    ):

        X = domain(delta, q, G)

        coarse, _ = calculate(

            delta, q, G,

            N=N_SCAN,

            X=X,

        )

        fine, _ = calculate(

            delta, q, G,

            N=N_FINAL,

            X=X,

        )

        for nr in range(N_STATES):

            for field in fields:

                a = coarse[nr][field]
                b = fine[nr][field]

                error = abs(a-b)/max(
                    abs(b), 1.0
                )

                passed = check(

                    f"D{index} nr={nr} {field}",

                    error < 1e-4,

                )

                rows.append({

                    "case": index,

                    "delta": delta,

                    "q": q,

                    "gamma_squared": G,

                    "radial_index": nr,

                    "observable": field,

                    "value_2400": a,

                    "value_4800": b,

                    "scaled_difference":
                        error,

                    "status":

                        "PASS" if passed
                        else "FAIL",

                })

            # Peak position has an additional
            # interpolation uncertainty.
            # A global maximum can switch lobes.

            peak_error = abs(

                coarse[nr]["x_peak"]

                -fine[nr]["x_peak"]

            )

            rows.append({

                "case": index,

                "delta": delta,

                "q": q,

                "gamma_squared": G,

                "radial_index": nr,

                "observable": "x_peak",

                "value_2400":
                    coarse[nr]["x_peak"],

                "value_4800":
                    fine[nr]["x_peak"],

                "scaled_difference":
                    peak_error,

                "status": "DIAGNOSTIC",

            })

        print(

            f"Case D{index}: "

            f"delta={delta:g}, "

            f"q={q:g}, G={G:g}"

        )

    save_csv(
        "E12D_observable_convergence.csv",
        rows,
    )

    return rows


# ============================================================
# E12E - ANGULAR DELOCALIZATION FROM INNER CORE
# ============================================================

def experiment_E():

    section(
        "E12E - ANGULAR REDISTRIBUTION"
    )

    rows = []

    for G in [
        0.0, 1.0, 4.0,
        16.0, 36.0, 60.0,
    ]:

        data, _ = calculate(

            4.0, 1.0, G,

            N=N_FINAL,

        )

        rows.extend(data)

    print()

    print(

        f"{'G':>8}"

        f"{'nr':>5}"

        f"{'Energy':>13}"

        f"{'Mean x':>12}"

        f"{'Sigma x':>12}"

        f"{'Pcore':>14}"

        f"{'Peak x':>12}"

    )

    for r in rows:

        print(

            f"{r['gamma_squared']:8.2f}"

            f"{r['radial_index']:5d}"

            f"{r['epsilon']:13.7f}"

            f"{r['mean_x']:12.7f}"

            f"{r['sigma_x']:12.7f}"

            f"{r['near_core_probability']:14.7e}"

            f"{r['x_peak']:12.7f}"

        )

    save_csv(
        "E12E_angular_redistribution.csv",
        rows,
    )

    return rows


# ============================================================
# FIGURES
# ============================================================

def save_figure(fig, name):

    for ext in ["pdf", "png"]:

        path = FIG/f"{name}.{ext}"

        fig.savefig(

            path,

            dpi=400,

            bbox_inches="tight",

            pad_inches=0.12,

        )

        print(path)

    plt.close(fig)


def plot_localization(

    rows,

    group_parameter,

    groups,

    x_parameter,

    xlabel,

    title,

    filename,

    logx=False,

):

    metrics = [

        ("mean_x", r"$\langle x\rangle$"),

        ("sigma_x", r"$\sigma_x$"),

        ("near_core_probability",
         r"$P_{\rm core}$"),

        ("ipr_x", r"$\mathrm{IPR}_x$"),

    ]

    fig, axes = plt.subplots(

        2, 2,

        figsize=(10.5, 8.2),

    )

    # Focus on radial ground states.
    # Excited-state data are retained in CSV.

    for ax, (metric, ylabel) in zip(
        axes.flat, metrics
    ):

        for group, color in zip(
            groups, COLORS
        ):

            selected = [

                r for r in rows

                if np.isclose(
                    r[group_parameter],
                    group,
                )

                and r["radial_index"] == 0

            ]

            selected.sort(

                key=lambda r:
                    r[x_parameter]

            )

            symbol = (

                r"\delta"

                if group_parameter == "delta"

                else "q"

            )

            ax.plot(

                [
                    r[x_parameter]
                    for r in selected
                ],

                [
                    r[metric]
                    for r in selected
                ],

                lw=2.0,

                color=color,

                label=rf"${symbol}={group:g}$",

            )

        if logx:

            ax.set_xscale("log")

        ax.set_xlabel(xlabel)

        ax.set_ylabel(ylabel)

        ax.grid(alpha=0.18)

    handles, labels = (

        axes[0, 0].get_legend_handles_labels()

    )

    fig.subplots_adjust(

        left=0.11,

        right=0.98,

        bottom=0.09,

        top=0.84,

        wspace=0.30,

        hspace=0.35,

    )

    fig.suptitle(

        title,

        y=0.98,

    )

    fig.legend(

        handles,

        labels,

        loc="upper center",

        bbox_to_anchor=(0.5, 0.935),

        ncol=3,

        frameon=False,

    )

    save_figure(fig, filename)


def plot_angular_profiles():

    fig, axes = plt.subplots(

        1, 3,

        figsize=(13.5, 4.9),

    )

    x = np.linspace(1, 8, 5000)

    for G, color in zip(
        [0, 16, 60], COLORS
    ):

        result = solve(

            4.0, 1.0, G,

            N=N_FINAL,

        )

        for nr, ax in enumerate(axes):

            u = np.arccosh(x)

            R = np.interp(

                u,

                result.u,

                result.wavefunctions[nr],

            )

            P = np.sqrt(
                x*x-1
            )*R**2

            ax.plot(

                x, P,

                color=color,

                lw=2.0,

                label=rf"$\gamma^2={G}$",

            )

            ax.axvline(

                1.0,

                color="0.4",

                ls="--",

                lw=0.7,

            )

            ax.set_xlim(0.8, 8)

            ax.set_title(

                rf"$n_r={nr}$"

            )

            ax.set_xlabel(
                r"$x=\rho/|\beta|$"
            )

            ax.set_ylabel(
                r"$\mathcal{P}(x)$"
            )

            ax.grid(alpha=0.15)

    for ax in axes:

        ax.axvspan(

            0.8, 1.0,

            color="gray",

            alpha=0.12,

        )

        ax.axvspan(

            1.0, 1.5,

            color="#009E73",

            alpha=0.07,

        )

    handles, labels = (

        axes[0].get_legend_handles_labels()

    )

    fig.subplots_adjust(

        left=0.08,

        right=0.98,

        bottom=0.15,

        top=0.76,

        wspace=0.32,

    )

    fig.suptitle(

        r"Angular redistribution: "

        r"$\delta=4,\ q=1$",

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

        "fig23_angular_probability_redistribution",

    )


# ============================================================
# MAIN
# ============================================================

if __name__ == "__main__":

    plt.rcParams.update({

        "font.size": 11,

        "mathtext.fontset": "stix",

        "font.family": "DejaVu Sans",

        "pdf.fonttype": 42,

    })

    A = experiment_A()

    B = experiment_B()

    C = experiment_C()

    D = experiment_D()

    E = experiment_E()

    save_csv(

        "E12_summary_checks.csv",

        AUDIT,

    )

    section("E12 SUMMARY")

    print(

        "Confinement configurations:",

        len(A)//N_STATES,

    )

    print(

        "Delta configurations:",

        len(B)//N_STATES,

    )

    print(

        "Angular configurations:",

        len(C)//N_STATES,

    )

    print(

        "Localization records:",

        len(A)+len(B)+len(C)+len(E),

    )

    print(

        "Maximum observable difference:",

        max(

            r["scaled_difference"]

            for r in D

            if r["observable"] != "x_peak"

        ),

    )

    print(

        "Maximum peak-position difference:",

        max(

            r["scaled_difference"]

            for r in D

            if r["observable"] == "x_peak"

        ),

    )

    print("Total checks:", len(CHECKS))

    print("Passed:", sum(CHECKS))

    print("Failed:", len(CHECKS)-sum(CHECKS))

    print(

        "STATUS:",

        "PASS" if all(CHECKS)
        else "FAIL",

    )

    print("=" * 90)

    if not all(CHECKS):

        raise SystemExit(1)

    plot_localization(

        A, "delta",

        [0.25, 4.0, 9.0],

        "q", r"$q$",

        "Radial localization versus confinement",

        "fig20_confinement_localization",

        logx=True,

    )

    plot_localization(

        B, "q",

        [0.5, 1.0, 2.0],

        "delta", r"$\delta$",

        "Localization versus inverse-square parameter",

        "fig21_delta_localization",

    )

    plot_localization(

        C, "delta",

        [0.25, 4.0, 9.0],

        "gamma_squared", r"$\gamma^2$",

        "Angular dependence of radial localization",

        "fig22_angular_localization",

    )

    plot_angular_profiles()

