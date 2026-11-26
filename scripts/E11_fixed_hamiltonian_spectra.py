#!/usr/bin/env python3
"""
E11 - Systematic fixed-Hamiltonian spectra.

Project: Elastic Quantum Ring
Manuscript: axioms-4742896

E11A: confinement dependence
E11B: inverse-square dependence
E11C: angular dependence
E11D: beyond polynomial admissibility
E11E: Hellmann-Feynman verification
"""

from pathlib import Path
import sys
import csv

import numpy as np
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt

from numpy.polynomial.legendre import leggauss


ROOT = Path(__file__).resolve().parents[1]

sys.path.insert(0, str(ROOT))

from src.spectral_solver import (
    solve_spectrum,
    count_nodes,
)

FIG_DIR = ROOT / "results" / "figures"
TAB_DIR = ROOT / "results" / "tables"

FIG_DIR.mkdir(parents=True, exist_ok=True)
TAB_DIR.mkdir(parents=True, exist_ok=True)

N_SCAN = 2400
N_FINAL = 4800
N_STATES = 5

QUADRATURE = 8

CHECKS = []
SUMMARY = []

COLORS = [
    "#0072B2",
    "#D55E00",
    "#009E73",
    "#CC79A7",
    "#56B4E9",
]


# ============================================================
# GENERAL UTILITIES
# ============================================================

def section(title):

    print()
    print("=" * 90)
    print(title)
    print("=" * 90)


def check(name, condition):

    passed = bool(condition)

    CHECKS.append(passed)

    SUMMARY.append({
        "test": name,
        "status": "PASS" if passed else "FAIL",
    })

    if not passed:

        print("FAIL:", name)

    return passed


def save_csv(filename, rows):

    path = TAB_DIR / filename

    with path.open("w", newline="") as f:

        writer = csv.DictWriter(
            f,
            fieldnames=list(rows[0].keys()),
        )

        writer.writeheader()
        writer.writerows(rows)

    print("CSV:", path)


def s_parameter(delta):

    return (
        1+np.sqrt(1+4*delta)
    )/2


def domain_for_parameters(delta, q, G):

    # Conservative domain including the
    # characteristic confinement length.

    return max(

        12.0,

        np.sqrt(80.0/q),

        4.0*(delta/q**2)**0.25,

        4.0*(G/q**2)**0.25,

    )


def solve(
    delta,
    q,
    G,
    N=N_SCAN,
    X=None,
):

    if X is None:

        X = domain_for_parameters(
            delta, q, G
        )

    return solve_spectrum(

        delta=delta,
        q=q,
        gamma_squared=G,

        n_states=N_STATES,
        n_elements=N,

        x_max=X,

        boundary="neumann",

        quadrature_order=QUADRATURE,

        tol=1e-11,

    )


# ============================================================
# INDEPENDENT INTEGRATION OF OBSERVABLES
# ============================================================

def radial_observables(result):

    u = result.u

    h = np.diff(u)

    points, weights = leggauss(10)

    uq = (

        (u[:-1]+u[1:])[:, None]/2

        +h[:, None]*points[None, :]/2

    )

    xq = np.cosh(uq)

    sinh2 = np.sinh(uq)**2

    du_weights = (

        h[:, None]/2

        *weights[None, :]

    )

    N0 = (1-points)/2
    N1 = (1+points)/2

    rows = []

    for nr in range(N_STATES):

        R = result.wavefunctions[nr]

        Rq = (

            R[:-1, None]*N0

            +R[1:, None]*N1

        )

        density_u = Rq**2*sinh2

        norm = np.sum(
            du_weights*density_u
        )

        def expectation(f):

            return np.sum(

                du_weights
                *density_u*f

            )/norm

        mean_x = expectation(xq)
        mean_x2 = expectation(xq**2)

        mean_inv_x2 = expectation(
            1/xq**2
        )

        # The weight cancels the apparent
        # singularity of 1/(x^2-1).

        mean_angular = np.sum(

            du_weights*Rq**2

        )/norm

        variance = mean_x2-mean_x**2

        rows.append({

            "norm": norm,

            "mean_x": mean_x,

            "mean_x2": mean_x2,

            "sigma_x":
                np.sqrt(max(variance, 0)),

            "mean_inverse_x2":
                mean_inv_x2,

            "mean_angular_operator":
                mean_angular,

        })

    return rows


# ============================================================
# VALIDATE EACH SPECTRUM
# ============================================================

def audit_spectrum(result, label):

    energies = result.energies

    nodes = [

        count_nodes(result, nr)

        for nr in range(N_STATES)

    ]

    check(

        f"{label}: finite positive eigenvalues",

        np.all(np.isfinite(energies))
        and np.all(energies > 0),

    )

    check(

        f"{label}: spectral ordering",

        np.all(np.diff(energies) > 0),

    )

    check(

        f"{label}: node sequence",

        nodes == list(range(N_STATES)),

    )

    check(

        f"{label}: matrix residual",

        np.max(result.residuals) < 1e-7,

    )

    check(

        f"{label}: orthogonality",

        result.orthogonality_error < 1e-9,

    )


def spectrum_rows(
    result,
    experiment,
    varied_parameter,
    varied_value,
):

    obs = radial_observables(result)

    rows = []

    for nr in range(N_STATES):

        o = obs[nr]

        check(

            f"{experiment} {varied_value} "
            f"nr={nr}: normalization",

            abs(o["norm"]-1) < 1e-9,

        )

        rows.append({

            "experiment": experiment,

            "varied_parameter":
                varied_parameter,

            "varied_value":
                varied_value,

            "delta": result.delta,
            "q": result.q,

            "gamma_squared":
                result.gamma_squared,

            "radial_index": nr,

            "epsilon":
                result.energies[nr],

            "next_spacing":

                result.energies[nr+1]
                -result.energies[nr]

                if nr < N_STATES-1
                else np.nan,

            "nodes":
                count_nodes(result, nr),

            **o,

            "matrix_residual":
                result.residuals[nr],

            "orthogonality_error":
                result.orthogonality_error,

            "N": result.n_elements,

            "x_max": result.x_max,

        })

    return rows


# ============================================================
# E11A - DEPENDENCE ON CONFINEMENT q
# ============================================================

def experiment_A():

    section("E11A - CONFINEMENT DEPENDENCE")

    rows = []

    q_grid = np.geomspace(
        0.3, 5.0, 45
    )

    for delta in [0.25, 4.0, 9.0]:

        for q in q_grid:

            result = solve(
                delta, q, 0.0
            )

            label = (
                f"A delta={delta} q={q:.6f}"
            )

            audit_spectrum(
                result, label
            )

            rows.extend(

                spectrum_rows(
                    result, "A", "q", q
                )

            )

        print(
            f"delta={delta:g}: "
            f"{len(q_grid)} configurations"
        )

    save_csv(

        "E11A_confinement_scan.csv",

        rows,

    )

    return rows


# ============================================================
# E11B - DEPENDENCE ON DELTA
# ============================================================

def experiment_B():

    section("E11B - INVERSE-SQUARE DEPENDENCE")

    rows = []

    delta_grid = np.linspace(
        0, 25, 61
    )

    for q in [0.5, 1.0, 2.0]:

        for delta in delta_grid:

            result = solve(
                delta, q, 0.0
            )

            label = (
                f"B q={q} delta={delta:.6f}"
            )

            audit_spectrum(
                result, label
            )

            rows.extend(

                spectrum_rows(
                    result, "B",
                    "delta", delta,
                )

            )

        print(
            f"q={q:g}: "
            f"{len(delta_grid)} configurations"
        )

    save_csv(

        "E11B_delta_scan.csv",

        rows,

    )

    return rows


# ============================================================
# E11C - ANGULAR DEPENDENCE
# ============================================================

def experiment_C():

    section("E11C - ANGULAR DEPENDENCE")

    rows = []

    G_grid = np.linspace(
        0, 60, 81
    )

    for delta in [0.25, 4.0, 9.0]:

        energies = []

        for G in G_grid:

            result = solve(
                delta, 1.0, G
            )

            label = (
                f"C delta={delta} G={G:.6f}"
            )

            audit_spectrum(
                result, label
            )

            energies.append(
                result.energies.copy()
            )

            rows.extend(

                spectrum_rows(
                    result, "C",
                    "gamma_squared", G,
                )

            )

        energies = np.asarray(
            energies
        )

        monotonic = np.all(

            np.diff(
                energies,
                axis=0,
            ) > 0

        )

        check(

            f"C delta={delta}: "
            "strict angular monotonicity",

            monotonic,

        )

        print(

            f"delta={delta:g}: "
            f"angular monotonicity="
            f"{'PASS' if monotonic else 'FAIL'}"

        )

    save_csv(

        "E11C_angular_scan.csv",

        rows,

    )

    return rows


# ============================================================
# E11D - BEYOND THE POLYNOMIAL THRESHOLDS
# ============================================================

def experiment_D():

    section(
        "E11D - BEYOND POLYNOMIAL ADMISSIBILITY"
    )

    rows = []

    for delta in [0.25, 4.0, 9.0]:

        s = s_parameter(delta)

        G0 = s
        G1 = 5*s+4
        G2 = 9*s+16

        G_values = [

            G0+0.5,

            G1+0.5,

            G2+0.5,

            1.5*G2,

        ]

        for G in G_values:

            for q in [0.5, 1.0, 2.0]:

                X = domain_for_parameters(
                    delta, q, G
                )

                coarse = solve(

                    delta, q, G,

                    N=N_SCAN,

                    X=X,

                )

                fine = solve(

                    delta, q, G,

                    N=N_FINAL,

                    X=X,

                )

                # Expanded domain with
                # approximately fixed u spacing.

                X_large = 1.25*X

                N_large = round(

                    N_FINAL

                    *np.arccosh(X_large)

                    /np.arccosh(X)

                )

                extended = solve(

                    delta, q, G,

                    N=N_large,

                    X=X_large,

                )

                label = (

                    f"D delta={delta} "
                    f"q={q} G={G:.6f}"

                )

                audit_spectrum(
                    fine, label
                )

                ref = (

                    4*fine.energies

                    -coarse.energies

                )/3

                mesh_errors = abs(

                    fine.energies-ref

                )/abs(ref)

                domain_errors = abs(

                    extended.energies

                    -fine.energies

                )/abs(fine.energies)

                check(

                    label+" mesh accuracy",

                    np.max(mesh_errors) < 1e-5,

                )

                check(

                    label+" domain stability",

                    np.max(domain_errors) < 1e-6,

                )

                for nr in range(N_STATES):

                    rows.append({

                        "delta": delta,
                        "q": q,

                        "gamma_squared": G,

                        "G_threshold_n0": G0,
                        "G_threshold_n1": G1,
                        "G_threshold_n2": G2,

                        "beyond_n0": G > G0,
                        "beyond_n1": G > G1,
                        "beyond_n2": G > G2,

                        "radial_index": nr,

                        "epsilon_2400":

                            coarse.energies[nr],

                        "epsilon_4800":

                            fine.energies[nr],

                        "epsilon_richardson":

                            ref[nr],

                        "estimated_mesh_error":

                            mesh_errors[nr],

                        "relative_domain_error":

                            domain_errors[nr],

                        "nodes":

                            count_nodes(fine, nr),

                    })

                print(

                    f"delta={delta:g} "
                    f"q={q:g} "
                    f"G={G:.6f} "

                    f"ground={ref[0]:.8f} "

                    f"beyond_n2={G > G2}"

                )

    save_csv(

        "E11D_beyond_polynomial.csv",

        rows,

    )

    return rows


# ============================================================
# E11E - HELLMANN-FEYNMAN VERIFICATION
# ============================================================

def experiment_E():

    section(
        "E11E - HELLMANN-FEYNMAN VERIFICATION"
    )

    rows = []

    cases = [

        (0.25, 1.0, 1.0),

        (4.0, 1.0, 1.0),

        (9.0, 1.0, 4.0),

        (4.0, 0.5, 16.0),

        (4.0, 2.0, 16.0),

        (9.0, 1.0, 50.0),

    ]

    for case_id, (delta, q, G) in enumerate(
        cases, start=1
    ):

        X = 1.1*domain_for_parameters(
            delta, q, G
        )

        central = solve(

            delta, q, G,

            N=N_FINAL,

            X=X,

        )

        obs = radial_observables(
            central
        )

        parameters = np.array([
            delta, q, G
        ])

        for index, parameter in enumerate(

            ["delta", "q", "G"]

        ):

            step = (

                1e-4

                *max(
                    abs(parameters[index]),
                    1.0,
                )

            )

            # All selected central values
            # permit symmetric perturbations.

            upper = parameters.copy()
            lower = parameters.copy()

            upper[index] += step
            lower[index] -= step

            upper_half = parameters.copy()
            lower_half = parameters.copy()

            upper_half[index] += step/2
            lower_half[index] -= step/2

            plus = solve(

                *upper,

                N=N_FINAL,

                X=X,

            )

            minus = solve(

                *lower,

                N=N_FINAL,

                X=X,

            )

            plus_half = solve(

                *upper_half,

                N=N_FINAL,

                X=X,

            )

            minus_half = solve(

                *lower_half,

                N=N_FINAL,

                X=X,

            )

            derivative_h = (

                plus.energies-minus.energies

            )/(2*step)

            derivative_half = (

                plus_half.energies

                -minus_half.energies

            )/step

            derivative_fd = (

                4*derivative_half

                -derivative_h

            )/3

            for nr in range(N_STATES):

                o = obs[nr]

                if parameter == "G":

                    derivative_hf = (

                        o["mean_angular_operator"]

                    )

                elif parameter == "q":

                    derivative_hf = (

                        2*q*o["mean_x2"]

                        -2*np.sqrt(delta)

                    )

                else:

                    derivative_hf = (

                        o["mean_inverse_x2"]

                        -q/np.sqrt(delta)

                    )

                difference = abs(

                    derivative_fd[nr]

                    -derivative_hf

                )

                # Mixed absolute-relative
                # criterion also valid near zero.

                scale = max(

                    1.0,

                    abs(derivative_hf),

                )

                error = difference/scale

                fd_stability = abs(

                    derivative_half[nr]

                    -derivative_h[nr]

                )/scale

                label = (

                    f"E case={case_id} "

                    f"{parameter} nr={nr}"

                )

                passed = check(

                    label+" HF agreement",

                    error < 1e-5,

                )

                stable = check(

                    label+" derivative stability",

                    fd_stability < 1e-5,

                )

                if parameter == "G":

                    check(

                        label+" positive derivative",

                        derivative_hf > 0
                        and derivative_fd[nr] > 0,

                    )

                rows.append({

                    "case": case_id,

                    "delta": delta,
                    "q": q,
                    "gamma_squared": G,

                    "radial_index": nr,

                    "parameter": parameter,

                    "derivative_FD":

                        derivative_fd[nr],

                    "derivative_HF":

                        derivative_hf,

                    "absolute_error":

                        difference,

                    "scaled_error":

                        error,

                    "fd_stability":

                        fd_stability,

                    "status":

                        "PASS"

                        if passed and stable

                        else "FAIL",

                })

    save_csv(

        "E11E_hellmann_feynman.csv",

        rows,

    )

    print(

        "Maximum Hellmann-Feynman error:",

        max(
            r["scaled_error"]
            for r in rows
        ),

    )

    print(

        "Maximum derivative instability:",

        max(
            r["fd_stability"]
            for r in rows
        ),

    )

    return rows


# ============================================================
# FIGURES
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


def plot_scan(
    rows,
    group_parameter,
    groups,
    x_parameter,
    xlabel,
    title,
    filename,
    logarithmic=False,
):

    fig, axes = plt.subplots(

        1, 3,

        figsize=(13.5, 4.9),

    )

    for ax, group in zip(
        axes, groups
    ):

        for nr in range(N_STATES):

            selected = [

                r for r in rows

                if np.isclose(

                    r[group_parameter],

                    group,

                )

                and r["radial_index"] == nr

            ]

            selected.sort(

                key=lambda r:

                    r[x_parameter]

            )

            ax.plot(

                [
                    r[x_parameter]
                    for r in selected
                ],

                [
                    r["epsilon"]
                    for r in selected
                ],

                color=COLORS[nr],

                lw=1.9,

                label=rf"$n_r={nr}$",

            )

        if logarithmic:

            ax.set_xscale("log")

        label = (

            r"\delta"

            if group_parameter == "delta"

            else "q"

        )

        ax.set_title(

            rf"${label}={group:g}$"

        )

        ax.set_xlabel(xlabel)

        ax.set_ylabel(
            r"$\varepsilon_{n_r}$"
        )

        ax.grid(

            alpha=0.18,

            which="both",

        )

    handles, labels = (

        axes[0].get_legend_handles_labels()

    )

    fig.subplots_adjust(

        left=0.07,

        right=0.98,

        bottom=0.15,

        top=0.75,

        wspace=0.32,

    )

    fig.suptitle(

        title,

        y=0.98,

    )

    fig.legend(

        handles,

        labels,

        loc="upper center",

        bbox_to_anchor=(0.5, 0.91),

        ncol=5,

        frameon=False,

    )

    save_figure(
        fig, filename
    )


def plot_hellmann_feynman(rows):

    fig, axes = plt.subplots(

        1, 3,

        figsize=(12.5, 4.6),

    )

    titles = {

        "delta": r"(a) $\partial\varepsilon/\partial\delta$",

        "q": r"(b) $\partial\varepsilon/\partial q$",

        "G": r"(c) $\partial\varepsilon/\partial G$",

    }

    for ax, parameter in zip(

        axes,

        ["delta", "q", "G"],

    ):

        selected = [

            r for r in rows

            if r["parameter"] == parameter

        ]

        hf = np.array([

            r["derivative_HF"]

            for r in selected

        ])

        fd = np.array([

            r["derivative_FD"]

            for r in selected

        ])

        low = min(hf.min(), fd.min())
        high = max(hf.max(), fd.max())

        padding = 0.05*(high-low)

        ax.plot(

            [low-padding, high+padding],

            [low-padding, high+padding],

            color="0.4",

            ls="--",

            lw=1.1,

        )

        for nr in range(N_STATES):

            mask = np.array([

                r["radial_index"] == nr

                for r in selected

            ])

            ax.scatter(

                hf[mask],

                fd[mask],

                color=COLORS[nr],

                s=28,

                label=rf"$n_r={nr}$",

            )

        ax.set_title(

            titles[parameter]

        )

        ax.set_xlabel(

            "Hellmann-Feynman"

        )

        ax.set_ylabel(

            "Finite differences"

        )

        ax.grid(alpha=0.18)

    handles, labels = (

        axes[0].get_legend_handles_labels()

    )

    fig.subplots_adjust(

        left=0.08,

        right=0.98,

        bottom=0.16,

        top=0.75,

        wspace=0.35,

    )

    fig.suptitle(

        "Hellmann-Feynman consistency",

        y=0.98,

    )

    fig.legend(

        handles,

        labels,

        loc="upper center",

        bbox_to_anchor=(0.5, 0.91),

        ncol=5,

        frameon=False,

    )

    save_figure(

        fig,

        "fig19_hellmann_feynman",

    )


# ============================================================
# MAIN
# ============================================================

if __name__ == "__main__":

    plt.rcParams.update({

        "font.size": 11,

        "axes.labelsize": 12,

        "axes.titlesize": 12,

        "legend.fontsize": 10,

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

        "E11_summary_checks.csv",

        SUMMARY,

    )

    section("E11 SUMMARY")

    print(

        "Confinement configurations:",

        len(A)//N_STATES,

    )

    print(

        "Inverse-square configurations:",

        len(B)//N_STATES,

    )

    print(

        "Angular configurations:",

        len(C)//N_STATES,

    )

    print(

        "Beyond-polynomial configurations:",

        len(D)//N_STATES,

    )

    print(

        "Spectral records:",

        len(A)+len(B)+len(C)+len(D),

    )

    print(

        "States beyond n=2 angular threshold:",

        sum(
            r["beyond_n2"]
            for r in D
        ),

    )

    print(

        "Hellmann-Feynman comparisons:",

        len(E),

    )

    print(

        "Maximum final mesh error estimate:",

        max(
            r["estimated_mesh_error"]
            for r in D
        ),

    )

    print(

        "Maximum domain sensitivity:",

        max(
            r["relative_domain_error"]
            for r in D
        ),

    )

    print(

        "Maximum Hellmann-Feynman error:",

        max(
            r["scaled_error"]
            for r in E
        ),

    )

    print()

    print("Total checks:", len(CHECKS))

    print("Passed:", sum(CHECKS))

    print(
        "Failed:",
        len(CHECKS)-sum(CHECKS),
    )

    print(

        "STATUS:",

        "PASS"

        if all(CHECKS)

        else "FAIL",

    )

    print("=" * 90)

    if not all(CHECKS):

        print("FAILED CHECKS:")

        for row in SUMMARY:

            if row["status"] == "FAIL":

                print(row["test"])

        raise SystemExit(1)

    plot_scan(

        A,

        "delta",

        [0.25, 4.0, 9.0],

        "q",

        r"Confinement parameter $q$",

        r"Radial spectra: varying $q$ at fixed $\delta$",

        "fig16_confinement_spectral_scan",

        logarithmic=True,

    )

    plot_scan(

        B,

        "q",

        [0.5, 1.0, 2.0],

        "delta",

        r"Inverse-square parameter $\delta$",

        r"Radial spectra: varying $\delta$ at fixed $q$",

        "fig17_delta_spectral_scan",

    )

    plot_scan(

        C,

        "delta",

        [0.25, 4.0, 9.0],

        "gamma_squared",

        r"$\gamma^2$",

        r"Angular dependence at fixed $q=1$",

        "fig18_angular_spectral_scan",

    )

    plot_hellmann_feynman(E)

