#!/usr/bin/env python3
"""
E10 - Spectral convergence and numerical stability.

Project: Elastic Quantum Ring
Manuscript: axioms-4742896

E10A: exact eigenvalue convergence
E10B: general fixed Hamiltonians
E10C: outer-domain convergence
E10D: quadrature convergence
E10E: nonzero angular-sector validation
"""

from pathlib import Path
import sys
import csv

import numpy as np
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt

from scipy.integrate import quad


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

MESHES = [300, 600, 1200, 2400, 4800]

CHECKS = []
SUMMARY = []

COLORS = [
    "#0072B2",
    "#D55E00",
    "#009E73",
    "#CC79A7",
    "#56B4E9",
    "#E69F00",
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

    print(
        f"{name:65s}: "
        f"{'PASS' if passed else 'FAIL'}"
    )

    return passed


def load_csv(filename):

    path = TAB_DIR / filename

    with path.open(newline="") as f:

        return list(csv.DictReader(f))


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


def relative_error(value, reference):

    return (
        abs(value-reference)
        /max(abs(reference), 1e-30)
    )


def observed_order(error_coarse, error_fine):

    if error_coarse <= 0 or error_fine <= 0:

        return np.nan

    return np.log2(
        error_coarse/error_fine
    )


def domain_for_q(q):

    return max(
        12.0,
        np.sqrt(80.0/q),
    )


def solve(
    delta,
    q,
    G=0.0,
    N=2400,
    x_max=None,
    n_states=5,
    quadrature=8,
):

    if x_max is None:

        x_max = domain_for_q(q)

    return solve_spectrum(

        delta=delta,
        q=q,
        gamma_squared=G,

        n_states=n_states,
        n_elements=N,

        x_max=x_max,

        boundary="neumann",

        quadrature_order=quadrature,

        tol=1e-11,

    )


# ============================================================
# E10A - EXACT EIGENVALUE CONVERGENCE
# ============================================================

def experiment_A():

    section("E10A - EXACT EIGENVALUE CONVERGENCE")

    benchmarks = load_csv(
        "E09_exact_validation.csv"
    )

    selection = [

        (0.25, 0, 0),
        (4.0, 0, 0),
        (25.0, 1, 1),
        (0.0, 2, 2),
        (4.0, 2, 2),
        (25.0, 2, 2),

    ]

    rows = []

    for case_index, (delta, degree, nr) in enumerate(
        selection, start=1
    ):

        reference = next(

            r for r in benchmarks

            if float(r["delta"]) == delta

            and int(r["degree"]) == degree

            and int(r["radial_index"]) == nr

        )

        q = float(reference["q"])

        E_exact = float(
            reference["epsilon_exact"]
        )

        x_max = float(reference["x_max"])

        errors = []
        energies = []

        case = f"A{case_index}"

        print()
        print(
            f"{case}: delta={delta}, "
            f"n={degree}, nr={nr}, q={q:.8f}"
        )

        print(
            f"Exact energy: {E_exact:.12f}"
        )

        for N in MESHES:

            result = solve(

                delta=delta,
                q=q,
                N=N,
                x_max=x_max,
                n_states=max(4, nr+2),

            )

            energy = result.energies[nr]

            error = relative_error(
                energy,
                E_exact,
            )

            order = (

                observed_order(
                    errors[-1],
                    error,
                )

                if errors else np.nan

            )

            errors.append(error)
            energies.append(energy)

            nodes = count_nodes(
                result, nr
            )

            rows.append({

                "case": case,
                "delta": delta,
                "degree": degree,
                "radial_index": nr,
                "q": q,
                "N": N,
                "x_max": x_max,

                "epsilon_exact": E_exact,
                "epsilon_fem": energy,

                "relative_error": error,
                "observed_order": order,

                "nodes": nodes,

                "matrix_residual":
                    result.residuals[nr],

            })

            print(

                f"N={N:5d} "
                f"E={energy:.12f} "
                f"error={error:.4e} "
                f"p={order:.5f}"

            )

            check(

                f"{case} N={N}: node count",

                nodes == nr,

            )

        # Convergence tests.

        check(

            f"{case}: errors decrease",

            np.all(np.diff(errors) < 0),

        )

        check(

            f"{case}: variational upper bounds",

            np.all(
                np.asarray(energies)
                >= E_exact*(1-1e-8)
            ),

        )

        check(

            f"{case}: asymptotic order near two",

            1.7 <= observed_order(
                errors[-2],
                errors[-1],
            ) <= 2.3,

        )

        check(

            f"{case}: final relative error below 1e-6",

            errors[-1] < 1e-6,

        )

    save_csv(
        "E10A_exact_convergence.csv",
        rows,
    )

    return rows


# ============================================================
# E10B - GENERAL HAMILTONIANS
# ============================================================

def experiment_B():

    section("E10B - GENERAL FIXED HAMILTONIANS")

    cases = [

        ("B1", 0.25, 1.0, 0.0),
        ("B2", 4.0, 1.0, 0.0),
        ("B3", 9.0, 1.0, 0.0),
        ("B4", 4.0, 1.0, 4.0),
        ("B5", 4.0, 1.0, 16.0),

    ]

    rows = []

    for case, delta, q, G in cases:

        print()
        print(
            f"{case}: delta={delta}, "
            f"q={q}, gamma_squared={G}"
        )

        solutions = []

        for N in MESHES:

            result = solve(

                delta=delta,
                q=q,
                G=G,
                N=N,
                x_max=12.0,

            )

            solutions.append(
                result.energies.copy()
            )

            nodes = [
                count_nodes(result, nr)
                for nr in range(5)
            ]

            check(

                f"{case} N={N}: node sequence",

                nodes == list(range(5)),

            )

            check(

                f"{case} N={N}: matrix residual",

                np.max(result.residuals) < 1e-7,

            )

            check(

                f"{case} N={N}: orthogonality",

                result.orthogonality_error < 1e-9,

            )

        solutions = np.asarray(solutions)

        # Richardson extrapolation assuming
        # an O(h^2) leading discretization error.

        E_ref = (

            4*solutions[-1]
            -solutions[-2]

        )/3

        for nr in range(5):

            differences = abs(
                np.diff(solutions[:, nr])
            )

            order = observed_order(

                differences[-2],

                differences[-1],

            )

            error_estimate = relative_error(

                solutions[-1, nr],

                E_ref[nr],

            )

            print(

                f"{case}, nr={nr}: "
                f"E4800={solutions[-1,nr]:.12f}, "
                f"E_Richardson={E_ref[nr]:.12f}, "
                f"p={order:.6f}, "
                f"estimated error={error_estimate:.3e}"

            )

            check(

                f"{case} nr={nr}: mesh ordering",

                np.all(
                    np.diff(solutions[:, nr])
                    <= 1e-9
                ),

            )

            check(

                f"{case} nr={nr}: observed order",

                1.7 <= order <= 2.3,

            )

            check(

                f"{case} nr={nr}: estimated error",

                error_estimate < 1e-5,

            )

            for i, N in enumerate(MESHES):

                rows.append({

                    "case": case,
                    "delta": delta,
                    "q": q,
                    "gamma_squared": G,
                    "radial_index": nr,
                    "N": N,

                    "epsilon": solutions[i, nr],

                    "epsilon_richardson":
                        E_ref[nr],

                    "estimated_relative_error":

                        relative_error(
                            solutions[i, nr],
                            E_ref[nr],
                        ),

                    "observed_order_final":
                        order,

                })

    save_csv(
        "E10B_general_convergence.csv",
        rows,
    )

    return rows


# ============================================================
# E10C - OUTER-DOMAIN STABILITY
# ============================================================

def experiment_C():

    section("E10C - OUTER-DOMAIN STABILITY")

    cases = [

        ("C1", 0.25, 1.0, 0.0),
        ("C2", 4.0, 1.0, 0.0),
        ("C3", 9.0, 1.0, 0.0),
        ("C4", 4.0, 1.0, 16.0),
        ("C5", 0.0, 0.3, 0.0),

    ]

    rows = []

    for case, delta, q, G in cases:

        X = domain_for_q(q)

        umax = np.arccosh(X)

        # Keep the mesh spacing exactly fixed
        # while changing the outer domain.

        h = umax/3600

        target_domains = [
            0.50*X,
            0.65*X,
            0.80*X,
            X,
        ]

        solutions = []

        print()
        print(
            f"{case}: delta={delta}, "
            f"q={q}, gamma_squared={G}"
        )

        for target in target_domains:

            N = round(
                np.arccosh(target)/h
            )

            actual_xmax = np.cosh(N*h)

            result = solve(

                delta=delta,
                q=q,
                G=G,
                N=N,
                x_max=actual_xmax,

            )

            solutions.append({

                "x_max": actual_xmax,
                "N": N,
                "energies":
                    result.energies.copy(),

            })

        E_ref = solutions[-1]["energies"]

        for entry in solutions:

            for nr in range(5):

                energy = entry["energies"][nr]

                rows.append({

                    "case": case,
                    "delta": delta,
                    "q": q,
                    "gamma_squared": G,

                    "N": entry["N"],
                    "x_max": entry["x_max"],
                    "h": h,

                    "radial_index": nr,

                    "epsilon": energy,

                    "reference_energy":
                        E_ref[nr],

                    "relative_domain_error":

                        relative_error(
                            energy,
                            E_ref[nr],
                        ),

                })

        final_error = np.max(

            abs(
                solutions[-2]["energies"]
                -E_ref
            )/abs(E_ref)

        )

        print(

            "Penultimate versus final domain: "
            f"{final_error:.6e}"

        )

        check(

            f"{case}: outer-domain stability",

            final_error < 1e-7,

        )

    save_csv(
        "E10C_domain_convergence.csv",
        rows,
    )

    return rows


# ============================================================
# E10D - QUADRATURE STABILITY
# ============================================================

def experiment_D():

    section("E10D - QUADRATURE STABILITY")

    cases = [

        ("D1", 0.25, 1.0, 0.0),
        ("D2", 4.0, 1.0, 4.0),
        ("D3", 25.0, 10.0, 16.0),

    ]

    quadratures = [2, 4, 6, 8, 12]

    rows = []

    for case, delta, q, G in cases:

        energies = []

        for order in quadratures:

            result = solve(

                delta=delta,
                q=q,
                G=G,
                N=2400,

                quadrature=order,

            )

            energies.append(
                result.energies.copy()
            )

        reference = energies[-1]

        for order, values in zip(
            quadratures, energies
        ):

            maximum_error = np.max(

                abs(values-reference)
                /abs(reference)

            )

            print(

                f"{case}, quadrature={order:2d}: "
                f"max relative error="
                f"{maximum_error:.6e}"

            )

            for nr in range(5):

                rows.append({

                    "case": case,
                    "delta": delta,
                    "q": q,
                    "gamma_squared": G,

                    "quadrature_order": order,
                    "radial_index": nr,

                    "epsilon": values[nr],

                    "reference_energy":
                        reference[nr],

                    "relative_error":

                        relative_error(
                            values[nr],
                            reference[nr],
                        ),

                })

            if order in [4, 6, 8]:

                check(

                    f"{case}: quadrature order {order}",

                    maximum_error < 1e-8,

                )

    save_csv(
        "E10D_quadrature_convergence.csv",
        rows,
    )

    return rows


# ============================================================
# E10E - NONZERO ANGULAR BENCHMARKS
# ============================================================

def experiment_E():

    section("E10E - NONZERO ANGULAR BENCHMARKS")

    cases = []

    # Exact n=0 states with nonzero gamma.

    for delta in [0.25, 4.0, 9.0]:

        s = (
            1+np.sqrt(1+4*delta)
        )/2

        for ratio in [0.25, 0.75]:

            G = ratio*s
            q = s-G

            E = q*(

                2*s+2
                -2*np.sqrt(delta)

            )

            cases.append({

                "degree": 0,
                "delta": delta,
                "s": s,
                "q": q,
                "G": G,
                "nr": 0,

                "g1": 0.0,
                "g2": 0.0,

                "epsilon_exact": E,

            })

    # Higher-degree exact states.

    for degree, filename in [

        (1, "E06_n1_solutions.csv"),
        (2, "E07_n2_solutions.csv"),

    ]:

        data = load_csv(filename)

        for r in data:

            delta = float(r["delta"])
            s = float(r["s"])
            G = float(r["gamma_squared"])

            if delta not in [0.25, 4.0, 9.0]:

                continue

            if not any(

                np.isclose(
                    G/s, ratio,
                    atol=1e-10,
                    rtol=0,
                )

                for ratio in [0.25, 0.75, 2.0]

            ):

                continue

            if r["status"] != "PASS":

                raise RuntimeError(
                    "Invalid analytical benchmark"
                )

            cases.append({

                "degree": degree,
                "delta": delta,
                "s": s,

                "q": float(r["q"]),

                "G": G,

                "nr": int(r["nodes"]),

                "g1": float(r["g1"]),

                "g2":

                    float(r["g2"])

                    if degree == 2
                    else 0.0,

                "epsilon_exact":
                    float(r["epsilon"]),

            })

    rows = []

    for index, case in enumerate(cases, start=1):

        delta = case["delta"]
        q = case["q"]
        G = case["G"]
        nr = case["nr"]
        s = case["s"]

        E_exact = case["epsilon_exact"]

        def exact_radial(x):

            return (

                np.exp(

                    s*np.log(x)
                    -0.5*q*(x*x-1)

                )

                *(

                    1+case["g1"]*x*x
                    +case["g2"]*x**4

                )

            )

        norm, _ = quad(

            lambda x:

                np.sqrt(x*x-1)
                *exact_radial(x)**2,

            1,
            np.inf,

            epsabs=1e-11,
            epsrel=1e-11,

            limit=500,

        )

        X = domain_for_q(q)

        result = solve(

            delta=delta,
            q=q,
            G=G,

            N=4800,

            x_max=X,

            n_states=max(4, nr+2),

        )

        E_fem = result.energies[nr]

        error = relative_error(
            E_fem,
            E_exact,
        )

        # Independent Gauss integration of
        # the exact/FEM overlap.

        from numpy.polynomial.legendre import (
            leggauss,
        )

        points, weights = leggauss(10)

        u = result.u

        h = np.diff(u)

        uq = (

            (u[:-1]+u[1:])[:, None]/2

            +h[:, None]*points[None, :]/2

        )

        R = result.wavefunctions[nr]

        R_fem = (

            R[:-1, None]*(1-points)/2

            +R[1:, None]*(1+points)/2

        )

        R_exact = (

            exact_radial(np.cosh(uq))
            /np.sqrt(norm)

        )

        integration_weight = (

            h[:, None]/2

            *weights[None, :]

            *np.sinh(uq)**2

        )

        overlap = np.sum(

            integration_weight
            *R_fem*R_exact

        )

        fidelity = overlap**2

        phase = 1 if overlap >= 0 else -1

        domain_norm = np.sum(

            integration_weight*R_exact**2

        )

        l2_error = np.sqrt(

            np.sum(

                integration_weight
                *(phase*R_fem-R_exact)**2

            )

            +max(1-domain_norm, 0)

        )

        nodes = count_nodes(
            result, nr
        )

        print(

            f"E{index:02d}: "
            f"n={case['degree']} "
            f"delta={delta:g} "
            f"G={G:.6f} "
            f"nr={nr} "
            f"energy_error={error:.4e} "
            f"L2={l2_error:.4e}"

        )

        tests = [

            check(

                f"E{index:02d}: energy error",

                error < 1e-5,

            ),

            check(

                f"E{index:02d}: node count",

                nodes == nr,

            ),

            check(

                f"E{index:02d}: fidelity",

                1-1e-6 < fidelity <= 1+1e-9,

            ),

            check(

                f"E{index:02d}: wavefunction L2",

                l2_error < 1e-3,

            ),

            check(

                f"E{index:02d}: exact domain norm",

                abs(domain_norm-1) < 1e-9,

            ),

        ]

        rows.append({

            **case,

            "epsilon_fem": E_fem,

            "relative_energy_error": error,

            "fidelity": fidelity,

            "wavefunction_l2_error":
                l2_error,

            "nodes": nodes,

            "status":

                "PASS" if all(tests)
                else "FAIL",

        })

    save_csv(

        "E10E_nonzero_angular_validation.csv",

        rows,

    )

    print()
    print("Angular benchmarks:", len(rows))

    print(

        "Maximum angular energy error:",

        max(
            r["relative_energy_error"]
            for r in rows
        ),

    )

    print(

        "Maximum angular L2 error:",

        max(
            r["wavefunction_l2_error"]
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


def plot_convergence(A, B):

    fig, axes = plt.subplots(

        1, 2,

        figsize=(12.0, 5.4),

    )

    for i, case in enumerate(

        sorted(set(r["case"] for r in A))

    ):

        rows = [
            r for r in A
            if r["case"] == case
        ]

        first = rows[0]

        label = (

            rf"$n={first['degree']},$ "

            rf"$n_r={first['radial_index']},$ "

            rf"$\delta={first['delta']:g}$"

        )

        axes[0].loglog(

            [r["N"] for r in rows],

            [r["relative_error"] for r in rows],

            marker="o",

            lw=1.6,

            ms=4,

            color=COLORS[i],

            label=label,

        )

    for i, case in enumerate(

        sorted(set(r["case"] for r in B))

    ):

        maximum_errors = []

        for N in MESHES:

            values = [

                r["estimated_relative_error"]

                for r in B

                if r["case"] == case
                and r["N"] == N

            ]

            maximum_errors.append(
                max(values)
            )

        first = next(
            r for r in B
            if r["case"] == case
        )

        label = (

            rf"$\delta={first['delta']:g},$ "

            rf"$\gamma^2={first['gamma_squared']:g}$"

        )

        axes[1].loglog(

            MESHES,

            maximum_errors,

            marker="s",

            lw=1.6,

            ms=4,

            color=COLORS[i],

            label=label,

        )

    for ax in axes:

        reference = (

            3e-4
            *(300/np.asarray(MESHES))**2

        )

        ax.loglog(

            MESHES,

            reference,

            "k--",

            lw=1.2,

            label=r"$O(N^{-2})$",

        )

        ax.set_xlabel(
            "Number of finite elements"
        )

        ax.grid(
            alpha=0.18,
            which="both",
        )

        ax.legend(

            frameon=False,

            fontsize=8,

            loc="best",

        )

    axes[0].set_title(
        "(a) Exact benchmarks"
    )

    axes[1].set_title(
        "(b) General Hamiltonians"
    )

    axes[0].set_ylabel(
        "Relative eigenvalue error"
    )

    axes[1].set_ylabel(
        "Estimated maximum relative error"
    )

    fig.subplots_adjust(

        left=0.09,
        right=0.98,
        bottom=0.14,
        top=0.83,
        wspace=0.30,

    )

    fig.suptitle(

        "Finite-element mesh convergence",

        y=0.96,

    )

    save_figure(

        fig,

        "fig14_fem_convergence",

    )


def plot_angular_validation(rows):

    fig, ax = plt.subplots(

        figsize=(8.5, 5.0),

    )

    for degree in [0, 1, 2]:

        selected = [

            r for r in rows

            if r["degree"] == degree

        ]

        ax.scatter(

            [r["G"] for r in selected],

            [
                max(
                    r["relative_energy_error"],
                    1e-16,
                )
                for r in selected
            ],

            label=rf"$n={degree}$",

            s=38,

            alpha=0.8,

            color=COLORS[degree],

        )

    ax.set_yscale("log")

    ax.set_xlabel(r"$\gamma^2$")

    ax.set_ylabel(
        "Relative eigenvalue error"
    )

    ax.axhline(

        1e-5,

        color="0.5",

        ls="--",

        lw=1,

        label="Acceptance threshold",

    )

    ax.legend(

        frameon=False,

        loc="best",

    )

    ax.grid(

        alpha=0.18,

        which="both",

    )

    fig.subplots_adjust(

        left=0.14,
        right=0.98,
        bottom=0.15,
        top=0.84,

    )

    fig.suptitle(

        "Validation in nonzero angular sectors",

        y=0.96,

    )

    save_figure(

        fig,

        "fig15_nonzero_angular_validation",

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
        "E10_summary_checks.csv",
        SUMMARY,
    )

    section("E10 SUMMARY")

    final_A = [
        r for r in A
        if r["N"] == MESHES[-1]
    ]

    final_B = [
        r for r in B
        if r["N"] == MESHES[-1]
    ]

    print(

        "Exact convergence benchmarks:",

        len(final_A),

    )

    print(

        "General Hamiltonian eigenstates:",

        len(final_B),

    )

    print(

        "Nonzero angular benchmarks:",

        len(E),

    )

    print(

        "Minimum exact observed order:",

        min(
            r["observed_order"]
            for r in final_A
        ),

    )

    print(

        "Maximum exact observed order:",

        max(
            r["observed_order"]
            for r in final_A
        ),

    )

    print(

        "Minimum general observed order:",

        min(
            r["observed_order_final"]
            for r in final_B
        ),

    )

    print(

        "Maximum general observed order:",

        max(
            r["observed_order_final"]
            for r in final_B
        ),

    )

    print(

        "Maximum final exact energy error:",

        max(
            r["relative_error"]
            for r in final_A
        ),

    )

    print(

        "Maximum final general error estimate:",

        max(
            r["estimated_relative_error"]
            for r in final_B
        ),

    )

    print(

        "Maximum nonzero-angular energy error:",

        max(
            r["relative_energy_error"]
            for r in E
        ),

    )

    print(

        "Minimum nonzero-angular fidelity:",

        min(
            r["fidelity"]
            for r in E
        ),

    )

    print()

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

        print()
        print("FAILED CHECKS:")

        for r in SUMMARY:

            if r["status"] == "FAIL":

                print(r["test"])

        raise SystemExit(1)

    plot_convergence(A, B)

    plot_angular_validation(E)

