#!/usr/bin/env python3
"""
E15 - Angular-longitudinal coupling.

A: Continuous longitudinal dispersion
B: Symmetry and compensation
C: Angular-sector crossings
D: Group velocity
E: Large-angular-coupling asymptotics
F: Numerical convergence
"""

from pathlib import Path
import sys
import csv

import numpy as np
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt

from scipy.optimize import brentq
from numpy.polynomial.legendre import leggauss

ROOT = Path(__file__).resolve().parents[1]

sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT/"scripts"))

from src.spectral_solver import (
    solve_spectrum,
    count_nodes,
)

from E14_fixed_physical_potential import (
    solve_physical,
    observables,
)

TAB = ROOT/"results"/"tables"
FIG = ROOT/"results"/"figures"

TAB.mkdir(parents=True, exist_ok=True)
FIG.mkdir(parents=True, exist_ok=True)

DELTA = 4.0
MASS = 1.0

N_SCAN = 2400
N_FINAL = 4800

N_STATES = 3

BETAS = [0.5, 1.0, 2.0]
ELLS = [-2, -1, 0, 1, 2]

CHECKS = []
AUDIT = []

COLORS = [
    "#0072B2",
    "#D55E00",
    "#009E73",
    "#CC79A7",
    "#56B4E9",
]


def section(title):
    print()
    print("="*90)
    print(title)
    print("="*90)


def check(name, condition):

    passed = bool(condition)

    CHECKS.append(passed)

    AUDIT.append({
        "test": name,
        "status": "PASS" if passed else "FAIL",
    })

    if not passed:
        print("FAIL:", name)

    return passed


def save_csv(name, rows):

    path = TAB/name

    with path.open("w", newline="") as f:

        writer = csv.DictWriter(
            f, fieldnames=list(rows[0])
        )

        writer.writeheader()
        writer.writerows(rows)

    print("CSV:", path)


def physical(beta, ell, k, N=N_SCAN, X=None):

    return solve_physical(
        DELTA,
        beta,
        ell,
        k,
        family="fixed",
        N=N,
        X=X,
    )


def transverse(data):

    return (
        data["energies"]
        -data["k"]**2/(2*MASS)
    )


def relative_difference(a, b):

    a = np.asarray(a)
    b = np.asarray(b)

    return np.max(
        abs(a-b)/np.maximum(1.0,abs(b))
    )


def audit(data, label):

    result = data["result"]
    E = data["energies"]

    check(
        label+" finite energies",
        np.all(np.isfinite(E)),
    )

    check(
        label+" spectral ordering",
        np.all(np.diff(E)>0),
    )

    check(
        label+" node sequence",
        [
            count_nodes(result,nr)
            for nr in range(N_STATES)
        ] == list(range(N_STATES)),
    )

    check(
        label+" matrix residual",
        np.max(result.residuals)<1e-7,
    )

    check(
        label+" orthogonality",
        result.orthogonality_error<1e-9,
    )


# ============================================================
# E15A - DISPERSION RELATIONS
# ============================================================

def experiment_A():

    section("E15A - LONGITUDINAL DISPERSION")

    rows = []

    for beta in BETAS:

        k_grid = np.unique(
            np.r_[
                np.linspace(-4,4,121),
                np.asarray(ELLS)/beta,
            ]
        )

        for ell in ELLS:

            for k in k_grid:

                data = physical(beta,ell,k)

                audit(
                    data,
                    f"A beta={beta} ell={ell} k={k:.6g}"
                )

                for nr in range(N_STATES):

                    rows.append({
                        "delta": DELTA,
                        "beta": beta,
                        "a1": data["a1"],
                        "a2": data["a2"],
                        "ell": ell,
                        "k": k,
                        "gamma": data["gamma"],
                        "gamma_squared": data["G"],
                        "radial_index": nr,
                        "energy_total":
                            data["energies"][nr],
                        "energy_transverse":
                            transverse(data)[nr],
                        "energy_longitudinal":
                            k*k/(2*MASS),
                    })

            print(
                f"beta={beta:g} "
                f"ell={ell:+d}: completed"
            )

    save_csv(
        "E15A_dispersion_relations.csv",
        rows,
    )

    return rows


# ============================================================
# E15B - SYMMETRY AND ANGULAR COMPENSATION
# ============================================================

def experiment_B():

    section("E15B - SYMMETRY AND COMPENSATION")

    rows = []

    for beta in BETAS:

        for ell in [0,1,2]:

            for k in [-2.0,-0.5,0.5,2.0]:

                first = physical(
                    beta,ell,k,N_FINAL
                )

                second = physical(
                    beta,-ell,-k,N_FINAL,
                    first["result"].x_max
                )

                error = relative_difference(
                    first["energies"],
                    second["energies"],
                )

                passed = check(
                    f"B reversal {beta} {ell} {k}",
                    error<1e-8,
                )

                rows.append({
                    "test": "simultaneous_reversal",
                    "beta": beta,
                    "ell": ell,
                    "k": k,
                    "error": error,
                    "status":
                        "PASS" if passed else "FAIL",
                })

            k = ell/beta

            coupled = physical(
                beta,ell,k,N_FINAL
            )

            uncoupled = physical(
                beta,0,0,N_FINAL,
                coupled["result"].x_max
            )

            error = relative_difference(
                transverse(coupled),
                uncoupled["energies"],
            )

            passed = check(
                f"B compensation {beta} {ell}",
                error<1e-8,
            )

            rows.append({
                "test": "angular_compensation",
                "beta": beta,
                "ell": ell,
                "k": k,
                "error": error,
                "status":
                    "PASS" if passed else "FAIL",
            })

    save_csv(
        "E15B_symmetry_compensation.csv",
        rows,
    )

    return rows


# ============================================================
# E15C - EXACT ANGULAR-SECTOR CROSSINGS
# ============================================================

def experiment_C():

    section("E15C - ANGULAR-SECTOR CROSSINGS")

    rows = []

    pairs = [
        (-2,-1),
        (-1,0),
        (0,1),
        (1,2),
        (-1,1),
        (0,2),
    ]

    for beta in BETAS:

        for ell1,ell2 in pairs:

            k_cross = (ell1+ell2)/(2*beta)

            left = physical(
                beta,ell1,k_cross,N_FINAL
            )

            right = physical(
                beta,ell2,k_cross,N_FINAL,
                left["result"].x_max
            )

            error = relative_difference(
                left["energies"],
                right["energies"],
            )

            check(
                f"C crossing {beta} {ell1} {ell2}",
                error<1e-8,
            )

            # Verify that the levels reverse order
            # on opposite sides of the crossing.

            step = 0.05/beta

            differences = []

            for k in [
                k_cross-step,
                k_cross+step,
            ]:

                a = physical(
                    beta,ell1,k,N_FINAL
                )

                b = physical(
                    beta,ell2,k,N_FINAL,
                    a["result"].x_max
                )

                differences.append(
                    a["energies"]-b["energies"]
                )

            check(
                f"C ordering reversal {beta} {ell1} {ell2}",
                np.all(
                    differences[0][:N_STATES]
                    *differences[1][:N_STATES]<0
                ),
            )

            for nr in range(N_STATES):

                rows.append({
                    "beta": beta,
                    "ell_1": ell1,
                    "ell_2": ell2,
                    "k_cross": k_cross,
                    "radial_index": nr,
                    "energy_1":
                        left["energies"][nr],
                    "energy_2":
                        right["energies"][nr],
                    "absolute_difference":
                        abs(
                            left["energies"][nr]
                            -right["energies"][nr]
                        ),
                    "difference_below":
                        differences[0][nr],
                    "difference_above":
                        differences[1][nr],
                })

    save_csv(
        "E15C_angular_crossings.csv",
        rows,
    )

    return rows


# ============================================================
# E15D - GROUP VELOCITY
# ============================================================

def experiment_D():

    section("E15D - LONGITUDINAL GROUP VELOCITY")

    rows = []

    cases = [
        (0.5,1,-1.0),
        (0.5,1,2.0),
        (1.0,0,0.0),
        (1.0,1,0.0),
        (1.0,1,0.5),
        (1.0,1,1.0),
        (1.0,1,2.0),
        (1.0,-1,1.0),
        (2.0,2,0.5),
        (2.0,2,1.0),
    ]

    for beta,ell,k in cases:

        central = physical(
            beta,ell,k,N_FINAL
        )

        X = 1.1*central["result"].x_max

        central = physical(
            beta,ell,k,N_FINAL,X
        )

        step = 1e-4*max(1.0,abs(k))

        derivatives = []

        for h in [step,step/2]:

            plus = physical(
                beta,ell,k+h,N_FINAL,X
            )

            minus = physical(
                beta,ell,k-h,N_FINAL,X
            )

            derivatives.append(
                (
                    plus["energies"]
                    -minus["energies"]
                )/(2*h)
            )

        fd = (
            4*derivatives[1]
            -derivatives[0]
        )/3

        for nr in range(N_STATES):

            obs = observables(
                central,nr
            )

            gamma = central["gamma"]

            free_velocity = k/MASS

            geometric_velocity = (
                -gamma
                *obs["mean_angular_operator"]
                /(MASS*beta)
            )

            hf = (
                free_velocity
                +geometric_velocity
            )

            scale = max(1.0,abs(hf))

            error = abs(fd[nr]-hf)/scale

            stability = abs(
                derivatives[1][nr]
                -derivatives[0][nr]
            )/scale

            p1 = check(
                f"D HF {beta} {ell} {k} {nr}",
                error<5e-5,
            )

            p2 = check(
                f"D FD stability {beta} {ell} {k} {nr}",
                stability<5e-5,
            )

            rows.append({
                "beta": beta,
                "ell": ell,
                "k": k,
                "radial_index": nr,
                "gamma": gamma,
                "velocity_free": free_velocity,
                "velocity_geometric":
                    geometric_velocity,
                "velocity_HF": hf,
                "velocity_FD": fd[nr],
                "scaled_error": error,
                "FD_stability": stability,
                "status":
                    "PASS" if p1 and p2 else "FAIL",
            })

    save_csv(
        "E15D_group_velocity.csv",
        rows,
    )

    return rows


# ============================================================
# E15E - LARGE ANGULAR COUPLING
# ============================================================

def effective_potential(x,delta,q,G):

    return (
        G/(x*x-1)
        +delta/x**2
        +q*q*x*x
        -2*q*np.sqrt(delta)
    )


def potential_minimum(delta,q,G):

    # Derivative with respect to y=x^2.

    def derivative(y):

        return (
            q*q
            -delta/y**2
            -G/(y-1)**2
        )

    upper = max(
        10.0,
        4*np.sqrt(G+delta)/q+10,
    )

    while derivative(upper)<=0:
        upper *= 2

    y = brentq(
        derivative,
        1+1e-10,
        upper,
        xtol=1e-12,
    )

    return np.sqrt(y)


def solve_angular(delta,q,G,N,X=None):

    if X is None:

        X = max(
            12.0,
            np.sqrt(100/q),
            3*((G+delta)/q**2)**0.25,
        )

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


def angular_moments(result,nr):

    u = result.u
    R = result.wavefunctions[nr]

    h = np.diff(u)
    p,w = leggauss(12)

    uq = (
        (u[:-1]+u[1:])[:,None]/2
        +h[:,None]*p[None,:]/2
    )

    Rq = (
        R[:-1,None]*(1-p)/2
        +R[1:,None]*(1+p)/2
    )

    xq = np.cosh(uq)

    weights = (
        h[:,None]*w[None,:]/2
        *np.sinh(uq)**2
        *Rq**2
    )

    norm = np.sum(weights)

    mean = np.sum(weights*xq)/norm

    mean2 = np.sum(weights*xq**2)/norm

    sigma = np.sqrt(
        max(mean2-mean**2,0)
    )

    return norm,mean,sigma


def experiment_E():

    section("E15E - LARGE ANGULAR COUPLING")

    rows = []

    delta = 4.0

    G_grid = np.geomspace(
        10,10000,31
    )

    for q in [0.5,1.0,2.0]:

        for G in G_grid:

            result = solve_angular(
                delta,q,G,N_FINAL
            )

            xmin = potential_minimum(
                delta,q,G
            )

            asymptotic_x = (
                (G+delta)/q**2
            )**0.25

            Vmin = effective_potential(
                xmin,delta,q,G
            )

            energy_scale = 2*q*np.sqrt(G)

            for nr in range(N_STATES):

                norm,mean,sigma = angular_moments(
                    result,nr
                )

                energy = result.energies[nr]

                check(
                    f"E norm {q} {G} {nr}",
                    abs(norm-1)<1e-9,
                )

                check(
                    f"E lower bound {q} {G} {nr}",
                    energy>=Vmin-1e-8,
                )

                check(
                    f"E nodes {q} {G} {nr}",
                    count_nodes(result,nr)==nr,
                )

                rows.append({
                    "delta": delta,
                    "q": q,
                    "gamma_squared": G,
                    "radial_index": nr,
                    "epsilon": energy,
                    "potential_minimum": Vmin,
                    "x_minimum": xmin,
                    "x_asymptotic": asymptotic_x,
                    "mean_x": mean,
                    "sigma_x": sigma,
                    "mean_over_asymptotic":
                        mean/asymptotic_x,
                    "minimum_over_asymptotic":
                        xmin/asymptotic_x,
                    "energy_over_asymptotic":
                        energy/energy_scale,
                })

        selected = [
            r for r in rows
            if r["q"]==q
            and r["radial_index"]==0
        ][-8:]

        slope = np.polyfit(
            np.log([
                r["gamma_squared"]
                for r in selected
            ]),
            np.log([
                r["mean_x"]
                for r in selected
            ]),
            1,
        )[0]

        last = selected[-1]

        print(
            f"q={q:g}: "
            f"mean radial exponent={slope:.8f}, "
            f"mean/asymptotic="
            f"{last['mean_over_asymptotic']:.8f}, "
            f"energy/asymptotic="
            f"{last['energy_over_asymptotic']:.8f}"
        )

        check(
            f"E asymptotic radial exponent q={q}",
            0.20<slope<0.30,
        )

        check(
            f"E asymptotic radius q={q}",
            abs(
                last["mean_over_asymptotic"]-1
            )<0.10,
        )

        check(
            f"E asymptotic energy q={q}",
            abs(
                last["energy_over_asymptotic"]-1
            )<0.10,
        )

    save_csv(
        "E15E_large_angular_coupling.csv",
        rows,
    )

    return rows


# ============================================================
# E15F - NUMERICAL CONVERGENCE
# ============================================================

def experiment_F():

    section("E15F - NUMERICAL CONVERGENCE")

    rows = []

    cases = [
        (0.5,-2,4.0),
        (0.5,2,4.0),
        (1.0,1,0.5),
        (1.0,2,2.0),
        (2.0,-2,4.0),
        (2.0,2,1.0),
    ]

    def convergence_record(label,solver):

        coarse = solver(2400,None)

        X = coarse.x_max

        fine = solver(4800,X)
        finest = solver(9600,X)

        h = np.arccosh(X)/9600

        N_large = int(
            np.ceil(
                np.arccosh(1.25*X)/h
            )
        )

        X_large = np.cosh(N_large*h)

        extended = solver(
            N_large,X_large
        )

        ref = (
            4*finest.energies
            -fine.energies
        )/3

        for nr in range(N_STATES):

            scale = max(
                1.0,abs(ref[nr])
            )

            error = abs(
                fine.energies[nr]-ref[nr]
            )/scale

            domain_error = abs(
                extended.energies[nr]
                -finest.energies[nr]
            )/scale

            d1 = abs(
                coarse.energies[nr]
                -fine.energies[nr]
            )

            d2 = abs(
                fine.energies[nr]
                -finest.energies[nr]
            )

            order = (
                np.log2(d1/d2)
                if d1>0 and d2>0
                else np.nan
            )

            check(
                label+f" nr={nr} mesh",
                error<5e-5,
            )

            check(
                label+f" nr={nr} domain",
                domain_error<1e-6,
            )

            check(
                label+f" nr={nr} order",
                1.7<order<2.3,
            )

            check(
                label+f" nr={nr} nodes",
                count_nodes(finest,nr)==nr,
            )

            rows.append({
                "case": label,
                "radial_index": nr,
                "epsilon_2400":
                    coarse.energies[nr],
                "epsilon_4800":
                    fine.energies[nr],
                "epsilon_9600":
                    finest.energies[nr],
                "epsilon_richardson": ref[nr],
                "mesh_error": error,
                "domain_error": domain_error,
                "observed_order": order,
            })

    for beta,ell,k in cases:

        convergence_record(
            f"beta={beta} ell={ell} k={k}",
            lambda N,X:
                physical(beta,ell,k,N,X)["result"]
        )

    for q in [0.5,1.0,2.0]:

        for G in [1000.0,10000.0]:

            convergence_record(
                f"large_G q={q} G={G}",
                lambda N,X:
                    solve_angular(
                        4.0,q,G,N,X
                    )
            )

    save_csv(
        "E15F_convergence.csv",
        rows,
    )

    return rows


# ============================================================
# FIGURES
# ============================================================

def save_figure(fig,name):

    for ext in ["pdf","png"]:

        path = FIG/f"{name}.{ext}"

        fig.savefig(
            path,
            dpi=400,
            bbox_inches="tight",
            pad_inches=0.12,
        )

        print(path)

    plt.close(fig)


def plot_dispersion(rows):

    fig,axes = plt.subplots(
        1,3,figsize=(13.5,5)
    )

    for ax,beta in zip(axes,BETAS):

        for ell,color in zip(ELLS,COLORS):

            selected = [
                r for r in rows
                if r["beta"]==beta
                and r["ell"]==ell
                and r["radial_index"]==0
            ]

            selected.sort(
                key=lambda r:r["k"]
            )

            ax.plot(
                [r["k"] for r in selected],
                [r["energy_total"] for r in selected],
                color=color,
                lw=1.9,
                label=rf"$l={ell}$",
            )

        ax.set_title(
            rf"$\beta/L_0={beta:g}$"
        )

        ax.set_xlabel(
            r"$kL_0$"
        )

        ax.set_ylabel(
            r"$E_{0,l}(k)$"
        )

        ax.grid(alpha=0.18)

    handles,labels = (
        axes[0].get_legend_handles_labels()
    )

    fig.subplots_adjust(
        left=0.08,right=0.98,
        bottom=0.15,top=0.76,
        wspace=0.32,
    )

    fig.suptitle(
        "Continuous longitudinal dispersion",
        y=0.98,
    )

    fig.legend(
        handles,labels,
        loc="upper center",
        bbox_to_anchor=(0.5,0.91),
        ncol=5,frameon=False,
    )

    save_figure(
        fig,
        "fig32_longitudinal_dispersion",
    )


def plot_transverse(rows):

    fig,axes = plt.subplots(
        1,2,figsize=(11.5,5)
    )

    for ell,color in zip(ELLS,COLORS):

        selected = [
            r for r in rows
            if r["beta"]==1
            and r["ell"]==ell
            and r["radial_index"]==0
        ]

        selected.sort(
            key=lambda r:r["k"]
        )

        axes[0].plot(
            [r["k"] for r in selected],
            [r["energy_transverse"] for r in selected],
            color=color,lw=1.9,
            label=rf"$l={ell}$",
        )

        axes[1].plot(
            [r["k"] for r in selected],
            [r["energy_total"] for r in selected],
            color=color,lw=1.9,
        )

    axes[0].set_title(
        "(a) Transverse energy"
    )

    axes[1].set_title(
        "(b) Total energy"
    )

    axes[0].set_ylabel(r"$E_\perp$")
    axes[1].set_ylabel(r"$E$")

    for ax in axes:
        ax.set_xlabel(r"$kL_0$")
        ax.grid(alpha=0.18)

    handles,labels = (
        axes[0].get_legend_handles_labels()
    )

    fig.subplots_adjust(
        left=0.09,right=0.98,
        bottom=0.15,top=0.75,
        wspace=0.30,
    )

    fig.suptitle(
        "Angular compensation and spectral crossings",
        y=0.98,
    )

    fig.legend(
        handles,labels,
        loc="upper center",
        bbox_to_anchor=(0.5,0.91),
        ncol=5,frameon=False,
    )

    save_figure(
        fig,
        "fig33_transverse_total_energy",
    )


def plot_velocity(rows):

    fig,axes = plt.subplots(
        1,2,figsize=(11,5)
    )

    for nr in range(N_STATES):

        selected = [
            r for r in rows
            if r["radial_index"]==nr
        ]

        axes[0].scatter(
            [r["velocity_HF"] for r in selected],
            [r["velocity_FD"] for r in selected],
            color=COLORS[nr],
            s=35,
            label=rf"$n_r={nr}$",
        )

        axes[1].scatter(
            [r["gamma"] for r in selected],
            [
                max(r["scaled_error"],1e-16)
                for r in selected
            ],
            color=COLORS[nr],
            s=35,
        )

    values = [
        r["velocity_HF"] for r in rows
    ]

    lo,hi = min(values),max(values)

    axes[0].plot(
        [lo,hi],[lo,hi],
        "k--",lw=1,
    )

    axes[0].set_xlabel(
        "Hellmann-Feynman velocity"
    )

    axes[0].set_ylabel(
        "Finite-difference velocity"
    )

    axes[1].set_xlabel(r"$\gamma$")

    axes[1].set_ylabel(
        "Scaled derivative error"
    )

    axes[1].set_yscale("log")

    axes[1].axhline(
        5e-5,color="0.4",ls="--"
    )

    for ax in axes:
        ax.grid(alpha=0.18)

    axes[0].legend(frameon=False)

    fig.tight_layout()

    save_figure(
        fig,
        "fig34_longitudinal_group_velocity",
    )


def plot_asymptotics(rows):

    fig,axes = plt.subplots(
        2,2,figsize=(10.5,8)
    )

    for q,color in zip(
        [0.5,1.0,2.0],COLORS
    ):

        selected = [
            r for r in rows
            if r["q"]==q
            and r["radial_index"]==0
        ]

        G = [
            r["gamma_squared"]
            for r in selected
        ]

        label = rf"$q={q:g}$"

        axes[0,0].loglog(
            G,
            [r["mean_x"] for r in selected],
            color=color,lw=2,label=label,
        )

        axes[0,0].loglog(
            G,
            [
                r["x_asymptotic"]
                for r in selected
            ],
            color=color,ls="--",lw=1.2,
        )

        axes[0,1].semilogx(
            G,
            [
                r["mean_over_asymptotic"]
                for r in selected
            ],
            color=color,lw=2,
        )

        axes[1,0].loglog(
            G,
            [r["epsilon"] for r in selected],
            color=color,lw=2,
        )

        axes[1,0].loglog(
            G,
            2*q*np.sqrt(G),
            color=color,ls="--",lw=1.2,
        )

        axes[1,1].semilogx(
            G,
            [
                r["energy_over_asymptotic"]
                for r in selected
            ],
            color=color,lw=2,
        )

    axes[0,0].set_ylabel(
        r"$\langle x\rangle$"
    )

    axes[0,1].set_ylabel(
        r"$\langle x\rangle/x_{\rm asymp}$"
    )

    axes[1,0].set_ylabel(
        r"$\varepsilon_0$"
    )

    axes[1,1].set_ylabel(
        r"$\varepsilon_0/(2q\sqrt{G})$"
    )

    axes[0,1].axhline(
        1,color="0.4",ls=":"
    )

    axes[1,1].axhline(
        1,color="0.4",ls=":"
    )

    for ax in axes.flat:

        ax.set_xlabel(r"$G=\gamma^2$")

        ax.grid(
            alpha=0.18,
            which="both",
        )

    handles,labels = (
        axes[0,0].get_legend_handles_labels()
    )

    fig.subplots_adjust(
        left=0.12,right=0.98,
        bottom=0.10,top=0.84,
        wspace=0.32,hspace=0.35,
    )

    fig.suptitle(
        "Large-angular-coupling asymptotics",
        y=0.98,
    )

    fig.legend(
        handles,labels,
        loc="upper center",
        bbox_to_anchor=(0.5,0.935),
        ncol=3,frameon=False,
    )

    save_figure(
        fig,
        "fig35_large_angular_asymptotics",
    )


# ============================================================
# MAIN
# ============================================================

if __name__=="__main__":

    plt.rcParams.update({
        "font.size":11,
        "mathtext.fontset":"stix",
        "font.family":"DejaVu Sans",
        "pdf.fonttype":42,
    })

    A = experiment_A()
    B = experiment_B()
    C = experiment_C()
    D = experiment_D()
    E = experiment_E()
    F = experiment_F()

    save_csv(
        "E15_summary_checks.csv",
        AUDIT,
    )

    section("E15 SUMMARY")

    print("Dispersion records:",len(A))
    print("Symmetry and compensation tests:",len(B))
    print("Angular crossing records:",len(C))
    print("Group velocity comparisons:",len(D))
    print("Large angular records:",len(E))
    print("Convergence benchmarks:",len(F))

    print(
        "Maximum symmetry error:",
        max(r["error"] for r in B),
    )

    print(
        "Maximum crossing energy difference:",
        max(
            r["absolute_difference"]
            for r in C
        ),
    )

    print(
        "Maximum group velocity HF error:",
        max(r["scaled_error"] for r in D),
    )

    print(
        "Maximum FD instability:",
        max(r["FD_stability"] for r in D),
    )

    print(
        "Maximum mesh error:",
        max(r["mesh_error"] for r in F),
    )

    print(
        "Maximum domain error:",
        max(r["domain_error"] for r in F),
    )

    print(
        "Minimum observed convergence order:",
        min(r["observed_order"] for r in F),
    )

    print(
        "Maximum observed convergence order:",
        max(r["observed_order"] for r in F),
    )

    print()

    print("Total checks:",len(CHECKS))
    print("Passed:",sum(CHECKS))
    print("Failed:",len(CHECKS)-sum(CHECKS))

    print(
        "STATUS:",
        "PASS" if all(CHECKS) else "FAIL",
    )

    print("="*90)

    if not all(CHECKS):

        print("FAILED CHECKS:")

        for r in AUDIT:
            if r["status"]=="FAIL":
                print(r["test"])

        raise SystemExit(1)

    plot_dispersion(A)
    plot_transverse(A)
    plot_velocity(D)
    plot_asymptotics(E)

    print("E15 FIGURE EXPORT: PASS")
